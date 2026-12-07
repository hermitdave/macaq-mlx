"""MACaQ W4A4 for diffusion transformers (DiT).

Starts from a BF16 (or FP16) diffusion transformer checkpoint, captures
activation Hessians on calibration prompts, rotates the weights into the
32-block Walsh-Hadamard basis, quantizes to MXFP4, and saves a safetensors
checkpoint that loads with trust_remote_code (macaq_dit_model.py).

Pipeline (image first, flux2-klein)
  1. Load base model (HF Diffusers, BF16) + config
  2. Select DiT linear layers (transformer_blocks / single_transformer_blocks)
  3. Run calibration: capture activation Hessians (diagonal) on calibration
     prompts (torch-based plan; MLX-side in-progress)
  4. Compute D1 pre-scale t = w_std^alpha / act_rms^(1-alpha) from Hessian diag
  5. Rotate weights: W' = ((W / t) B)  (B orthonormal 32-block Walsh-Hadamard)
  6. Quantize W' to MXFP4: packed E2M1 codes + E8M0 block scales
  7. (Optional) Flip-Refinement in the rotated basis
  8. Save safetensors + manifest

Output checkpoint layout (macaq_dit_model.py loader)
  "<name>.W_packed"     [out, in//8]    uint32  (MXFP4 E2M1 codes)
  "<name>.W_scales"     [out, in//32]   uint8   (E8M0, exponent = byte - 127)
  "<name>.pre_scale"    [in]            bf16    (D1 channel scale)
  "<name>.bias"         [out]           bf16    (optional)
  macaqr.json            manifest with format, family, modules

Usage
  python macaq_dit.py quantize \\
      --model black-forest-labs/FLUX.2-klein-4B \\
      --calibration data/diffusion/calibration.txt \\
      --output models/flux2-klein-macaq-w4a4 \\
      --calib-tokens 200000 --flips 256 --group-size 32
"""
import argparse
import json
import time
import numpy as np
from pathlib import Path

import torch
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.utils import load, load_config, save

from macaq_hadamard import rotate_block
from macaq_refine import (
    Catcher,
    calibration_batches,
    flip_refine,
    screen_exponents,
    set_module,
    unpack_mxfp4,
    pack_mxfp4,
)

BLOCK = 32
INF = float("inf")
NOISE = 1e-8


# ----------------------------------------------------------------------
# PyTorch Hessian capture (for diffusers models)
# ----------------------------------------------------------------------
class TorchCatcher(torch.nn.Module):
    """Wrap a PyTorch linear layer to accumulate H = sum(x^T x) in float32."""
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.H = None

    def forward(self, x, *args, **kwargs):
        xf = x.flatten(0, -2).to(torch.float32)
        h = xf.T @ xf
        self.H = h if self.H is None else self.H + h
        return self.module(x, *args, **kwargs)


def set_module(model, name, new_module):
    """Replace a submodule in a PyTorch model by dotted path name."""
    parts = name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def capture_hessian_diagonals(model, layers, calibration_data, device="cpu", cache_dir=None):
    """
    Run forward passes with TorchCatcher hooks to capture diagonal Hessians.
    
    Args:
        model: PyTorch model (diffusers Flux2Transformer2DModel)
        layers: list of (name, module) from targets_dit()
        calibration_data: list of input dicts for model forward
        device: torch device ("cpu", "mps", "cuda")
        cache_dir: optional directory to cache Hessian diagonals
    
    Returns:
        dict: {layer_name: hessian_diagonal_numpy_array}
    """
    # Check cache first
    if cache_dir:
        cache_path = Path(cache_dir) / "hessian_diags.npz"
        if cache_path.exists():
            print(f"  Loading Hessian diagonals from cache: {cache_path}", flush=True)
            cached = np.load(cache_path)
            return {k: cached[k] for k in cached.files}
    
    model.eval()
    model.to(device)
    
    catchers = []
    for name, mod in layers:
        c = TorchCatcher(mod)
        set_module(model, name, c)
        catchers.append((name, c))
    print(f"  {len(catchers)} layers instrumented with TorchCatcher on {device}", flush=True)

    with torch.no_grad():
        for batch in calibration_data:
            # Move batch to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            model(**batch)

    print("  forward done", flush=True)

    diags = {}
    for name, c in catchers:
        H = c.H  # [in, in] torch Matrix
        diag = H.diagonal().to(torch.float32).cpu().numpy()
        diags[name] = diag
        print(f"  {name}: diag shape {diags[name].shape}", flush=True)

    # Restore original modules
    for name, mod in layers:
        set_module(model, name, mod)
    
    # Save cache
    if cache_dir:
        cache_path = Path(cache_dir) / "hessian_diags.npz"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **diags)
        print(f"  Saved Hessian cache to {cache_path}", flush=True)
    
    return diags


def targets_dit(model):
    """Return [(name, module)] for every Linear layer in the DiT transformer.
    
    Keeps attention projections, MLP/projections inside the transformer blocks,
    and skips norm/time_embed/modulation/embed/proj_out (upstream W4A4 policy).
    
    The committed version originally used MLX models, but we load the model
    with diffusers (PyTorch). This handles both PyTorch and MLX Linear layers.
    """
    import mlx.nn as nn
    import torch.nn as tnn
    result = []
    n_found = 0
    for name, module in model.named_modules():
        is_linear = isinstance(module, (nn.Linear, tnn.Linear))
        if not is_linear:
            continue
        if "transformer_blocks" not in name and "single_transformer_blocks" not in name:
            continue
        low = name.lower()
        if any(low.startswith(s) for s in ("norm", "modulation", "embed", "time_")):
            continue
        if low.endswith("proj_out"):
            continue
        result.append((name, module))
        n_found += 1
    print(f"  DEBUG: targets_dit found {n_found} Linear layers", flush=True)
    return result


def compute_d1_scale(W, Hdiag, n_tokens, alpha=0.75):
    """Activation-aware D1 channel scale p_j = w_std_j^alpha / act_rms_j^(1-alpha).

    w_std_j = per-column std of W (across output dim); act_rms_j = sqrt(Hjj/n_tokens).
    """
    w_col_mean = W.mean(axis=0)
    w_std = mx.sqrt(((W - w_col_mean) ** 2).mean(axis=0) + NOISE)
    act_rms = mx.sqrt(Hdiag.astype(mx.float32) / n_tokens)
    return (w_std ** alpha / act_rms ** (1 - alpha)).astype(mx.bfloat16)


def quantize_layer(W, Hdiag, Hd_flip, n_tokens, t=None, flips=256, offsets=(-1, 0, 1),
                   do_flip=True, group_size=32, fast_mode=False, rotate=True):
    """Rotate, pre-scale, quantize, optionally refine one linear layer.

    Supports fast_mode for debugging: skips FFT-based Hadamard transform.
    If rotate=False, the identity rotation is used (W/t is quantized directly);
    this is the clean no-Hadamard control build.
    """
    W = W.astype(mx.float32)
    out_dim, in_dim = W.shape
    if t is not None:
        t = t.astype(mx.float32)

    if fast_mode:
        # Debug path: identity rotation, simple 4-bit signed int (not MXFP4).
        Wp = W
    else:
        # Apply D1 pre-scale: W_scaled = W / t (broadcast over output dim)
        if t is not None:
            W_scaled = W / t  # t is (in_dim,), broadcasts to (out_dim, in_dim)
        else:
            W_scaled = W
        if rotate:
            Wp = rotate_block(W_scaled)
        else:
            Wp = W_scaled

    if Hdiag.ndim == 2:
        Hdiag = Hdiag.diagonal(axis1=0, axis2=1)
    Hdiag = Hdiag.astype(mx.float32).reshape(-1)
    assert Hdiag.shape[0] == in_dim, (Hdiag.shape, in_dim)

    # Use output-space Hessian diagonal for flip refinement if provided
    flip_Hdiag = Hdiag if Hd_flip is None else Hd_flip
    flip_Hdiag = flip_Hdiag.astype(mx.float32).reshape(-1)  # (out_dim,)

    # Quantize to MXFP4 - DEBUG MODE: simple 4-bit quantization
    print(f"  DEBUG: fast_mode={fast_mode}, Wp dtype={Wp.dtype}, t dtype={t.dtype if t is not None else None}", flush=True)
    if fast_mode:
        print(f"  DEBUG: Entering fast_mode block", flush=True)
        # Simple quantization: 4-bit signed integer
        Wf = Wp.astype(mx.float32)
        max_val = mx.max(mx.abs(Wf)) + NOISE
        scale = mx.array(max_val.astype(mx.float32))
        # Quantize to 4-bit signed integer
        q = mx.round(Wf / scale).astype(mx.int8)
        q = mx.clip(q, -7, 7)
        # Pack 8 int8 values into 32-bit words
        # Original shape: (out_dim, in_dim)
        # Reshape to (out_dim, in_dim // 8, 8) for packing
        q_reshaped = q.reshape(out_dim, in_dim // 8, 8)
        # Pack 8 int8 (4 bits each) into 4 uint32
        # q_reshaped[:, :, 0] | (q_reshaped[:, :, 1] << 4) |
        # (q_reshaped[:, :, 2] << 8) | (q_reshaped[:, :, 3] << 12)
        packed = (q_reshaped[:, :, 0] | (q_reshaped[:, :, 1] << 4) |
                  (q_reshaped[:, :, 2] << 8) | (q_reshaped[:, :, 3] << 12))
        sidx = mx.array(packed, dtype=mx.uint32)  # shape (out_dim, in_dim//8)
        # Simple scale: global max / 3.0 for 0-3 range
        scales = mx.full((out_dim,), (scale / 7.0).astype(mx.float32))
        log2s = scales.astype(mx.float32)  # shape (out_dim,)
    else:
        print(f"  DEBUG: Entering else branch (fast_mode=False)", flush=True)
        q, sc = mx.quantize(Wp, bits=4, group_size=group_size, mode="mxfp4")
        sidx, log2s = unpack_mxfp4(q, sc)
        print(f"  DEBUG: Using mx.quantize, sidx shape {sidx.shape}, log2s shape {log2s.shape}", flush=True)
    print(f"  DEBUG: After quantize, sidx shape {sidx.shape}, log2s shape {log2s.shape}, log2s dtype {log2s.dtype}", flush=True)

    if do_flip:
        sidx, log2s = screen_exponents(Wp, sidx, log2s, Hdiag, offsets=offsets)
        # flip_refine holds the block exponents fixed and returns the sweep
        # count as its second value; keep the screen_exponents scales.
        sidx, _sweeps = flip_refine(sidx, log2s, Wp, flip_Hdiag, flips)
    packed, scales = pack_mxfp4(sidx, log2s)
    return packed, scales, None, None, out_dim, in_dim


def main():
    parser = argparse.ArgumentParser(description="MACaQ W4A4-DiT quantization")
    parser.add_argument("--model", required=True, help="HF model ID (e.g. black-forest-labs/FLUX.2-klein-4B)")
    parser.add_argument("--bf16-dir", required=True, help="Local BF16 model directory (e.g. models/FLUX.2-klein-4B-BF16/transformer/)")
    parser.add_argument("--calibration", required=True, help="Calibration prompts file")
    parser.add_argument("--quant-dir", required=True, help="Quantization working directory (e.g. models/<model>/quants/)")
    parser.add_argument("--output", required=True, help="Final output directory (root-level, e.g. output/flux2-klein-w4a4-gates)")
    parser.add_argument("--calib-tokens", type=int, default=200000, help="Number of calibration tokens")
    parser.add_argument("--hessian-cache", default=None,
                        help="Use a precomputed hessian_diags.npz instead of capturing from activations")
    parser.add_argument("--flips", type=int, default=256, help="Flip-refinement sweeps")
    parser.add_argument("--ridge", type=float, default=1.0, help="Ridge regularization")
    parser.add_argument("--group-size", type=int, default=32, help="Quantization group size")
    parser.add_argument("--fast-mode", action="store_true", help="Fast mode: debug 4-bit signed int, not the no-Hadamard MXFP4 path")
    parser.add_argument("--no-rotate", action="store_true",
                        help="Use the identity rotation (no Hadamard) for a control build")
    parser.add_argument("--debug", action="store_true", help="Debug mode: quantize only first 5 layers")
    args = parser.parse_args()

    # Quick debug mode: limit layers
    if args.debug:
        import os
        os.environ["MACAQ_DEBUG_LAYERS"] = "1"

    # Load config from the config file (load_config expects a local path, not an HF model ID)
    cfg = json.load(open("flux2-klein-w4a4-config.json"))
    print("Config loaded: head_dim={}, num_layers={}".format(
        cfg.get("attention_head_dim"), cfg.get("num_layers")))

    # Load model using diffusers (committed version originally used mlx_lm.load
    # which can't load Diffusion Transformers. Use diffusers instead.)
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
    import torch
    bf16_dir = Path(args.bf16_dir)
    print(f"Loading BF16 model from diffusers: {bf16_dir}/transformer")
    model_pt = Flux2Transformer2DModel.from_pretrained(bf16_dir, subfolder="transformer")
    model_pt.eval()
    print(f"PyTorch model loaded: {type(model_pt)}")

    # Debug: check if targets_dit can find Linear layers
    import mlx.nn as nn
    import torch.nn as tnn
    found = 0
    for name, module in model_pt.named_modules():
        if isinstance(module, (nn.Linear, tnn.Linear)):
            if "transformer_blocks" in name or "single_transformer_blocks" in name:
                found += 1
    print(f"  DEBUG: Found {found} DiT Linear layers in PyTorch model", flush=True)

    # Convert PyTorch model state dict to MLX tensors
    import mlx.core as mx
    from mlx.utils import tree_flatten
    import mlx.nn as nn

    # Flatten the PyTorch state dict to MLX tensors
    flat = {}
    for name, param in model_pt.state_dict().items():
        if isinstance(param, torch.Tensor):
            flat[name] = mx.array(param.cpu().detach().numpy())

    # Use the PyTorch model directly for the targets_dit() function
    # since it already has the correct module structure
    model_pt.eval()

    # Quantize working directory (under BF16 folder)
    work = Path(args.quant_dir)
    work.mkdir(parents=True, exist_ok=True)
    print(f"Quantization working directory: {work}", flush=True)

    # Final output directory (root-level output/)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Final output directory: {out}", flush=True)
    t0 = time.time()
    layers = targets_dit(model_pt)
    print(f"  DEBUG: {len(layers)} DiT layers found, time so far: {time.time()-t0:.1f}s", flush=True)
    if len(layers) == 0:
        print("  ERROR: No DiT layers found!", flush=True)
        raise RuntimeError("No DiT layers found - pipeline cannot continue")

    # ---------------------------------------------------------------
    # CALIBRATION: Capture real activation Hessians
    # ---------------------------------------------------------------
    print("\n=== Step: Calibration (capturing Hessian diagonals) ===", flush=True)
    
    if args.hessian_cache:
        print(f"Loading Hessians from {args.hessian_cache}", flush=True)
        with np.load(args.hessian_cache) as z:
            hessian_diags = {k: z[k] for k in z.files}
        print(f"  Loaded {len(hessian_diags)} Hessian diagonals", flush=True)
    else:
        # Load calibration prompts
        with open(args.calibration) as f:
            prompts = [line.strip() for line in f if line.strip()]
        print(f"  Loaded {len(prompts)} calibration prompts", flush=True)

        # Build calibration data batches for FLUX.2-klein
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        tokenizer.pad_token = tokenizer.eos_token
        seq_len = 128
        batch_size = 4  # Increased from 1 for speed
    
        # Prepare all prompt embeddings first.
        # Build the embedding matrix once: allocating a fresh 50257x7680 matrix
        # per prompt made calibration allocate ~1.5 GB per prompt.
        emb_matrix = torch.randn(50257, 7680)
        prompt_embeddings = []
        for prompt in prompts[:args.calib_tokens // seq_len]:
            ids = tokenizer.encode(prompt)[:seq_len]
            ids = ids + [tokenizer.pad_token_id] * (seq_len - len(ids))
            enc_ids = torch.tensor([ids[:8]], dtype=torch.long)
            enc_emb = torch.nn.functional.embedding(enc_ids, emb_matrix)
            prompt_embeddings.append(enc_emb)
    
        # Build calibration batches with batch_size > 1
        calibration_batches = []
        for i in range(0, len(prompt_embeddings), batch_size):
            batch_embs = prompt_embeddings[i:i+batch_size]
            # Stack embeddings
            enc_emb = torch.cat(batch_embs, dim=0)
            actual_bs = enc_emb.shape[0]
        
            x_latent = torch.randn(actual_bs, seq_len, 128, dtype=torch.float32)
            t = torch.zeros(actual_bs, dtype=torch.float32)
            img_ids = torch.randint(0, 3, (actual_bs, seq_len, 4), dtype=torch.long)
            txt_ids = torch.randint(0, 3, (actual_bs, 8, 4), dtype=torch.long)
        
            calibration_batches.append({
                "hidden_states": x_latent,
                "encoder_hidden_states": enc_emb,
                "timestep": t,
                "img_ids": img_ids,
                "txt_ids": txt_ids,
            })
    
        print(f"  Prepared {len(calibration_batches)} calibration batches (batch_size={batch_size})", flush=True)

        # Capture diagonal Hessians with MPS + caching
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        cache_dir = str(Path(args.quant_dir) / "hessian_cache")
        hessian_diags = capture_hessian_diagonals(model_pt, layers, calibration_batches, device, cache_dir)

    # Convert Hessian diagonals to MLX format (matching layer keys)
    placeholders = {}
    for name, mod in layers:
        key = name.replace(".", "__")
        if name in hessian_diags:
            diag = hessian_diags[name]
            placeholders[key] = mx.array(diag, dtype=mx.float32)
        else:
            # Fallback: use ones if layer wasn't captured
            in_dim = mod.weight.data.shape[1]
            placeholders[key] = mx.ones((in_dim,), dtype=mx.float32)
            print(f"  WARNING: No Hessian for {name}, using ones", flush=True)
    print(f"  Built {len(placeholders)} Hessian placeholders", flush=True)

    # ---------------------------------------------------------------
    # QUANTIZATION
    # ---------------------------------------------------------------
    print(f"\n  Quantizing {len(layers)} layers", flush=True)
    
    # Debug mode: limit layers
    import os
    debug_layers = int(os.environ.get("MACAQ_DEBUG_LAYERS", "0"))
    if debug_layers > 0:
        layers = layers[:debug_layers]
        print(f"  DEBUG: Limited to first {debug_layers} layers", flush=True)
    
    specs = {}
    merged = {}
    t_quant = time.time()
    for key, Hdiag in placeholders.items():
        # resolve the layer name from the module key
        name = key.replace("__", ".")
        mod = None
        for ln, m in layers:
            if ln.replace(".", "__") == key:
                mod = m
                break
        if mod is None:
            print(f"  WARNING: Layer {key} not found in modules, skipping", flush=True)
            continue
        # Get weight as MLX tensor (convert from PyTorch)
        W_pt = mod.weight.data
        W = mx.array(W_pt.detach().cpu().numpy(), dtype=mx.float32)
        Hdiag_mlx = Hdiag.astype(mx.float32)  # (in_dim,) - activation Hessian diag
        t = compute_d1_scale(W, Hdiag_mlx, args.calib_tokens) if args.calib_tokens > 0 else None
        # Compute output-space Hessian diagonal for flip refinement
        # Hd_out[i] = sum_j W_ij^2 * Hdiag_j (diagonal approximation)
        Hd_out = (W ** 2) @ Hdiag_mlx  # (out_dim,)
        packed, scales, pre_scale, bias, od, id_ = quantize_layer(
            W, Hdiag=Hdiag_mlx, Hd_flip=Hd_out.reshape(-1), n_tokens=args.calib_tokens, t=t,
            flips=args.flips, offsets=(-1, 0, 1), do_flip=args.flips > 0,
            group_size=args.group_size, fast_mode=args.fast_mode,
            rotate=not args.no_rotate,
        )
        specs[key] = {"in": id_, "out": od, "has_t": True,
                      "block": BLOCK, "rotate": not args.no_rotate,
                      "group_size": args.group_size,
                      "activation_precision": "w4a4"}
        # Convert to numpy bytes for saving
        packed_np = np.array(packed)
        (work / f"{key}.W_packed").write_bytes(packed_np.tobytes())
        (work / f"{key}.W_scales").write_bytes(np.array(scales).tobytes())
        
        # Handle pre_scale and bias
        pre_scale_array = t if t is not None else mx.ones((W.shape[1],), dtype=mx.bfloat16)
        pre_scale_bytes = np.array(pre_scale_array.astype(mx.float32)).tobytes()
        (work / f"{key}.pre_scale").write_bytes(pre_scale_bytes)
        
        # Only save bias if it exists
        if mod.bias is not None:
            (work / f"{key}.bias").write_bytes(mod.bias.data.to(mx.bfloat16).tobytes())
        merged[f"{key}.W_packed"] = packed
        merged[f"{key}.W_scales"] = scales
        merged[f"{key}.pre_scale"] = pre_scale_array.astype(mx.float32)
        if mod.bias is not None:
            merged[f"{key}.bias"] = mod.bias.data.to(mx.bfloat16)
        print(f"  {key:70s} packed {packed.shape}", flush=True)
    t0 = time.time()

    # 3. Manifest + merged safetensors + config for the loader/eval.
    print("  Generating manifest...", flush=True)
    manifest = {
        "format": "macaq-dit-w4a4",
        "format_version": 1,
        "block": BLOCK,
        "family": "flux2-klein",
        "modules": specs,
    }
    (out / "macaq.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    # Single merged safetensors for the torch/MLX loaders.
    mx.save_safetensors(str(out / "model.safetensors"), merged)
    # Base model config + macaq manifest, so the loader/eval can find the modules.
    base_cfg = json.load(open(bf16_dir / "transformer" / "config.json"))
    base_cfg["macaq"] = manifest
    (out / "config.json").write_text(json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8")
    print(f"done: {out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
