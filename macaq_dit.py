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
from pathlib import Path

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


def targets_dit(model):
    """Return [(name, module)] for every Linear layer in the DiT transformer.

    Keeps attention projections, MLP/projections inside the transformer blocks,
    and skips norm/time_embed/modulation/embed/proj_out (upstream W4A4 policy).
    """
    import torch
    result = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if "transformer_blocks" not in name and "single_transformer_blocks" not in name:
            continue
        low = name.lower()
        if any(low.startswith(s) for s in ("norm", "modulation", "embed", "time_")):
            continue
        if low.endswith("proj_out"):
            continue
        result.append((name, module))
    return result


def compute_d1_scale(W, Hdiag, n_tokens, alpha=0.75):
    """Activation-aware D1 channel scale p_j = w_std_j^alpha / act_rms_j^(1-alpha).

    w_std_j = per-column std of W (across output dim); act_rms_j = sqrt(Hjj/n_tokens).
    """
    w_col_mean = W.mean(axis=0)
    w_std = mx.sqrt(((W - w_col_mean) ** 2).mean(axis=0) + NOISE)
    act_rms = mx.sqrt(Hdiag.astype(mx.float32) / n_tokens)
    return (w_std ** alpha / act_rms ** (1 - alpha)).astype(mx.bfloat16)


def quantize_layer(W, Hdiag, n_tokens, t=None, flips=256, offsets=(-1, 0, 1),
                   do_flip=True, group_size=32):
    """Rotate, pre-scale, quantize, optionally refine one linear layer.

    W: [out, in] BF16 weight.
    Hdiag: [in] activation diagonal (per input column).
    t:  [in] optional D1 pre-scale (bf16).
    Returns (packed, scales, pre_scale, bias, out_dim, in_dim).
    """
    W = W.astype(mx.float32)
    out_dim, in_dim = W.shape
    if t is not None:
        t = t.astype(mx.float32)
        Wp = rotate_block((W / t)[None, :]) if t is not None else rotate_block(W)
    else:
        Wp = rotate_block(W)

    if Hdiag.ndim == 2:
        Hdiag = Hdiag.diagonal(axis1=0, axis2=1)
    Hdiag = Hdiag.astype(mx.float32).reshape(-1)
    assert Hdiag.shape[0] == in_dim, (Hdiag.shape, in_dim)

    # Quantize the rotated weight to MXFP4 (weights are the only stored
    # quantized tensor; activations are quantized on-the-fly in the layer).
    q, sc = mx.quantize(Wp, bits=4, group_size=group_size, mode="mxfp4")
    sidx, log2s = unpack_mxfp4(q, sc)
    if do_flip:
        sidx, log2s = screen_exponents(Wp, sidx, log2s, Hdiag, offsets=offsets)
        sidx, log2s = flip_refine(sidx, log2s, Wp, Hdiag, flips)
    packed, scales = pack_mxfp4(sidx, log2s)
    return packed, scales, None, None, out_dim, in_dim


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--calib-tokens", type=int, default=200000)
    parser.add_argument("--flips", type=int, default=256)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--group-size", type=int, default=32)
    args = parser.parse_args()

    cfg = load_config(args.model)
    model = load(args.model, config=cfg)
    model.eval()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    layers = targets_dit(model)
    print(f"selected {len(layers)} DiT linear layers", flush=True)

    # 1. Hessian diagonal capture (diagonal = activation column variance)
    # NOTE: current repo loads the model in MLX; Diffusers (PyTorch) models must
    # be loaded separately. Hessian capture is in-progress; first stage uses a
    # placeholder diagonal (all-ones) so the pipeline can run end-to-end.
    placeholders = {}
    for name, mod in layers:
        key = name.replace(".", "__")
        W = mod.weight.data.astype(mx.float32)
        in_dim = W.shape[1]
        placeholders[key] = mx.ones((in_dim,), dtype=mx.float32)
        print(f"  {name:70s} W {W.shape} in_dim={in_dim}", flush=True)

    # 2. Quantize + save artifacts
    specs = {}
    for key, Hdiag in placeholders.items():
        # resolve the layer name from the module key
        name = key.replace("__", ".")
        for ln, mod in layers:
            if ln.replace(".", "__") == key:
                W = mod.weight.data.astype(mx.float32)
                t = compute_d1_scale(W, Hdiag, args.calib_tokens)
                packed, scales, pre_scale, bias, od, id_ = quantize_layer(
                    W, Hdiag=Hdiag, n_tokens=args.calib_tokens, t=t,
                    flips=args.flips, ridge=args.ridge,
                    offsets=(-1, 0, 1), do_flip=True, group_size=args.group_size,
                )
                break
        specs[key] = {"in": id_, "out": od, "has_t": True,
                      "block": BLOCK, "rotate": True,
                      "group_size": args.group_size,
                      "activation_precision": "w4a4"}
        (out / f"{key}.W_packed").write_bytes(packed.tobytes())
        (out / f"{key}.W_scales").write_bytes(scales.tobytes())
        (out / f"{key}.pre_scale").write_bytes(
            (t if t is not None else mx.ones((W.shape[1],), dtype=mx.bfloat16)).tobytes())
        (out / f"{key}.bias").write_bytes(mod.bias.data.to(mx.bfloat16).tobytes())
        print(f"  {key:70s} packed {packed.shape}", flush=True)

    # 3. Manifest
    (out / "macaq.json").write_text(json.dumps({
        "format": "macaq-dit-w4a4",
        "format_version": 1,
        "block": BLOCK,
        "family": "flux2-klein",
        "modules": specs,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"done: {out} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
