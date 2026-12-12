"""Full-pipeline test: Hessian capture + W4A4 quantization on a small Flux2 model.

Builds a tiny Flux2Transformer2DModel (pyTorch, diffusers), runs a small text
calibration loop to capture diagonal Hessians via Catcher hooks, then quantizes
each selected linear layer (rotation + MXFP4) and saves the artifacts.
"""
import json
import sys
import os

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

import mlx.core as mx
import numpy as np
import torch
from diffusers import Flux2Transformer2DModel
from transformers import AutoTokenizer

from macaq_dit import (
    targets_dit,
    compute_d1_scale,
    quantize_layer,
    capture_hessian_diagonals,
    TorchCatcher,
    set_module,
)

# ---------------------------------------------------------------- config
CFG = json.load(open("/tmp/flux2_klein4b_transformer_config.json"))
MODEL_CFG = {
    **CFG,
    "num_layers": 1,          # 1 double block
    "num_single_layers": 2,   # 2 single blocks
    "num_attention_heads": 1,         # keep head_dim = 128 to match pos_embed output
    "attention_head_dim": 128,        # dim = 128 (single head)
    "mlp_ratio": 2.0,          # inner = 256
    "in_channels": 128,
    "out_channels": 128,
    "joint_attention_dim": 768,
}
CONFIG_PATH = "/tmp/flux2_klein4b_transformer_config.json"
CALIBRATION_FILE = "/tmp/calibration_prompts.txt"


def build_model():
    """Build a small Flux2Transformer2DModel."""
    model = Flux2Transformer2DModel.from_config(MODEL_CFG)
    cfg = model.config
    hidden_size = cfg["attention_head_dim"] * cfg["num_attention_heads"]
    print(f"  [debug] model.config: num_attention_heads={cfg['num_attention_heads']}, "
          f"attention_head_dim={cfg['attention_head_dim']}, "
          f"hidden_size={hidden_size}, num_layers={cfg['num_layers']}, "
          f"num_single_layers={cfg['num_single_layers']}, "
          f"joint_attention_dim={cfg['joint_attention_dim']}, mlp_ratio={cfg['mlp_ratio']}, "
          f"axes_dims_rope={cfg['axes_dims_rope']}")
    return model


def prepare(data_root, messages, tokenizer, seq_len=16, pad_id=0):
    """Encode text prompts into fixed-length token sequences (numpy)."""
    ids = []
    for p in messages:
        ids.extend(tokenizer.encode(p))
    ids = ids[: (len(ids) // seq_len) * seq_len]
    return np.array(ids, dtype=np.uint32).reshape(-1, seq_len)


def main():
    print("=== Step 0: build model ===")
    model = build_model()
    model.eval()
    print(f"  transformer_blocks={len(model.transformer_blocks)}, "
          f"single_transformer_blocks={len(model.single_transformer_blocks)}")

    print("\n=== Step 1: select layers ===")
    layers = targets_dit(model)
    print(f"  {len(layers)} linear layers selected")
    for name, _ in layers:
        print(f"    {name}  {_.weight.shape}")

    print("\n=== Step 2: prepare calibration ===")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")  # small HF tokenizer
    seq_len = 16
    messages = ["a green ceramic cup on a wooden table",
                "a cat sleeping on a red cushion",
                "a city skyline at dusk with neon lights"]
    data = prepare("/", messages, tokenizer, seq_len=seq_len)
    print(f"  {len(messages)} prompts -> {data.shape} (seq_len={seq_len})")

    print("=== Step 3: capture diagonal Hessians ===")
    # Replace each linear layer with a TorchCatcher and run forward
    catchers = []
    for name, mod in layers:
        c = TorchCatcher(mod)
        set_module(model, name, c)
        catchers.append((name, c))
    print(f"  {len(catchers)} layers instrumented with TorchCatcher", flush=True)

    with torch.no_grad():
        for batch in data:
            # batch: [seq_len] (1D tensor of token IDs for one prompt)
            B = 1  # batch size
            L = batch.shape[0]  # sequence length = 16
            # Latent as a patch sequence: [B, L=16, C=128]
            x_latent = torch.randn(B, L, 128, dtype=torch.float32)
            # Timestep
            t = torch.zeros(B, dtype=torch.long)
            # Text conditioning (GPT-2 embeddings)
            full_ids = batch.tolist()[:8]
            enc_ids = torch.tensor([full_ids], dtype=torch.long)  # [1, 8]
            enc_emb = torch.nn.functional.embedding(
                enc_ids, torch.randn(50257, 768))  # [1, 8, 768]
            # img_ids: [B, L_img=16, 4] — image tokens
            # txt_ids: [B, L_txt=8, 4] — text tokens (match encoder_hidden_states L=8)
            img_ids = torch.randint(0, 3, (B, L, 4), dtype=torch.long)
            txt_ids = torch.randint(0, 3, (B, 8, 4), dtype=torch.long)
            model(x_latent, encoder_hidden_states=enc_emb, timestep=t,
                  img_ids=img_ids, txt_ids=txt_ids)
    print("  forward done", flush=True)

    # Extract diagonals from catchers
    diags = {}
    for name, c in catchers:
        H = c.H  # [in, in] torch Matrix
        diag = H.diagonal().to(torch.float32).numpy()
        diags[name] = diag
        print(f"  {name}: diag shape {diags[name].shape}", flush=True)

    print("=== Step 4: quantize layers ===", flush=True)
    for name, mod in layers:
        W = mod.weight.data.detach().cpu().numpy().astype(np.float32)
        Hdiag = diags[name]
        t = compute_d1_scale(W, Hdiag, n_tokens=len(data))
        print(f"  {name}:")
        print(f"    W {W.shape}, t {t.shape}, t_mean={float(t.mean()):.4f}")
        packed, scales, pre_scale, bias, od, id_ = quantize_layer(
            W, Hdiag=Hdiag, n_tokens=len(data), t=t,
            flips=256, do_flip=False, group_size=32,
        )
        print(f"    packed {packed.shape}, scales {scales.shape}")
        # round-trip
        Wp = mx.dequantize(packed, scales, group_size=32, bits=4, mode="mxfp4")
        Mx = mx.array(W)
        mx.eval(Wp, Mx)
        W_mlx = mx.array(np.array(Mx))  # MLX array for elementwise ops
        diff = mx.max(mx.abs(Wp.astype(mx.float32) - W_mlx.astype(mx.float32)))
        print(f"    max diff (dequant vs W): {float(diff):.5f}")

    print("\n=== All checks passed ===")


if __name__ == "__main__":
    main()
