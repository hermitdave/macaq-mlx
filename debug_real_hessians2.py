#!/usr/bin/env python3
"""Debug with real Hessians in screen_exponents and flip_refine"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import mlx.core as mx
import numpy as np
from macaq_dit import (
    compute_d1_scale, rotate_block, unpack_mxfp4, pack_mxfp4,
    screen_exponents, flip_refine
)

# Load BF16 reference
import torch
from diffusers import Flux2Transformer2DModel
bf16_path = "/Users/hermit.dave/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/e7b7dc27f91deacad38e78976d1f2b499d76a294/transformer/"
model_bf16 = Flux2Transformer2DModel.from_pretrained(bf16_path, torch_dtype=torch.bfloat16)
model_bf16.eval()

# Test problematic layer
layer_name = "transformer_blocks__0__ff__linear_in"
pt_name = layer_name.replace("__", ".")
bf16_layer = dict(model_bf16.named_modules()).get(pt_name)
W = bf16_layer.weight.data.to(torch.float32).numpy().astype(np.float32)

W_mx = mx.array(W, dtype=mx.float32)

# Load REAL Hessian from cache
cache_path = "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates/hessian_cache/hessian_diags.npz"
cached = np.load(cache_path)
hessian_key = "transformer_blocks.0.ff.linear_in"
Hdiag_np = cached[hessian_key]
Hdiag_mlx = mx.array(Hdiag_np, dtype=mx.float32)

# Output-space Hessian
Hd_out = (W ** 2) @ Hdiag_np
Hd_out_mlx = mx.array(Hd_out, dtype=mx.float32)

t = compute_d1_scale(W_mx, Hdiag_mlx, n_tokens=200000)
W_scaled = W_mx / t
Wp = rotate_block(W_scaled)

# mx.quantize
q, sc = mx.quantize(Wp, bits=4, group_size=32, mode="mxfp4")
sidx, log2s = unpack_mxfp4(q, sc)

print(f"Initial log2s: min={log2s.min()}, max={log2s.max()}")

# screen_exponents with REAL Hessian
print("\n=== screen_exponents with REAL Hdiag ===")
sidx_s, log2s_s = screen_exponents(Wp, sidx, log2s, Hdiag_mlx, offsets=(-1, 0, 1))
print(f"After screen: log2s_s min={log2s_s.min()}, max={log2s_s.max()}")

# flip_refine with REAL Hessian
print("\n=== flip_refine with REAL Hd_out ===")
sidx_f, sweeps = flip_refine(sidx_s, log2s_s, Wp, Hd_out_mlx, 256)
print(f"After flip: sweeps={sweeps}")

# pack
packed, scales = pack_mxfp4(sidx_f, log2s_s)
print(f"\nFinal scales: min={scales.min()}, max={scales.max()}, 255_count={(scales == 255).sum().item()}")

# Also check what screen_exponents does to log2s
print(f"\nlog2s before screen: min={log2s.min()}, max={log2s.max()}")
print(f"log2s after screen: min={log2s_s.min()}, max={log2s_s.max()}")
print(f"log2s after flip: min={log2s_s.min()}, max={log2s_s.max()} (unchanged by flip_refine)")

# Check if any log2s values exceed 128 after screen
print(f"\nlog2s_s > 100 count: {(log2s_s > 100).sum().item()}")
print(f"log2s_s > 127 count: {(log2s_s > 127).sum().item()}")