#!/usr/bin/env python3
"""Debug with real Hessian data"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import mlx.core as mx
import numpy as np
from macaq_dit import (
    rotate_block, compute_d1_scale,
    unpack_mxfp4, pack_mxfp4, screen_exponents, flip_refine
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
if hessian_key in cached:
    Hdiag_np = cached[hessian_key]
    print(f"Real Hdiag: shape={Hdiag_np.shape}, min={Hdiag_np.min():.4f}, max={Hdiag_np.max():.4f}, mean={Hdiag_np.mean():.4f}")
    Hdiag = mx.array(Hdiag_np, dtype=mx.float32)
else:
    print(f"Key {hessian_key} not found in cache!")
    print(f"Available keys: {list(cached.keys())[:10]}...")
    Hdiag = mx.ones((W.shape[1],), dtype=mx.float32)

# Also load output-space Hessian for flip refinement
# Hd_flip = W^2 @ Hdiag (approximation)
Hd_flip_np = (W ** 2) @ Hdiag_np
print(f"Hd_flip: shape={Hd_flip_np.shape}, min={Hd_flip_np.min():.4f}, max={Hd_flip_np.max():.4f}, mean={Hd_flip_np.mean():.4f}")
Hd_flip = mx.array(Hd_flip_np, dtype=mx.float32)

t = compute_d1_scale(W_mx, Hdiag, n_tokens=200000)
print(f"pre_scale t: min={t.min():.4f}, max={t.max():.4f}, mean={t.mean():.4f}")

Wp = rotate_block(W_mx)
q, sc = mx.quantize(Wp, bits=4, group_size=32, mode="mxfp4")
sidx, log2s = unpack_mxfp4(q, sc)

# screen_exponents with REAL Hessian
print(f"\n=== screen_exponents with REAL Hessian ===")
sidx_s, log2s_s = screen_exponents(Wp, sidx, log2s, Hdiag, offsets=(-1, 0, 1))
print(f"log2s_s: min={log2s_s.min():.4f}, max={log2s_s.max():.4f}")

# flip_refine with REAL Hessian
print(f"\n=== flip_refine with REAL Hessian (256 iters) ===")
sidx_f, sweeps = flip_refine(sidx_s, log2s_s, Wp, Hd_flip, 256)

packed, scales = pack_mxfp4(sidx_f, log2s_s)
print(f"scales: min={scales.min()}, max={scales.max()}, 255_count={(scales == 255).sum().item()}")

W_dequant = mx.dequantize(packed, scales, group_size=32, bits=4, mode="mxfp4")
print(f"dequant: has_nan={mx.isnan(W_dequant).any().item()}, mean={W_dequant.mean():.4f}, std={W_dequant.std():.4f}")