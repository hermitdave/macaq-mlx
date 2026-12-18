#!/usr/bin/env python3
"""Debug weight values after pre-scaling"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import mlx.core as mx
import numpy as np
from macaq_dit import compute_d1_scale, rotate_block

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

# Compute pre-scale
t = compute_d1_scale(W_mx, Hdiag_mlx, n_tokens=200000)
print(f"t (pre_scale): shape={t.shape}, min={t.min():.4f}, max={t.max():.4f}, mean={t.mean():.4f}")

# Apply pre-scale
W_scaled = W_mx / t  # broadcast over output dim
print(f"\nW_scaled = W / t:")
print(f"  W: mean={W_mx.mean():.4f}, std={W_mx.std():.4f}, max={W_mx.max():.4f}")
print(f"  W_scaled: mean={W_scaled.mean():.4f}, std={W_scaled.std():.4f}, max={W_scaled.max():.4f}")

# Rotate
Wp = rotate_block(W_scaled)
print(f"\nRotated Wp:")
print(f"  mean={Wp.mean():.4f}, std={Wp.std():.4f}, max={Wp.max():.4f}")

# Quantize
q, sc = mx.quantize(Wp, bits=4, group_size=32, mode="mxfp4")
print(f"\nmx.quantize result:")
print(f"  q: {q.shape} {q.dtype}")
print(f"  sc: {sc.shape} {sc.dtype}")
print(f"  sc (uint8): min={sc.min()}, max={sc.max()}")

# Check log2
log2s = mx.log2(sc.astype(mx.float32))
print(f"  log2(sc): min={log2s.min():.4f}, max={log2s.max():.4f}")

# E8M0
e8m0 = (log2s + 127).astype(mx.uint8)
print(f"  E8M0: min={e8m0.min()}, max={e8m0.max()}")