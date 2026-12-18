#!/usr/bin/env python3
"""Debug mx.quantize directly in quantize_layer context"""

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

t = compute_d1_scale(W_mx, Hdiag_mlx, n_tokens=200000)
W_scaled = W_mx / t
Wp = rotate_block(W_scaled)

print(f"Wp: shape={Wp.shape}, min={Wp.min():.4f}, max={Wp.max():.4f}, mean={Wp.mean():.4f}, std={Wp.std():.4f}")

# Call mx.quantize directly
print("\n=== Calling mx.quantize ===")
q, sc = mx.quantize(Wp, bits=4, group_size=32, mode="mxfp4")
print(f"q: {q.shape} {q.dtype}")
print(f"sc: {sc.shape} {sc.dtype}")
print(f"sc (uint8): min={sc.min()}, max={sc.max()}, mean={sc.mean():.2f}")

# Check log2
log2s = mx.log2(sc.astype(mx.float32))
print(f"log2(sc): min={log2s.min():.4f}, max={log2s.max():.4f}")

# E8M0
e8m0 = (log2s + 127).astype(mx.uint8)
print(f"E8M0: min={e8m0.min()}, max={e8m0.max()}")

# Now test with the exact same Wp but through quantize_layer's path
print("\n=== Through quantize_layer path ===")
from macaq_dit import unpack_mxfp4, pack_mxfp4, screen_exponents, flip_refine

# This is what quantize_layer does:
q2, sc2 = mx.quantize(Wp, bits=4, group_size=32, mode="mxfp4")
print(f"\nmx.quantize: q2={q2.shape}, sc2={sc2.shape}, sc2 min={sc2.min()}, max={sc2.max()}")

sidx, log2s = unpack_mxfp4(q2, sc2)
print(f"unpack_mxfp4: sidx={sidx.shape}, log2s={log2s.shape}, log2s dtype={log2s.dtype}")
print(f"  log2s min={log2s.min()}, max={log2s.max()}")

# screen_exponents
Hdiag_flip = mx.ones((18432,), dtype=mx.float32)
# Need Hdiag for screen_exponents
Hdiag = mx.ones((3072,), dtype=mx.float32)
sidx_s, log2s_s = screen_exponents(Wp, sidx, log2s, Hdiag, offsets=(-1, 0, 1))
print(f"\nscreen_exponents: log2s_s min={log2s_s.min()}, max={log2s_s.max()}")

# flip_refine
sidx_f, sweeps = flip_refine(sidx_s, log2s_s, Wp, Hdiag_flip, 256)
print(f"flip_refine: sweeps={sweeps}")

# pack_mxfp4
packed, scales = pack_mxfp4(sidx_f, log2s_s)
print(f"\npack_mxfp4: scales min={scales.min()}, max={scales.max()}, 255_count={(scales == 255).sum().item()}")