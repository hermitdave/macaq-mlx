#!/usr/bin/env python3
"""Test actual quantize_layer from macaq_dit.py"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import mlx.core as mx
import numpy as np
from macaq_dit import quantize_layer, compute_d1_scale, rotate_block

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

# Compute output-space Hessian
Hd_out = (W ** 2) @ Hdiag_np
Hd_out_mlx = mx.array(Hd_out, dtype=mx.float32)

print(f"W: {W.shape}")
print(f"Hdiag: {Hdiag_mlx.shape}")
print(f"Hd_out: {Hd_out_mlx.shape}")

# Call actual quantize_layer with same args as main pipeline
t = compute_d1_scale(W_mx, Hdiag_mlx, n_tokens=200000)
packed, scales, pre_scale, bias, od, id_ = quantize_layer(
    W_mx, Hdiag=Hdiag_mlx, Hd_flip=Hd_out_mlx.reshape(-1), n_tokens=200000, t=t,
    flips=256, offsets=(-1, 0, 1), do_flip=True,
    group_size=32, fast_mode=False,
)

print(f"\nResult:")
print(f"  packed: {packed.shape} {packed.dtype}")
print(f"  scales: {scales.shape} {scales.dtype}")
print(f"  scales (uint8): min={scales.min()}, max={scales.max()}, 255_count={(scales == 255).sum().item()}")
print(f"  pre_scale: {pre_scale}")
print(f"  bias: {bias}")
print(f"  od={od}, id_={id_}")

# Dequantize and verify
W_dequant = mx.dequantize(packed, scales, group_size=32, bits=4, mode="mxfp4")
print(f"\nDequant: has_nan={mx.isnan(W_dequant).any().item()}, mean={W_dequant.mean():.4f}, std={W_dequant.std():.4f}")

diff = mx.abs(W_dequant - W_mx).mean()
rel = diff / mx.abs(W_mx).mean()
print(f"Mean abs diff: {diff:.6f}, Rel: {rel*100:.2f}%")