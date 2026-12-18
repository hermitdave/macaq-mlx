#!/usr/bin/env python3
"""Debug quantize_layer with print statements"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import mlx.core as mx
import numpy as np

# Force reload of macaq_dit
import importlib
import macaq_dit
importlib.reload(macaq_dit)
from macaq_dit import quantize_layer, compute_d1_scale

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
print(f"t: min={t.min():.4f}, max={t.max():.4f}")

# Add debug to see what Wp looks like
import macaq_dit
original_quantize = macaq_dit.quantize_layer

def debug_quantize(W, Hdiag, Hd_flip, n_tokens, t=None, flips=256, offsets=(-1, 0, 1),
                   do_flip=True, group_size=32, fast_mode=False):
    W = W.astype(mx.float32)
    out_dim, in_dim = W.shape
    if t is not None:
        t = t.astype(mx.float32)
    print(f"DEBUG quantize_layer: t is not None={t is not None}")
    if t is not None:
        print(f"  t: min={t.min():.4f}, max={t.max():.4f}")
        W_scaled = W / t
        print(f"  W_scaled: min={W_scaled.min():.4f}, max={W_scaled.max():.4f}")
        from macaq_dit import rotate_block
        Wp = rotate_block(W_scaled)
        print(f"  Wp: min={Wp.min():.4f}, max={Wp.max():.4f}")
    return original_quantize(W, Hdiag, Hd_flip, n_tokens, t, flips, offsets, do_flip, group_size, fast_mode)

macaq_dit.quantize_layer = debug_quantize

packed, scales, pre_scale, bias, od, id_ = macaq_dit.quantize_layer(
    W_mx, Hdiag=Hdiag_mlx, Hd_flip=Hd_out_mlx.reshape(-1), n_tokens=200000, t=t,
    flips=256, offsets=(-1, 0, 1), do_flip=True,
    group_size=32, fast_mode=False,
)

print(f"\nResult:")
print(f"  packed: {packed.shape} {packed.dtype}")
print(f"  scales: {scales.shape} {scales.dtype}")
print(f"  scales (uint8): min={scales.min()}, max={scales.max()}, 255_count={(scales == 255).sum().item()}")

W_dequant = mx.dequantize(packed, scales, group_size=32, bits=4, mode="mxfp4")
print(f"Dequant: has_nan={mx.isnan(W_dequant).any().item()}")