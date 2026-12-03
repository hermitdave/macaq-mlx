#!/usr/bin/env python3
"""Verify combined model scales are valid"""

import mlx.core as mx
import numpy as np
from safetensors.mlx import load_file

weights = load_file("/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates/model.safetensors")

print("=== Checking combined model scales ===")

# Test problematic layer
layer_name = "transformer_blocks__0__ff__linear_in"
w_packed = weights[f"{layer_name}.W_packed"]
w_scales = weights[f"{layer_name}.W_scales"]
pre_scale = weights[f"{layer_name}.pre_scale"]

print(f"{layer_name}:")
print(f"  packed: {w_packed.shape} {w_packed.dtype}")
print(f"  scales: {w_scales.shape} {w_scales.dtype}")
print(f"  pre_scale: {pre_scale.shape} {pre_scale.dtype}")

scales_np = np.array(w_scales)
print(f"  scales: min={scales_np.min()}, max={scales_np.max()}, mean={scales_np.mean():.2f}")
print(f"  255 count: {np.sum(scales_np == 255)} / {scales_np.size}")

# Try dequant
BLOCK = 32
W_dequant = mx.dequantize(mx.array(w_packed), mx.array(w_scales), group_size=BLOCK, bits=4, mode="mxfp4")
print(f"  dequant: has_nan={mx.isnan(W_dequant).any().item()}, mean={W_dequant.mean():.4f}, std={W_dequant.std():.4f}")

# Check a few more layers
print("\n=== Sample of other layers ===")
for name in weights:
    if name.endswith(".W_scales"):
        layer = name[:-9]
        scales = weights[name]
        scales_np = np.array(scales)
        has_255 = np.sum(scales_np == 255)
        if has_255 > 0:
            print(f"  {layer}: 255_count={has_255}/{scales_np.size}")

# Count total layers with 255 scales
print("\n=== Summary ===")
total_layers = 0
layers_with_255 = 0
for name in weights:
    if name.endswith(".W_scales"):
        total_layers += 1
        scales_np = np.array(weights[name])
        if np.sum(scales_np == 255) > 0:
            layers_with_255 += 1
print(f"Total layers: {total_layers}")
print(f"Layers with 255 scales: {layers_with_255}")