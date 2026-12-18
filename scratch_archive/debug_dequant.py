#!/usr/bin/env python3
"""Debug weight dequantization"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import json
import mlx.core as mx
import numpy as np
from safetensors.mlx import load_file

output_dir = "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates"
config_path = os.path.join(output_dir, "config.json")

with open(config_path) as f:
    config = json.load(f)

weights = load_file(os.path.join(output_dir, "model.safetensors"))

# Test problematic layer: transformer_blocks__0__ff__linear_in (in=3072, out=18432)
layer_name = "transformer_blocks__0__ff__linear_in"
w_packed = weights[f"{layer_name}.W_packed"]
w_scales = weights[f"{layer_name}.W_scales"]
pre_scale = weights[f"{layer_name}.pre_scale"]

print(f"packed: {w_packed.shape} {w_packed.dtype}")
print(f"scales: {w_scales.shape} {w_scales.dtype}")
print(f"pre_scale: {pre_scale.shape} {pre_scale.dtype}")

# Check scale values
scales_np = np.array(w_scales)
print(f"\nScales: min={scales_np.min()}, max={scales_np.max()}, mean={scales_np.mean():.2f}")
print(f"Unique scale values: {np.unique(scales_np)[:20]}")

# E8M0: exponent = byte - 127
scales_exp = scales_np.astype(np.int16) - 127
print(f"\nExponents: min={scales_exp.min()}, max={scales_exp.max()}, mean={scales_exp.mean():.2f}")
print(f"Unique exponents: {np.unique(scales_exp)[:20]}")

# Check for invalid exponents (e.g., -127 = zero, 127 = inf)
invalid = np.sum(scales_np == 0) + np.sum(scales_np == 255)
print(f"Zero scales (exp=-127): {np.sum(scales_np == 0)}")
print(f"Inf scales (exp=128): {np.sum(scales_np == 255)}")

# Check packed values
packed_np = np.array(w_packed)
print(f"\nPacked: min={packed_np.min()}, max={packed_np.max()}")

# Try dequantizing a single output channel
BLOCK = 32
print(f"\n--- Testing single channel dequant ---")
for out_idx in [0, 100, 1000, 5000, 10000, 15000, 18431]:
    w_p = mx.array(w_packed[out_idx:out_idx+1])  # [1, 384]
    w_s = mx.array(w_scales[out_idx:out_idx+1])  # [1, 96]
    dq = mx.dequantize(w_p, w_s, group_size=BLOCK, bits=4, mode="mxfp4")
    dq_np = np.array(dq)
    print(f"  out[{out_idx}]: mean={dq_np.mean():.4f}, std={dq_np.std():.4f}, has_nan={np.isnan(dq_np).any()}")

# Also test a smaller layer that worked
print("\n--- Testing working layer: transformer_blocks__0__attn__to_q (in=3072, out=3072) ---")
layer_name2 = "transformer_blocks__0__attn__to_q"
w_packed2 = weights[f"{layer_name2}.W_packed"]
w_scales2 = weights[f"{layer_name2}.W_scales"]
print(f"packed: {w_packed2.shape}, scales: {w_scales2.shape}")

for out_idx in [0, 100, 1000, 2000, 3071]:
    w_p = mx.array(w_packed2[out_idx:out_idx+1])
    w_s = mx.array(w_scales2[out_idx:out_idx+1])
    dq = mx.dequantize(w_p, w_s, group_size=BLOCK, bits=4, mode="mxfp4")
    dq_np = np.array(dq)
    print(f"  out[{out_idx}]: mean={dq_np.mean():.4f}, std={dq_np.std():.4f}, has_nan={np.isnan(dq_np).any()}")