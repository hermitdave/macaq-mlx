#!/usr/bin/env python3
"""Test W4A16 mode with existing quantized weights"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import json
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import time

output_dir = "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates"
config_path = os.path.join(output_dir, "config.json")

print("=" * 60)
print("TEST: W4A16 Mode (Weight-Only Quantization)")
print("=" * 60)

# Load config
with open(config_path) as f:
    config = json.load(f)

# Add quant_mode to config for testing
config["macaq"]["quant_mode"] = "w4a16"
print(f"Format: {config['macaq']['format']}")
print(f"Quant mode: {config['macaq']['quant_mode']}")

# Load weights
from safetensors.mlx import load_file
weights = load_file(os.path.join(output_dir, "model.safetensors"))
print(f"Loaded {len(weights)} weight tensors")

# Test MACaQLinear in W4A16 mode
from macaq_model import MACaQLinear, BLOCK

print(f"\nBLOCK size: {BLOCK}")

# Test a single layer
print("\nTesting MACaQLinear (W4A16 mode)...")

test_layer_name = "transformer_blocks__0__attn__to_q"
w_name = f"{test_layer_name}.W_packed"
w_tensor = weights[w_name]
s_tensor = weights[w_name.replace('W_packed', 'W_scales')]
p_tensor = weights[w_name.replace('W_packed', 'pre_scale')]
in_dim = p_tensor.shape[0]
out_dim = w_tensor.shape[0]

print(f"  Layer: {test_layer_name}")
print(f"  Dims: in={in_dim}, out={out_dim}")

# Create layer in W4A16 mode
layer = MACaQLinear(in_dim, out_dim, quant_mode="w4a16")
layer.weight = w_tensor
layer.scales = s_tensor
layer.pre_scale = p_tensor

# Test forward pass
print("\nRunning forward pass (W4A16)...")
x = mx.random.normal((1, 128, in_dim))
mx.eval(x)

t0 = time.time()
y = layer(x)
mx.eval(y)
elapsed = time.time() - t0

print(f"  Input shape: {x.shape}")
print(f"  Output shape: {y.shape}")
print(f"  Time: {elapsed*1000:.2f} ms")
print(f"  Output stats: mean={y.mean():.4f}, std={y.std():.4f}, min={y.min():.4f}, max={y.max():.4f}")

# Compare with W4A4 mode
print("\nComparing with W4A4 mode...")
layer_w4a4 = MACaQLinear(in_dim, out_dim, quant_mode="w4a4")
layer_w4a4.weight = w_tensor
layer_w4a4.scales = s_tensor
layer_w4a4.pre_scale = p_tensor

x = mx.random.normal((1, 128, in_dim))
mx.eval(x)

t0 = time.time()
y_w4a4 = layer_w4a4(x)
mx.eval(y_w4a4)
time_w4a4 = time.time() - t0

t0 = time.time()
y_w4a16 = layer(x)
mx.eval(y_w4a16)
time_w4a16 = time.time() - t0

print(f"  W4A4  time: {time_w4a4*1000:.2f} ms, stats: mean={y_w4a4.mean():.4f}, std={y_w4a4.std():.4f}")
print(f"  W4A16 time: {time_w4a16*1000:.2f} ms, stats: mean={y_w4a16.mean():.4f}, std={y_w4a16.std():.4f}")

# Check numerical difference
diff = mx.abs(y_w4a4 - y_w4a16).mean()
rel_diff = diff / mx.abs(y_w4a4).mean()
print(f"  Mean abs diff: {diff:.6f}")
print(f"  Relative diff: {rel_diff*100:.2f}%")

# Check cached dequant
print(f"\nCached dequant shape: {layer._weight_dequant.shape if layer._weight_dequant is not None else 'None'}")
print(f"Cached dequant dtype: {layer._weight_dequant.dtype if layer._weight_dequant is not None else 'None'}")

print("\n" + "=" * 60)
print("W4A16 MODE TEST COMPLETE")
print("=" * 60)
