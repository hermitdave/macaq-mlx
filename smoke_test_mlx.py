#!/usr/bin/env python3
"""Minimal smoke test: Test MLX quantized transformer forward pass"""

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
print("SMOKE TEST: MLX W4A4 Quantized Transformer Forward Pass")
print("=" * 60)

# Load config with macaq metadata
with open(config_path) as f:
    config = json.load(f)

print(f"Format: {config['macaq']['format']}")
print(f"Family: {config['macaq']['family']}")
print(f"Modules: {len(config['macaq']['modules'])}")

# Load weights first
from safetensors.mlx import load_file
weights = load_file(os.path.join(output_dir, "model.safetensors"))
print(f"\nLoaded {len(weights)} weight tensors")

# ============================================================
# 1. Test a single MACaQLinearDit layer with correct dimensions
# ============================================================
from macaq_dit_model import MACaQLinearDit, BLOCK

print(f"\nBLOCK size: {BLOCK}")

print("\nTesting MACaQLinearDit layer...")

# Find a W_packed layer to test (use a standard attention layer)
test_layer_name = None
for name, tensor in weights.items():
    if "W_packed" in name and "attn.to_q" in name and "transformer_blocks" in name:
        test_layer_name = name
        break

if test_layer_name is None:
    for name, tensor in weights.items():
        if "W_packed" in name and tensor.shape[0] == 3072 and tensor.shape[1] == 384:
            test_layer_name = name
            break

print(f"  Using layer: {test_layer_name}")

# Get dimensions from weights
w_tensor = weights[test_layer_name]
s_tensor = weights[test_layer_name.replace('W_packed', 'W_scales')]
p_tensor = weights[test_layer_name.replace('W_packed', 'pre_scale')]
in_dim = p_tensor.shape[0]
out_dim = w_tensor.shape[0]

print(f"  Layer dims: in={in_dim}, out={out_dim}")
print(f"  W_packed: {w_tensor.shape}, W_scales: {s_tensor.shape}, pre_scale: {p_tensor.shape}")

# Create layer with correct dimensions
test_layer = MACaQLinearDit(in_dim, out_dim, has_bias=True)
test_layer.weight = w_tensor
test_layer.scales = s_tensor
test_layer.pre_scale = p_tensor
bias_name = test_layer_name.replace('W_packed', 'bias')
if bias_name in weights:
    test_layer.bias = weights[bias_name]

# Test forward pass
print("\nRunning forward pass...")
x = mx.random.normal((1, 128, in_dim))  # (batch, seq_len, in_dim)
mx.eval(x)

t0 = time.time()
y = test_layer(x)
mx.eval(y)
elapsed = time.time() - t0

print(f"  Input shape: {x.shape}")
print(f"  Output shape: {y.shape}")
print(f"  Time: {elapsed*1000:.2f} ms")
print(f"  Output stats: mean={y.mean():.4f}, std={y.std():.4f}, min={y.min():.4f}, max={y.max():.4f}")

# ============================================================
# 2. Test multiple layers
# ============================================================
print("\nTesting multiple layers...")

# Create a small stack of layers from transformer_blocks.0
layers = []
layer_names = [
    "transformer_blocks__0__attn__to_q",
    "transformer_blocks__0__attn__to_k",
    "transformer_blocks__0__attn__to_v",
    "transformer_blocks__0__attn__to_out__0",
]

for name in layer_names:
    w_name = f"{name}.W_packed"
    if w_name in weights:
        w_tensor = weights[w_name]
        s_tensor = weights[w_name.replace('W_packed', 'W_scales')]
        p_tensor = weights[w_name.replace('W_packed', 'pre_scale')]
        in_dim = p_tensor.shape[0]
        out_dim = w_tensor.shape[0]
        layer = MACaQLinearDit(in_dim, out_dim, has_bias=True)
        layer.weight = w_tensor
        layer.scales = s_tensor
        layer.pre_scale = p_tensor
        bias_name = w_name.replace('W_packed', 'bias')
        if bias_name in weights:
            layer.bias = weights[bias_name]
        layers.append(layer)
        print(f"  Layer: {name} - in={in_dim}, out={out_dim}")

# Run through the stack
x = mx.random.normal((1, 64, layers[0].input_dims))
mx.eval(x)

t0 = time.time()
for layer in layers:
    x = layer(x)
    mx.eval(x)
elapsed = time.time() - t0

print(f"\nStack of {len(layers)} layers:")
print(f"  Final output shape: {x.shape}")
print(f"  Time: {elapsed*1000:.2f} ms")
print(f"  Output stats: mean={x.mean():.4f}, std={x.std():.4f}")

print("\n" + "=" * 60)
print("SMOKE TEST PASSED - MLX quantized model runs successfully!")
print("=" * 60)
