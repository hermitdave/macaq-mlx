#!/usr/bin/env python3
"""Debug MACaQLinearDit forward pass step by step"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import json
import mlx.core as mx
import numpy as np
from safetensors.mlx import load_file
from macaq_dit_model import MACaQLinearDit, fused_rotate, _kernel_failed, BLOCK

output_dir = "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates"
config_path = os.path.join(output_dir, "config.json")

with open(config_path) as f:
    config = json.load(f)

weights = load_file(os.path.join(output_dir, "model.safetensors"))

# Test problematic layer: transformer_blocks__0__ff__linear_in (in=3072, out=18432)
layer_name = "transformer_blocks__0__ff__linear_in"
spec = config['macaq']['modules'][layer_name]
in_dim = spec['in']
out_dim = spec['out']

print(f"=== Debugging {layer_name} (in={in_dim}, out={out_dim}) ===")

# Load W4A4 weights
w_packed = weights[f"{layer_name}.W_packed"]
w_scales = weights[f"{layer_name}.W_scales"]
pre_scale = weights[f"{layer_name}.pre_scale"]

print(f"packed: {w_packed.shape} {w_packed.dtype}")
print(f"scales: {w_scales.shape} {w_scales.dtype}")
print(f"pre_scale: {pre_scale.shape} {pre_scale.dtype}")
print(f"pre_scale stats: min={pre_scale.min():.4f}, max={pre_scale.max():.4f}, mean={pre_scale.mean():.4f}")

# Create layer
layer = MACaQLinearDit(in_dim, out_dim, has_bias=bool(spec.get('bias', True)))
layer.weight = mx.array(w_packed)
layer.scales = mx.array(w_scales)
layer.pre_scale = mx.array(pre_scale).astype(mx.bfloat16)
layer.freeze()

# Test input
mx.random.seed(42)
x = mx.random.normal((1, 128, in_dim), dtype=mx.bfloat16)
mx.eval(x)

print(f"\nInput x: shape={x.shape}, mean={x.mean():.4f}, std={x.std():.4f}")

# Step 1: Pre-scale
xt = x * layer.pre_scale.astype(x.dtype)
print(f"\nAfter pre_scale (xt): mean={xt.mean():.4f}, std={xt.std():.4f}")

# Step 2: Online rotation
print(f"\nKernel failed: {_kernel_failed}")
try:
    xr = fused_rotate(xt, layer.pre_scale)
    print(f"fused_rotate success: shape={xr.shape}, mean={xr.mean():.4f}, std={xr.std():.4f}")
except Exception as e:
    print(f"fused_rotate failed: {e}")
    xr = mx.hadamard_transform(xt.reshape(*xt.shape[:-1], in_dim // BLOCK, BLOCK)).reshape(xt.shape)
    print(f"hadamard_transform fallback: shape={xr.shape}, mean={xr.mean():.4f}, std={xr.std():.4f}")

# Step 3: Check xr stats
print(f"\nRotated xr: min={xr.min():.4f}, max={xr.max():.4f}, mean={xr.mean():.4f}, std={xr.std():.4f}")

# Step 4: Quantized matmul
print(f"\nRunning quantized_matmul...")
print(f"  xr dtype: {xr.dtype}, shape: {xr.shape}")
print(f"  weight dtype: {layer.weight.dtype}, shape: {layer.weight.shape}")
print(f"  scales dtype: {layer.scales.dtype}, shape: {layer.scales.shape}")

try:
    y = mx.quantized_matmul(
        xr,
        layer.weight,
        layer.scales,
        transpose=True,
        group_size=BLOCK,
        bits=4,
        mode="mxfp4",
    )
    mx.eval(y)
    print(f"Output y: shape={y.shape}, mean={y.mean():.4f}, std={y.std():.4f}")
    print(f"  min={y.min():.4f}, max={y.max():.4f}")
except Exception as e:
    print(f"quantized_matmul ERROR: {e}")
    import traceback
    traceback.print_exc()

# Also test dequantized weight
print("\n--- Checking dequantized weight ---")
W_dequant = mx.dequantize(layer.weight, layer.scales, group_size=BLOCK, bits=4, mode="mxfp4")
print(f"Dequantized weight: shape={W_dequant.shape}, mean={W_dequant.mean():.4f}, std={W_dequant.std():.4f}")

# Compare with direct matmul
print("\n--- Direct matmul (dequantized weight, no activation quant) ---")
y_direct = xr @ W_dequant.T
mx.eval(y_direct)
print(f"Direct matmul: mean={y_direct.mean():.4f}, std={y_direct.std():.4f}")

# Compare with BF16 reference
print("\n--- Loading BF16 reference ---")
import torch
from diffusers import Flux2Transformer2DModel
bf16_path = "/Users/hermit.dave/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/e7b7dc27f91deacad38e78976d1f2b499d76a294/transformer/"
model_bf16 = Flux2Transformer2DModel.from_pretrained(bf16_path, torch_dtype=torch.bfloat16)
model_bf16.eval()

pt_name = layer_name.replace("__", ".")
bf16_layer = dict(model_bf16.named_modules()).get(pt_name)
W_bf16 = bf16_layer.weight.data.to(torch.float32).numpy()

# Direct BF16 matmul on rotated input
xr_torch = torch.from_numpy(np.array(xr)).to(torch.bfloat16)
W_bf16_torch = torch.from_numpy(W_bf16).to(torch.bfloat16)
with torch.no_grad():
    y_bf16_rotated = xr_torch @ W_bf16_torch.T
y_bf16_rotated = mx.array(y_bf16_rotated.to(torch.float32).numpy()).astype(mx.bfloat16)

print(f"BF16 on rotated input: mean={y_bf16_rotated.mean():.4f}, std={y_bf16_rotated.std():.4f}")

# Also test BF16 on original input
x_torch = torch.from_numpy(np.array(xt)).to(torch.bfloat16)
with torch.no_grad():
    y_bf16 = bf16_layer(x_torch)
y_bf16 = mx.array(y_bf16.to(torch.float32).numpy()).astype(mx.bfloat16)
print(f"BF16 on pre-scaled input: mean={y_bf16.mean():.4f}, std={y_bf16.std():.4f}")

# The W4A4 should compute: rotated_input @ dequant(W)^T
# But the weights are stored pre-rotated: W' = (W/t) @ B
# So the online B should cancel: (x*t @ B) @ W'^T = (x*t) @ W^T
# Let's verify the weight is stored correctly
print("\n--- Weight verification ---")
# Dequantize and rotate back
W_dequant_rotated = mx.hadamard_transform(W_dequant.reshape(out_dim, in_dim // BLOCK, BLOCK)).reshape(out_dim, in_dim) * BLOCK**0.5
# Apply inverse pre-scale
W_reconstructed = W_dequant_rotated * layer.pre_scale.astype(mx.float32)
print(f"Reconstructed W: mean={W_reconstructed.mean():.4f}, std={W_reconstructed.std():.4f}")
print(f"Original BF16 W: mean={W_bf16.mean():.4f}, std={W_bf16.std():.4f}")

diff = mx.abs(W_reconstructed - mx.array(W_bf16)).mean()
rel = diff / mx.abs(mx.array(W_bf16)).mean()
print(f"Weight reconstruction error: {diff:.6f} ({rel*100:.2f}%)")