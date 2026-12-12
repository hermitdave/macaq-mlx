#!/usr/bin/env python3
"""Test W4A4 MACaQLinearDit layer vs BF16 reference"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import json
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import time
import torch
from diffusers import Flux2Transformer2DModel
from safetensors.mlx import load_file
import torch.nn as tnn

output_dir = "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates"
config_path = os.path.join(output_dir, "config.json")

print("=" * 60)
print("TEST: W4A4 MACaQLinearDit vs BF16 Linear (layer-level)")
print("=" * 60)

# Load MACaQ config
with open(config_path) as f:
    config = json.load(f)

print(f"Format: {config['macaq']['format']}")
print(f"Family: {config['macaq']['family']}")

# Load W4A4 weights
print("\nLoading W4A4 weights...")
weights = load_file(os.path.join(output_dir, "model.safetensors"))
print(f"Loaded {len(weights)} weight tensors")

# Load BF16 reference model to get original weights
print("\nLoading BF16 reference model...")
bf16_path = "/Users/hermit.dave/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/e7b7dc27f91deacad38e78976d1f2b499d76a294/transformer/"
model_bf16 = Flux2Transformer2DModel.from_pretrained(bf16_path, torch_dtype=torch.bfloat16)
model_bf16.eval()
print(f"  BF16 model loaded")

# Get MACaQ modules from config
modules = config['macaq']['modules']
print(f"\nTesting {len(modules)} layers...")

# Test a few representative layers
test_layers = [
    "transformer_blocks__0__attn__to_q",
    "transformer_blocks__0__ff__linear_in",
    "single_transformer_blocks__0__attn__to_qkv_mlp_proj",
    "transformer_blocks__4__ff_context__linear_out",
    "single_transformer_blocks__19__attn__to_out",
]

for layer_name in test_layers:
    if layer_name not in modules:
        print(f"\n  SKIP: {layer_name} not in modules")
        continue
        
    spec = modules[layer_name]
    in_dim = spec['in']
    out_dim = spec['out']
    
    print(f"\n--- Testing {layer_name} (in={in_dim}, out={out_dim}) ---")
    
    # Get BF16 reference weight
    pt_name = layer_name.replace("__", ".")
    bf16_layer = dict(model_bf16.named_modules()).get(pt_name)
    if bf16_layer is None or not isinstance(bf16_layer, tnn.Linear):
        print(f"  SKIP: BF16 layer {pt_name} not found")
        continue
    
    W_bf16 = bf16_layer.weight.data.to(torch.float32).numpy()  # [out, in]
    
    # Get W4A4 quantized weights
    w_packed = weights[f"{layer_name}.W_packed"]      # [out, in//8] uint32
    w_scales = weights[f"{layer_name}.W_scales"]      # [out, in//32] uint8
    pre_scale = weights[f"{layer_name}.pre_scale"]    # [in] float32/bfloat16
    
    print(f"  W4A4 packed: {w_packed.shape}, scales: {w_scales.shape}, pre_scale: {pre_scale.shape}")
    print(f"  BF16 weight: {W_bf16.shape}")
    
    # Create MACaQLinearDit and load weights
    from macaq_dit_model import MACaQLinearDit
    macaq_layer = MACaQLinearDit(in_dim, out_dim, has_bias=bool(spec.get('bias', True)))
    
    # Load weights (need to convert to MLX)
    macaq_layer.weight = mx.array(w_packed)
    macaq_layer.scales = mx.array(w_scales)
    macaq_layer.pre_scale = mx.array(pre_scale).astype(mx.bfloat16)
    macaq_layer.freeze()
    
    # Test input
    mx.random.seed(42)
    x = mx.random.normal((1, 128, in_dim), dtype=mx.bfloat16)
    mx.eval(x)
    
    # Run W4A4
    t0 = time.time()
    y_w4a4 = macaq_layer(x)
    mx.eval(y_w4a4)
    w4a4_time = time.time() - t0
    
    # Run BF16 reference
    x_np = np.array(x.tolist())  # Convert MLX to Python list, then numpy (float32)
    x_torch = torch.from_numpy(x_np).to(torch.bfloat16)
    with torch.no_grad():
        t0 = time.time()
        y_bf16 = bf16_layer(x_torch)
        bf16_time = time.time() - t0
    y_bf16 = mx.array(y_bf16.to(torch.float32).numpy()).astype(mx.bfloat16)
    
    # Compare
    diff = mx.abs(y_w4a4 - y_bf16)
    rel_diff = diff / (mx.abs(y_bf16) + 1e-8)
    
    print(f"  BF16 time: {bf16_time*1000:.2f} ms, mean={y_bf16.mean():.4f}, std={y_bf16.std():.4f}")
    print(f"  W4A4 time: {w4a4_time*1000:.2f} ms, mean={y_w4a4.mean():.4f}, std={y_w4a4.std():.4f}")
    print(f"  Max abs diff: {diff.max():.6f}")
    print(f"  Mean abs diff: {diff.mean():.6f}")
    print(f"  Mean rel diff: {rel_diff.mean()*100:.2f}%")
    print(f"  Cosine sim: {(y_w4a4 * y_bf16).sum() / (mx.sqrt((y_w4a4**2).sum()) * mx.sqrt((y_bf16**2).sum())):.6f}")

print("\n" + "=" * 60)
print("LAYER-LEVEL TEST COMPLETE")
print("=" * 60)