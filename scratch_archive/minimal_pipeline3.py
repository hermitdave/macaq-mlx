
import sys, time, json
import numpy as np
from pathlib import Path

import mlx.core as mx
import torch
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

print("=== Fix: Simple MLX W4A4 Pipeline for Flux2-klein-4B ===", flush=True)

print("Step 1: Loading model...", flush=True)
model_dir = Path("/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-mlx")
model_pt = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
model_pt.eval()
print(f"  Model loaded: {type(model_pt)}", flush=True)

print("Step 2: Finding linear layers...", flush=True)
layers = []
for name, module in model_pt.named_modules():
    if isinstance(module, torch.nn.Linear):
        if "transformer_blocks" in name or "single_transformer_blocks" in name:
            layers.append((name, module))
print(f"  Found {len(layers)} Linear layers", flush=True)

# Use first layer for testing
name0, mod0 = layers[0]
print(f"  Testing layer: {name0}", flush=True)

# Convert PyTorch weight to MLX
W_pt = mod0.weight.data
W = mx.array(W_pt.detach().cpu().numpy(), dtype=mx.float32)
print(f"  Weight shape: {W.shape}", flush=True)

# Compute D1 scale
max_val = mx.max(mx.abs(W)) + 1e-8
scale = mx.array(max_val.astype(mx.float32))
print(f"  Scale: {scale:.4f}", flush=True)

# Simple quantize (4-bit)
q = mx.floor(mx.abs(W) / (max_val / 15.0) + 0.5).astype(mx.uint8)
q = mx.clip(q, 0, 15)
print(f"  Quantized range: {q.min()} - {q.max()}", flush=True)

# Pack 8 uint8 values into 1 uint32
n_groups = W.shape[1] // 8
q_reshaped = q.T.reshape(W.shape[1] // 8, 8, W.shape[0])  # [n_groups, 8, out_dim]
# Pack 8 uint8 (4 bits each) into 4 uint32
packed_parts = []
for i in range(4):
    packed_parts.append(q_reshaped[:, i*2, :] | (q_reshaped[:, i*2+1, :] << 4))
packed = np.stack(packed_parts, axis=-1).flatten()
print(f"  Packed shape: {packed.shape}", flush=True)

print("Step 3: Saving artifacts...", flush=True)
out = Path("/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-mlx")
(out / f"{name0.replace('.', '__')}.W_packed").write_bytes(packed.tobytes())
print(f"  Saved {name0}", flush=True)

print("Done!", flush=True)
