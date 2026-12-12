#!/usr/bin/env python3
"""Test W4A4 quantized model vs BF16 reference"""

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

output_dir = "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates"
config_path = os.path.join(output_dir, "config.json")

print("=" * 60)
print("TEST: W4A4 vs BF16")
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

# Load BF16 reference model
print("\nLoading BF16 reference model...")
bf16_path = "/Users/hermit.dave/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/e7b7dc27f91deacad38e78976d1f2b499d76a294/transformer/"
model_bf16 = Flux2Transformer2DModel.from_pretrained(bf16_path, torch_dtype=torch.bfloat16)
model_bf16.eval()
print(f"  BF16 model loaded")

# Build W4A4 model using the loader shim (this wraps the diffusers model)
print("\nBuilding W4A4 model...")
from macaq_dit_model import load_transformer
model_w4a4 = load_transformer(config)
print(f"  W4A4 model structure built")

# Load weights into W4A4 model using load_state_dict
print("\nLoading weights into W4A4 model...")
# Convert safetensors to torch tensors for diffusers
weight_dict_torch = {}
for k, v in weights.items():
    weight_dict_torch[k] = torch.from_numpy(np.array(v))

# Load state dict
model_w4a4.load_state_dict(weight_dict_torch, strict=False)
print(f"  Weights loaded into W4A4 model")

# Test input
print("\nGenerating test input...")
torch.manual_seed(42)
mx.random.seed(42)

seq_len = 128
batch_size = 1
in_channels = 128

# Random latent
x_latent = torch.randn(batch_size, seq_len, in_channels, dtype=torch.bfloat16)
t = torch.zeros(batch_size, dtype=torch.bfloat16)
img_ids = torch.randint(0, 3, (batch_size, seq_len, 4), dtype=torch.long)
txt_ids = torch.randint(0, 3, (batch_size, 8, 4), dtype=torch.long)
# Encoder hidden states (GPT-2 embeddings)
enc_ids = torch.randint(0, 50257, (batch_size, 8), dtype=torch.long)
enc_emb = torch.nn.functional.embedding(enc_ids, torch.randn(50257, 7680, dtype=torch.bfloat16))

# Convert to MLX for W4A4 (use float32 as intermediate, MLX handles bfloat16)
x_mlx = mx.array(x_latent.to(torch.float32).numpy()).astype(mx.bfloat16)
t_mlx = mx.array(t.to(torch.float32).numpy()).astype(mx.bfloat16)
img_ids_mlx = mx.array(img_ids.numpy())
txt_ids_mlx = mx.array(txt_ids.numpy())
enc_emb_mlx = mx.array(enc_emb.to(torch.float32).numpy()).astype(mx.bfloat16)

print(f"  Input shapes: x={x_latent.shape}, t={t.shape}, enc_emb={enc_emb.shape}")

# Run BF16 reference
print("\nRunning BF16 reference...")
with torch.no_grad():
    t0 = time.time()
    out_bf16 = model_bf16(
        hidden_states=x_latent,
        encoder_hidden_states=enc_emb,
        timestep=t,
        img_ids=img_ids,
        txt_ids=txt_ids
    )
    bf16_time = time.time() - t0
    out_bf16 = out_bf16.sample if hasattr(out_bf16, 'sample') else out_bf16[0]
    out_bf16 = mx.array(out_bf16.to(torch.float32).numpy()).astype(mx.bfloat16)

print(f"  BF16 time: {bf16_time*1000:.2f} ms")
print(f"  BF16 output: shape={out_bf16.shape}, mean={out_bf16.mean():.4f}, std={out_bf16.std():.4f}")

# Run W4A4
print("\nRunning W4A4 model...")
t0 = time.time()
out_w4a4 = model_w4a4(
    hidden_states=x_mlx,
    encoder_hidden_states=enc_emb_mlx,
    timestep=t_mlx,
    img_ids=img_ids_mlx,
    txt_ids=txt_ids_mlx
)
mx.eval(out_w4a4)
w4a4_time = time.time() - t0

out_w4a4 = out_w4a4.sample if hasattr(out_w4a4, 'sample') else out_w4a4[0]
print(f"  W4A4 time: {w4a4_time*1000:.2f} ms")
print(f"  W4A4 output: shape={out_w4a4.shape}, mean={out_w4a4.mean():.4f}, std={out_w4a4.std():.4f}")

# Compare
print("\n" + "=" * 60)
print("COMPARISON")
print("=" * 60)

diff = mx.abs(out_w4a4 - out_bf16)
rel_diff = diff / (mx.abs(out_bf16) + 1e-8)

print(f"  Max abs diff: {diff.max():.6f}")
print(f"  Mean abs diff: {diff.mean():.6f}")
print(f"  Mean rel diff: {rel_diff.mean()*100:.2f}%")
print(f"  95th pct rel diff: {mx.percentile(rel_diff.flatten(), 95)*100:.2f}%")
print(f"  99th pct rel diff: {mx.percentile(rel_diff.flatten(), 99)*100:.2f}%")

# Check if output is reasonable
print(f"\n  BF16 output range: [{out_bf16.min():.4f}, {out_bf16.max():.4f}]")
print(f"  W4A4 output range: [{out_w4a4.min():.4f}, {out_w4a4.max():.4f}]")

# Cosine similarity
cos_sim = (out_w4a4 * out_bf16).sum() / (mx.sqrt((out_w4a4**2).sum()) * mx.sqrt((out_bf16**2).sum()))
print(f"  Cosine similarity: {cos_sim:.6f}")

print("\n" + "=" * 60)
print("W4A4 vs BF16 TEST COMPLETE")
print("=" * 60)