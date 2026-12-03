#!/usr/bin/env python3
"""Minimal smoke test: Just test transformer forward pass with dummy inputs"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import json
import torch
import mlx.core as mx
import mlx.nn as nn
import numpy as np
import time

output_dir = "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates"
config_path = os.path.join(output_dir, "config.json")

print("=" * 60)
print("MINIMAL SMOKE TEST: Transformer Forward Pass")
print("=" * 60)

# Load config with macaq metadata
with open(config_path) as f:
    config = json.load(f)

print(f"Format: {config['macaq']['format']}")
print(f"Family: {config['macaq']['family']}")
print(f"Modules: {len(config['macaq']['modules'])}")

# ============================================================
# 1. Load BF16 transformer (PyTorch)
# ============================================================
print("\nLoading BF16 transformer (PyTorch)...")
from diffusers import Flux2Transformer2DModel

bf16_model = Flux2Transformer2DModel.from_pretrained(
    output_dir,
    torch_dtype=torch.bfloat16,
    subfolder="",
    low_cpu_mem_usage=True,
)
bf16_model.eval()
print(f"  BF16 model loaded: {bf16_model.__class__.__name__}")
print(f"  Device: {next(bf16_model.parameters()).device}")

# ============================================================
# 2. Load W4A4 quantized transformer (MLX)
# ============================================================
print("\nLoading W4A4 quantized transformer (MLX)...")
from macaq_dit_model import load_transformer

quant_model = load_transformer(config)
print(f"  Quantized model built: {quant_model.__class__.__name__}")

from safetensors.mlx import load_file
weights = load_file(os.path.join(output_dir, "model.safetensors"))
print(f"  Loaded {len(weights)} weight tensors")

quant_model.update(weights)
print("  Weights applied")
quant_model.eval()

# ============================================================
# 3. Create dummy inputs (matching FLUX transformer signature)
# ============================================================
print("\nCreating dummy inputs...")

# FLUX transformer inputs:
# hidden_states: (batch, seq_len, in_channels) - typically (1, 4096, 128) for 512x512
# encoder_hidden_states: (batch, seq_len, joint_attention_dim) - (1, 512, 7680)
# pooled_projections: (batch, timestep_guidance_channels) - (1, 256)
# timestep: (batch,) - scalar timestep
# guidance: (batch,) - guidance scale

batch = 1
seq_len = 4096  # 64x64 patches for 512x512
in_channels = config["in_channels"]  # 128
joint_attention_dim = config["joint_attention_dim"]  # 7680
timestep_guidance_channels = config["timestep_guidance_channels"]  # 256

# PyTorch inputs
hidden_states_pt = torch.randn(batch, seq_len, in_channels, dtype=torch.bfloat16)
encoder_hidden_states_pt = torch.randn(batch, 512, joint_attention_dim, dtype=torch.bfloat16)
pooled_projections_pt = torch.randn(batch, timestep_guidance_channels, dtype=torch.bfloat16)
timestep_pt = torch.tensor([500], dtype=torch.long)
guidance_pt = torch.tensor([3.5], dtype=torch.bfloat16)

# MLX inputs (same data)
hidden_states_mlx = mx.array(hidden_states_pt.numpy())
encoder_hidden_states_mlx = mx.array(encoder_hidden_states_pt.numpy())
pooled_projections_mlx = mx.array(pooled_projections_pt.numpy())
timestep_mlx = mx.array(timestep_pt.numpy())
guidance_mlx = mx.array(guidance_pt.numpy())

print(f"  hidden_states: {hidden_states_pt.shape}")
print(f"  encoder_hidden_states: {encoder_hidden_states_pt.shape}")
print(f"  pooled_projections: {pooled_projections_pt.shape}")
print(f"  timestep: {timestep_pt.shape}")
print(f"  guidance: {guidance_pt.shape}")

# ============================================================
# 4. Run BF16 forward pass
# ============================================================
print("\nRunning BF16 forward pass...")
torch.cuda.synchronize() if torch.cuda.is_available() else None
t0 = time.time()
with torch.no_grad():
    bf16_output = bf16_model(
        hidden_states=hidden_states_pt,
        encoder_hidden_states=encoder_hidden_states_pt,
        pooled_projections=pooled_projections_pt,
        timestep=timestep_pt,
        guidance=guidance_pt,
        return_dict=False,
    )[0]
torch.cuda.synchronize() if torch.cuda.is_available() else None
bf16_time = time.time() - t0
print(f"  BF16 time: {bf16_time:.2f}s")
print(f"  BF16 output shape: {bf16_output.shape}")
print(f"  BF16 output stats: mean={bf16_output.mean():.4f}, std={bf16_output.std():.4f}")

# ============================================================
# 5. Run W4A4 quantized forward pass
# ============================================================
print("\nRunning W4A4 quantized forward pass...")
t0 = time.time()
quant_output = quant_model(
    hidden_states=hidden_states_mlx,
    encoder_hidden_states=encoder_hidden_states_mlx,
    pooled_projections=pooled_projections_mlx,
    timestep=timestep_mlx,
    guidance=guidance_mlx,
)
mx.eval(quant_output)
quant_time = time.time() - t0
print(f"  Quant time: {quant_time:.2f}s")
print(f"  Quant output shape: {quant_output.shape}")
print(f"  Quant output stats: mean={quant_output.mean():.4f}, std={quant_output.std():.4f}")

# ============================================================
# 6. Compare outputs
# ============================================================
print("\nComparing outputs...")
bf16_np = bf16_output.float().numpy()
quant_np = np.array(quant_output)

mse = np.mean((bf16_np - quant_np) ** 2)
mae = np.mean(np.abs(bf16_np - quant_np))
psnr = 20 * np.log10(1.0 / np.sqrt(mse)) if mse > 0 else float('inf')  # normalized
cosine_sim = np.dot(bf16_np.flatten(), quant_np.flatten()) / (np.linalg.norm(bf16_np.flatten()) * np.linalg.norm(quant_np.flatten()))

print(f"  MSE:        {mse:.6f}")
print(f"  MAE:        {mae:.6f}")
print(f"  PSNR:       {psnr:.2f} dB")
print(f"  Cosine sim: {cosine_sim:.6f}")
print(f"  Speedup:    {bf16_time / quant_time:.2f}x")

print("\n" + "=" * 60)
print("SMOKE TEST COMPLETE")
print("=" * 60)
