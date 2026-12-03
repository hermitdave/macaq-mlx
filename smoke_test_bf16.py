#!/usr/bin/env python3
"""BF16 reference forward pass for comparison"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import torch
import time
import numpy as np

output_dir = "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates"

print("=" * 60)
print("REFERENCE: BF16 Transformer Forward Pass (PyTorch)")
print("=" * 60)

# Load BF16 transformer
from diffusers import Flux2Transformer2DModel

bf16_model = Flux2Transformer2DModel.from_pretrained(
    output_dir,
    torch_dtype=torch.bfloat16,
    subfolder="",
    low_cpu_mem_usage=True,
)
bf16_model.eval()
print(f"BF16 model loaded: {bf16_model.__class__.__name__}")
print(f"Device: {next(bf16_model.parameters()).device}")

# Test a single attention layer (matching the MLX test)
# Get the to_q layer from transformer_blocks.0.attn
to_q_layer = bf16_model.transformer_blocks[0].attn.to_q
print(f"\nLayer: transformer_blocks.0.attn.to_q")
print(f"  in_features: {to_q_layer.in_features}")
print(f"  out_features: {to_q_layer.out_features}")

# Test forward pass
x = torch.randn(1, 128, 3072, dtype=torch.bfloat16)

t0 = time.time()
with torch.no_grad():
    y = to_q_layer(x)
elapsed = time.time() - t0

print(f"\nForward pass:")
print(f"  Input shape: {x.shape}")
print(f"  Output shape: {y.shape}")
print(f"  Time: {elapsed*1000:.2f} ms")
print(f"  Output stats: mean={y.float().mean():.4f}, std={y.float().std():.4f}, min={y.float().min():.4f}, max={y.float().max():.4f}")

# Test 4 layers
layers = [
    bf16_model.transformer_blocks[0].attn.to_q,
    bf16_model.transformer_blocks[0].attn.to_k,
    bf16_model.transformer_blocks[0].attn.to_v,
    bf16_model.transformer_blocks[0].attn.to_out[0],
]

x = torch.randn(1, 64, 3072, dtype=torch.bfloat16)

t0 = time.time()
with torch.no_grad():
    for layer in layers:
        x = layer(x)
elapsed = time.time() - t0

print(f"\nStack of 4 layers:")
print(f"  Final output shape: {x.shape}")
print(f"  Time: {elapsed*1000:.2f} ms")
print(f"  Output stats: mean={x.float().mean():.4f}, std={x.float().std():.4f}")

print("\n" + "=" * 60)
print("BF16 REFERENCE COMPLETE")
print("=" * 60)
