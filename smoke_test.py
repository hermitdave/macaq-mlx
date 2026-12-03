#!/usr/bin/env python3
"""Smoke test: Compare BF16 vs W4A4 quantized FLUX.2-klein"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import torch
from diffusers import Flux2Transformer2DModel
from diffusers import FluxPipeline
from PIL import Image
import mlx.core as mx
import mlx.nn as nn

# Paths
output_dir = "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates"
config_path = os.path.join(output_dir, "config.json")

# Test prompt
prompt = "A futuristic cityscape at sunset, neon lights reflecting on wet streets, cyberpunk aesthetic, highly detailed"
seed = 42
height = 512
width = 512
num_inference_steps = 6
guidance_scale = 3.5

print("=" * 60)
print("SMOKE TEST: BF16 vs W4A4 Quantized FLUX.2-klein")
print("=" * 60)
print(f"Prompt: {prompt}")
print(f"Seed: {seed}")
print(f"Size: {height}x{width}")
print(f"Steps: {num_inference_steps}")
print()

# ============================================================
# 1. Load BF16 model and generate
# ============================================================
print("Loading BF16 model...")
bf16_model = Flux2Transformer2DModel.from_pretrained(
    output_dir,
    torch_dtype=torch.bfloat16,
    subfolder="",  # model files are directly in output_dir
    low_cpu_mem_usage=True,
)
print(f"  BF16 model loaded: {bf16_model.__class__.__name__}")

# Create pipeline with BF16 transformer
pipe_bf16 = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B",
    transformer=bf16_model,
    torch_dtype=torch.bfloat16,
)
pipe_bf16 = pipe_bf16.to("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

print("Generating with BF16...")
generator = torch.Generator(device=pipe_bf16.device).manual_seed(seed)
image_bf16 = pipe_bf16(
    prompt=prompt,
    height=height,
    width=width,
    num_inference_steps=num_inference_steps,
    guidance_scale=guidance_scale,
    generator=generator,
).images[0]

bf16_path = os.path.join(output_dir, "smoke_bf16.png")
image_bf16.save(bf16_path)
print(f"  Saved: {bf16_path}")

# ============================================================
# 2. Load W4A4 quantized model and generate
# ============================================================
print("\nLoading W4A4 quantized model...")

# Load config with macaq metadata
import json
with open(config_path) as f:
    config = json.load(f)

# Verify macaq metadata exists
assert "macaq" in config, "config.json missing macaq metadata!"
print(f"  Format: {config['macaq']['format']}")
print(f"  Family: {config['macaq']['family']}")
print(f"  Modules: {len(config['macaq']['modules'])}")

# Build quantized model using macaq_dit_model loader
from macaq_dit_model import load_transformer

quant_model = load_transformer(config)
print(f"  Quantized model built: {quant_model.__class__.__name__}")

# Load weights from safetensors
from safetensors.mlx import load_file
weights = load_file(os.path.join(output_dir, "model.safetensors"))
print(f"  Loaded {len(weights)} weight tensors")

# Apply weights to quantized model
quant_model.update(weights)
print("  Weights applied")

# Create pipeline with quantized transformer
pipe_quant = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.2-klein-4B",
    transformer=None,  # We'll set it manually
    torch_dtype=torch.bfloat16,
)
pipe_quant.transformer = quant_model
pipe_quant = pipe_quant.to("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

print("Generating with W4A4 quantized...")
generator = torch.Generator(device=pipe_quant.device).manual_seed(seed)
image_quant = pipe_quant(
    prompt=prompt,
    height=height,
    width=width,
    num_inference_steps=num_inference_steps,
    guidance_scale=guidance_scale,
    generator=generator,
).images[0]

quant_path = os.path.join(output_dir, "smoke_quant.png")
image_quant.save(quant_path)
print(f"  Saved: {quant_path}")

# ============================================================
# 3. Compare and create side-by-side
# ============================================================
print("\nCreating side-by-side comparison...")
from PIL import ImageDraw, ImageFont

# Create comparison image
comp_width = width * 2 + 20
comp_height = height + 60
comparison = Image.new("RGB", (comp_width, comp_height), "white")
comparison.paste(image_bf16, (0, 40))
comparison.paste(image_quant, (width + 20, 40))

# Add labels
draw = ImageDraw.Draw(comparison)
try:
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 24)
except:
    font = ImageFont.load_default()

draw.text((width // 2 - 60, 5), "BF16 (Reference)", fill="black", font=font)
draw.text((width + 20 + width // 2 - 80, 5), "W4A4 Quantized", fill="black", font=font)
draw.text((10, height + 45), f"Prompt: {prompt[:80]}...", fill="gray", font=font)

comp_path = os.path.join(output_dir, "smoke_comparison.png")
comparison.save(comp_path)
print(f"  Saved comparison: {comp_path}")

# Compute pixel difference
import numpy as np
bf16_arr = np.array(image_bf16).astype(np.float32)
quant_arr = np.array(image_quant).astype(np.float32)

mse = np.mean((bf16_arr - quant_arr) ** 2)
mae = np.mean(np.abs(bf16_arr - quant_arr))
psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float('inf')

print("\n" + "=" * 60)
print("PIXEL-LEVEL COMPARISON")
print("=" * 60)
print(f"MSE:  {mse:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"PSNR: {psnr:.2f} dB")
print()
print(f"BF16 image:  {bf16_path}")
print(f"Quant image: {quant_path}")
print(f"Comparison:  {comp_path}")
print("=" * 60)
