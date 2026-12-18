#!/usr/bin/env python3
"""
Load model with diffusers, convert weights to MLX format, save safetensors
for the committed macaq_dit.py which uses mlx_lm.load().
"""
import sys, json
from pathlib import Path

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

cfg = json.load(open("/Users/hermit.dave/Projects/ml/macaq-mlx/flux2-klein-w4a4-config.json"))
print("Config loaded: head_dim={}, num_layers={}".format(
    cfg.get("attention_head_dim"), cfg.get("num_layers")))

from diffusers import Flux2Transformer2DModel
import torch
import numpy as np
import mlx.core as mx
import mlx.nn as nn

model_dir = Path("/Volumes/External/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/e7b7dc27f91deacad38e78976d1f2b499d76a294/")
transformer = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
transformer.eval()
print(f"Loaded model: {type(transformer)}")

output_dir = Path("output/flux2-klein-w4a4-mlx")
output_dir.mkdir(parents=True, exist_ok=True)
with open(output_dir / "config.json", "w") as f:
    json.dump(cfg, f, indent=2)

print("Converting weights to MLX format...")
from safetensors.torch import save_file
safe_params = {}

param_count = 0
for name, param in transformer.state_dict().items():
    if isinstance(param, torch.Tensor):
        # Convert PyTorch tensor -> MLX array -> numpy -> save_file
        arr = mx.array(param.cpu().detach().numpy())
        # Convert MLX array to numpy using np.array()
        np_arr = np.array(arr)
        safe_params[name] = np_arr
        param_count += param.numel()
        if param_count % 1000000 < 1000000:
            print(f"  Converted param #{param_count//1000000}M params")

print(f"Converted {len(safe_params)} parameters, {param_count:,} elements total")

print(f"Saving: {output_dir}")
save_file(safe_params, output_dir / "model.safetensors")
print("Conversion complete")
