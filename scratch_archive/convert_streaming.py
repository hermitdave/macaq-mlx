#!/usr/bin/env python3
"""
Streaming conversion: load model with diffusers, convert to MLX, save for
the committed macaq_dit.py which expects mlx_lm.load() to work.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

# Load config
cfg = json.load(open("/Users/hermit.dave/Projects/ml/macaq-mlx/flux2-klein-w4a4-config.json"))
print("Config loaded")

from diffusers import Flux2Transformer2DModel
import torch
import mlx.core as mx
import mlx.nn as nn

model_dir = Path("/Volumes/External/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/e7b7dc27f91deacad38e78976d1f2b499d76a294/")
transformer = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
transformer.eval()
print(f"Loaded model: {type(transformer)}")

# Convert state dict to MLX and save as safetensors
from safetensors.torch import save_file

safe_params = {}
count = 0
total = 0

for name, param in transformer.state_dict().items():
    if isinstance(param, torch.Tensor):
        total += param.numel()
        # Convert to MLX
        arr = mx.array(param.cpu().detach().numpy())
        # Convert back to numpy for safetensors
        safe_params[name] = arr.numpy()
        count += 1
        if count % 50 == 0:
            print(f"  Converted {count}/{len(list(transformer.state_dict().keys()))} params")

print(f"Converted {count} parameters, {total:,} elements")
print(f"Saving to {output_dir}")

output_dir = Path("output/flux2-klein-w4a4-mlx")
output_dir.mkdir(parents=True, exist_ok=True)

save_file(safe_params, output_dir / "model.safetensors")
with open(output_dir / "config.json", "w") as f:
    json.dump(cfg, f, indent=2)

print(f"Done: {output_dir}")
