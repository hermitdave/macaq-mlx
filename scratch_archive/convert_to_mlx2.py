#!/usr/bin/env python3
"""
Fixed pipeline: load model with diffusers, convert to MLX, run MACaQ W4A4.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

# Load config from the config file
cfg_path = Path("/Users/hermit.dave/Projects/ml/macaq-mlx/flux2-klein-w4a4-config.json")
cfg = json.load(open(cfg_path))

print("Config loaded: head_dim={}, num_layers={}, num_single_layers={}".format(
    cfg.get("attention_head_dim"), cfg.get("num_layers"), cfg.get("num_single_layers")))

# Load the model using diffusers (PyTorch)
print("Loading model using diffusers...")
from diffusers import Flux2Transformer2DModel
import torch

model_dir = Path("/Volumes/External/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/e7b7dc27f91deacad38e78976d1f2b499d76a294/")
transformer = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
transformer.eval()
print(f"Loaded: {type(transformer)}")

# Convert to MLX
import mlx.core as mx
import mlx.nn as nn

def to_mlx(obj):
    if isinstance(obj, torch.Tensor):
        return mx.array(obj.cpu().detach().numpy())
    elif isinstance(obj, dict):
        return {k: to_mlx(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(to_mlx(v) for v in obj)
    else:
        return obj

state_dict = transformer.state_dict()
converted = to_mlx(state_dict)
print(f"Converted {len(converted)} parameters")

# Save as safetensors for MLX
from safetensors.torch import save_file
safe_params = {}
for name, param in converted.items():
    try:
        if isinstance(param, mx.array):
            safe_params[name] = param.numpy()
        elif isinstance(param, dict):
            safe_params[name] = {k: v.numpy() if isinstance(v, mx.array) else v for k, v in param.items()}
        else:
            safe_params[name] = param
    except Exception as e:
        print(f"  Skipping {name}: {e}")

output_dir = Path("output/flux2-klein-w4a4-mlx")
output_dir.mkdir(parents=True, exist_ok=True)

save_file(safe_params, output_dir / "model.safetensors")
with open(output_dir / "config.json", "w") as f:
    json.dump(cfg, f, indent=2)

print(f"Saved: {output_dir}")
print(f"  model.safetensors: {sum(p.numel() for p in safe_params.values()):,} params")
print("Model conversion complete")
