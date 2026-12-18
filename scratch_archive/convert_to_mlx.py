#!/usr/bin/env python3
"""
Load the model using diffusers, convert to MLX format, and save for the
MACaQ W4A4 pipeline.

The committed macaq_dit.py uses mlx_lm.utils.load which doesn't work for
Diffusion Transformers. This script loads the model with diffusers, converts
it to MLX, and saves the weights in a format that the MLX pipeline can use.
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
print("Loading model using diffusers (PyTorch)...")
from diffusers import Flux2Transformer2DModel
import torch

model_dir = Path("/Volumes/External/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/e7b7dc27f91deacad38e78976d1f2b499d76a294/")
print(f"Loading from {model_dir}")

transformer = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
print(f"Model loaded: {type(transformer)}")

# Convert the PyTorch model to MLX
print("Converting to MLX...")
import mlx.core as mx
import mlx.nn as nn

# Get the state dict (PyTorch CPU)
state_dict = transformer.state_dict()

# Convert all parameters to MLX
def convert_to_mlx(obj):
    if isinstance(obj, torch.Tensor):
        return mx.array(obj.cpu().detach().numpy())
    elif isinstance(obj, dict):
        return {k: convert_to_mlx(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(convert_to_mlx(v) for v in obj)
    else:
        return obj

converted = convert_to_mlx(state_dict)
print(f"Converted {len(converted)} parameters")

# Save as MLX model
# mlx.core.save() saves a model in a format that mlx.load() can load
# But we need to save individual weights for the MACaQ pipeline

# The MACaQ pipeline expects: config.json + safetensors
# Let's save the weights as safetensors

from safetensors import safe_open
from safetensors.torch import save_file

# Filter out parameters that MLX doesn't support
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

print(f"Saving {len(safe_params)} safe parameters")

output_dir = Path("output/flux2-klein-w4a4-mlx")
output_dir.mkdir(parents=True, exist_ok=True)

save_file(safe_params, output_dir / "model.safetensors")
print(f"Model saved to {output_dir / 'model.safetensors'}")

# Save the config
with open(output_dir / "config.json", "w") as f:
    json.dump(cfg, f, indent=2)

print("Conversion complete")
print("The committed macaq_dit.py should now be able to load the model")
