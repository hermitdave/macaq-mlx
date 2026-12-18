#!/usr/bin/env python3
"""
Modified pipeline: use diffusers to load the model, convert to MLX, run MACaQ.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

cfg = json.load(open("/Users/hermit.dave/Projects/ml/macaq-mlx/flux2-klein-w4a4-config.json"))
print("Config loaded: head_dim={}, num_layers={}".format(
    cfg.get("attention_head_dim"), cfg.get("num_layers")))

from diffusers import Flux2Transformer2DModel
import torch
import mlx.core as mx
import mlx.nn as nn

model_dir = Path("/Volumes/External/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/e7b7dc27f91deacad38e78976d1f2b499d76a294/")
transformer = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
transformer.eval()
print(f"Loaded: {type(transformer)}")

output_dir = Path("output/flux2-klein-w4a4-mlx")
output_dir.mkdir(parents=True, exist_ok=True)

# Convert to MLX
print("Converting to MLX...")
safe_params = {}
count = 0
total = 0
for name, param in transformer.state_dict().items():
    if isinstance(param, torch.Tensor):
        mx_arr = mx.array(param.cpu().detach().numpy())
        np_out = mx_arr.numpy() if hasattr(mx_arr, 'numpy') else None
        # Use numpy conversion
        import numpy as np
        np_out = np.array(mx_arr) if np_out is None else np_out
        safe_params[name] = np_out
        count += 1
        total += param.numel()
        if count % 20 == 0:
            print(f"  {count} tensors, {total:,} elements")

print(f"Converted {count} tensors, {total:,} elements")
save_file = __import__('safetensors.torch').save_file
save_file(safe_params, output_dir / "model.safetensors")

with open(output_dir / "config_mlx.json", "w") as f:
    json.dump(cfg, f, indent=2)

print(f"Saved: {output_dir}")
print("COMPLETE")
