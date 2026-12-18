#!/usr/bin/env python3
"""
Convert the Diffusers model to MLX format for the committed macaq_dit.py.

The committed macaq_dit.py uses mlx_lm.utils.load which expects safetensors
files, but the Diffusers model has a transformer/ directory. We need to
convert the model to MLX format and save it in a compatible way.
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
print(f"Loaded: {type(transformer)}")

output_dir = Path("output/flux2-klein-w4a4-mlx")
output_dir.mkdir(parents=True, exist_ok=True)
with open(output_dir / "config.json", "w") as f:
    json.dump(cfg, f, indent=2)

print("Converting weights...")
safe_params = {}
count = 0
for name, param in transformer.state_dict().items():
    if isinstance(param, torch.Tensor):
        mx_arr = mx.array(param.cpu().detach().numpy())
        np_out = np.array(mx_arr)
        safe_params[name] = np_out
        count += 1
        if count % 50 == 0:
            print(f"  {count} tensors done")

print(f"Converted {count} tensors")
save_file(safe_params, output_dir / "model.safetensors")
print(f"Saved: {output_dir}")
print("COMPLETE")
