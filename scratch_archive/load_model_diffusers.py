#!/usr/bin/env python3
"""
Load the model using diffusers and prepare for MACaQ W4A4 pipeline.

The committed macaq_dit.py uses mlx_lm.utils.load which is designed for LLMs,
not Diffusion Transformers. This script loads the model using diffusers and
converts it to MLX format, then saves the transformed model to a local path
so that mlx_lm.load() can load it.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

# Load config from the config file
cfg_path = Path("/Users/hermit.dave/Projects/ml/macaq-mlx/flux2-klein-w4a4-config.json")
cfg = json.load(open(cfg_path))

print("Config loaded: head_dim={}, num_layers={}".format(
    cfg.get("attention_head_dim"), cfg.get("num_layers")))

# Load the model using diffusers
print("Loading model using diffusers...")
from diffusers import Flux2Transformer2DModel

# Load from the local directory where mlx_lm.load() downloaded the files
model_dir = Path("/Volumes/External/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/e7b7dc27f91deacad38e78976d1f2b499d76a294/")
print(f"Loading from {model_dir}")

# The model_index.json points to the blobs, so we use from_single_file
model = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
model.eval()
print(f"Model loaded: {type(model)}")
print(f"transformer_blocks: {len(model.transformer_blocks)}")
print(f"single_transformer_blocks: {len(model.single_transformer_blocks)}")

# Save the model in a format that MLX can load
output_dir = Path("output/flux2-klein-w4a4-mlx")
output_dir.mkdir(parents=True, exist_ok=True)

# Export the model as a safetensors file
model.save_pretrained(output_dir)
print(f"Model saved to {output_dir}")

# Save the config file
with open(output_dir / "config.json", "w") as f:
    json.dump(cfg, f, indent=2)
print(f"Config saved to {output_dir / 'config.json'}")

print("Model loading complete")
