#!/usr/bin/env python3
"""Combine quantized weight files into a single safetensors + merge macaq metadata into config.json"""

import json
import os
import sys
from pathlib import Path
import numpy as np
import mlx.core as mx
from safetensors import safe_open
from safetensors.mlx import save_file

# Paths
output_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates")
config_path = output_dir / "config.json"
macaq_path = output_dir / "macaq.json"
safetensors_path = output_dir / "model.safetensors"

# Load config and macaq manifest
with open(config_path) as f:
    config = json.load(f)

with open(macaq_path) as f:
    macaq = json.load(f)

# Merge macaq metadata into config
config["macaq"] = {
    "format": macaq["format"],
    "format_version": macaq["format_version"],
    "block": macaq["block"],
    "family": macaq["family"],
    "modules": macaq["modules"]
}

# Save updated config
with open(config_path, "w") as f:
    json.dump(config, f, indent=2)
print(f"Updated config.json with macaq metadata")

# Collect all weight files
weight_files = {}
for f in output_dir.iterdir():
    if f.suffix in [".W_packed", ".W_scales", ".pre_scale", ".bias"]:
        name = f.stem  # e.g., "transformer_blocks__0__attn__to_q"
        if name not in weight_files:
            weight_files[name] = {}
        weight_files[name][f.suffix] = f

print(f"Found {len(weight_files)} modules with quantized weights")

# Load all weights into a dict for safetensors
tensors = {}

for name, files in weight_files.items():
    # W_packed: [out, in//8] uint32 (8 4-bit values per uint32)
    if ".W_packed" in files:
        data = np.fromfile(str(files[".W_packed"]), dtype=np.uint32)
        spec = macaq["modules"][name]
        out_dim = spec["out"]
        in_dim = spec["in"]
        data = data.reshape(out_dim, in_dim // 8)  # packed: 8 values per uint32
        tensors[f"{name}.W_packed"] = mx.array(data)
        print(f"  {name}.W_packed: {data.shape} ({data.dtype})")

    # W_scales: saved as [out, in//32] uint8 (already downsampled)
    if ".W_scales" in files:
        data = np.fromfile(str(files[".W_scales"]), dtype=np.uint8)
        spec = macaq["modules"][name]
        out_dim = spec["out"]
        in_dim = spec["in"]
        data = data.reshape(out_dim, in_dim // 32)  # Already downsampled
        tensors[f"{name}.W_scales"] = mx.array(data)
        print(f"  {name}.W_scales: {data.shape} ({data.dtype})")

    # pre_scale: [in] bf16 (stored as float32)
    if ".pre_scale" in files:
        data = np.fromfile(str(files[".pre_scale"]), dtype=np.float32)  # stored as float32
        spec = macaq["modules"][name]
        in_dim = spec["in"]
        data = data.reshape(in_dim)
        # Save as float32 (safetensors doesn't support bfloat16 directly)
        tensors[f"{name}.pre_scale"] = mx.array(data, dtype=mx.float32)
        print(f"  {name}.pre_scale: {data.shape} (float32)")

    # bias: [out] bf16 (optional)
    if ".bias" in files:
        data = np.fromfile(str(files[".bias"]), dtype=np.uint16)  # bf16 is 2 bytes
        spec = macaq["modules"][name]
        out_dim = spec["out"]
        data = data.reshape(out_dim)
        # Save as float32
        tensors[f"{name}.bias"] = mx.array(data, dtype=mx.float32)
        print(f"  {name}.bias: {data.shape} (float32)")

# Save combined safetensors
save_file(tensors, str(safetensors_path))
print(f"\nSaved combined safetensors to {safetensors_path}")
print(f"Total tensors: {len(tensors)}")
print(f"File size: {safetensors_path.stat().st_size / 1e9:.2f} GB")
