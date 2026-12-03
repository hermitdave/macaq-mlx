
import sys
from pathlib import Path
sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
import torch
import mlx.nn as nn
import torch.nn as tnn

model_dir = Path("output/flux2-klein-w4a4-mlx")
model_pt = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
model_pt.eval()

print("Testing targets_dit...")
import inspect

# Check if targets_dit is callable
print("targets_dit defined:", 'targets_dit' in dir())

# Try calling targets_dit
try:
    layers = targets_dit(model_pt)
    print(f"targets_dit found {len(layers)} layers")
    for name, mod in layers[:5]:
        print(f"  {name}, type={type(mod)}")
except Exception as e:
    print(f"Error in targets_dit: {e}")
    print(traceback.format_exc())
