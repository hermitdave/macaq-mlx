
import sys
from pathlib import Path
sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

from macaq_dit import targets_dit
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
import torch

model_dir = Path("output/flux2-klein-w4a4-mlx")
model_pt = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
model_pt.eval()

print("Testing targets_dit with PyTorch model...")
layers = targets_dit(model_pt)
print(f"targets_dit found {len(layers)} layers")
for name, mod in layers[:5]:
    print(f"  {name}, weight shape={dict(mod.named_parameters())['weight'].shape}")
print(f"Total layers: {len(layers)}")
