
import sys
from pathlib import Path
sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
import torch
import mlx.core as mx
import mlx.nn as nn

model_dir = Path("output/flux2-klein-w4a4-mlx")
model_pt = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
model_pt.eval()

print("PyTorch model structure:")
print("  transformer_blocks:", type(model_pt.transformer_blocks))
print("  single_transformer_blocks:", type(model_pt.single_transformer_blocks))

# Check what modules are Linear
linear_count = 0
for name, module in model_pt.named_modules():
    if isinstance(module, torch.nn.Linear):
        linear_count += 1
        if linear_count <= 3:
            print(f"  Linear layer: {name}, shape={dict(module.named_parameters())['weight'].shape}")

print(f"Total Linear layers: {linear_count}")
