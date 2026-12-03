
import sys
from pathlib import Path
sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
import torch

model_dir = Path("output/flux2-klein-w4a4-mlx")
model_pt = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
model_pt.eval()

print("Inspecting module names...")
for name, module in model_pt.named_modules():
    if "transformer" in name.lower() or "single" in name.lower():
        print(f"  {name}, type={type(module).__name__}")
