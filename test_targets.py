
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

# Test the targets_dit function
import inspect
print("targets_dit source:")
print(inspect.getsource(targets_dit))
