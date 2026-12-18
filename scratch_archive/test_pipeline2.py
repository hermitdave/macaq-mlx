
import sys, time
from pathlib import Path
sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

from macaq_dit import targets_dit
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
import torch

model_dir = Path("output/flux2-klein-w4a4-mlx")
model_pt = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
model_pt.eval()

print("Step 1: Loading PyTorch model", flush=True)
t0 = time.time()
layers = targets_dit(model_pt)
print(f"Step 2: targets_dit found {len(layers)} layers, time: {time.time()-t0:.1f}s", flush=True)

if len(layers) > 0:
    name, mod = layers[0]
    W = mod.weight.data
    print(f"  Layer 0: {name}, weight shape: {W.shape}, dtype: {W.dtype}", flush=True)
else:
    print("  No layers found!", flush=True)
