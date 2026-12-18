
import sys, time
from pathlib import Path
sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

import mlx.core as mx
import mlx.nn as nn
import torch
import torch.nn as tnn

from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from macaq_dit import targets_dit, quantize_layer, compute_d1_scale

print("Step 1: Loading PyTorch model...", flush=True)
model_dir = Path("output/flux2-klein-w4a4-mlx")
model_pt = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
model_pt.eval()
print(f"  Model loaded: {type(model_pt)}", flush=True)

print("Step 2: Finding layers...", flush=True)
t0 = time.time()
layers = targets_dit(model_pt)
print(f"  Found {len(layers)} layers in {time.time()-t0:.1f}s", flush=True)

if len(layers) == 0:
    print("  No layers found!", flush=True)
    raise SystemExit(1)

name0, mod0 = layers[0]
# Convert PyTorch tensor to MLX
W0_pt = mod0.weight.data
W0 = mx.array(W0_pt.detach().cpu().numpy(), dtype=mx.float32)
print(f"  First layer: {name0}, weight shape: {W0.shape}", flush=True)

# Test quantize_layer
t_test = compute_d1_scale(W0, mx.ones((W0.shape[1],), dtype=mx.float32), 10)
print(f"  compute_d1_scale OK: t shape {t_test.shape}", flush=True)

packed, scales, pre_scale, bias, od, id_ = quantize_layer(
    W0, Hdiag=mx.ones((W0.shape[1],), dtype=mx.float32), n_tokens=10, t=t_test,
    flips=0, offsets=(-1, 0, 1), do_flip=False,
    group_size=32, fast_mode=True,
)
print(f"  quantize_layer OK: packed.shape={packed.shape}, scales.shape={scales.shape}", flush=True)

print("Step 3: All tests passed!", flush=True)
