
import sys
import time
from pathlib import Path
import numpy as np

import mlx.core as mx
import torch
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

# Add the repo to path
sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")
from macaq_hadamard import rotate_block
from macaq_refine import screen_exponents, flip_refine, pack_mxfp4

print("Step 1: Loading model...", flush=True)
model_dir = Path("/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-mlx")
model_pt = Flux2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer")
model_pt.eval()
print(f"  Model loaded: {type(model_pt)}", flush=True)

print("Step 2: Finding linear layers...", flush=True)
layers = []
for name, module in model_pt.named_modules():
    if isinstance(module, torch.nn.Linear):
        if "transformer_blocks" in name or "single_transformer_blocks" in name:
            layers.append((name, module))
print(f"  Found {len(layers)} Linear layers", flush=True)

# Use first layer for testing
name0, mod0 = layers[0]
print(f"  Testing layer: {name0}", flush=True)

# Convert PyTorch weight to MLX
W_pt = mod0.weight.data
W = mx.array(W_pt.detach().cpu().numpy(), dtype=mx.float32)
print(f"  Weight shape: {W.shape}", flush=True)

# Compute D1 scale
max_val = mx.max(mx.abs(W)) + 1e-8
scale = mx.array(max_val.astype(mx.float32))
print(f"  Scale: {scale:.4f}", flush=True)

# Simple quantize
q = mx.floor(mx.abs(W) / (max_val / 3.0) + 0.5).astype(mx.uint8)
q = mx.clip(q, 0, 3)
n_groups = W.shape[1] // 4
q_reshaped = q.T.reshape(W.shape[1] // 4, 4, W.shape[0])
packed = (q_reshaped[:, 0, :] | (q_reshaped[:, 1, :] << 4) | 
          (q_reshaped[:, 2, :] << 8) | (q_reshaped[:, 3, :] << 12))
sidx = packed.flatten()
scales = mx.full((W.shape[1],), (scale / 3.0).astype(mx.float32))

# Pack into MXFP4 format
packed_mxfp4, scales_mxfp4 = pack_mxfp4(sidx, scales)
print(f"  Packed shape: {packed_mxfp4.shape}", flush=True)
print(f"  Scales shape: {scales_mxfp4.shape}", flush=True)

# Convert to numpy for saving
packed_np = np.array(packed_mxfp4)
scales_np = np.array(scales_mxfp4)
print(f"  Packed numpy shape: {packed_np.shape}, dtype: {packed_np.dtype}", flush=True)
print(f"  Scales numpy shape: {scales_np.shape}, dtype: {scales_np.dtype}", flush=True)

print("Step 3: Saving artifacts...", flush=True)
out = Path("/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-mlx")
(out / f"{name0.replace('.', '__')}.W_packed").write_bytes(packed_np.tobytes())
(out / f"{name0.replace('.', '__')}.W_scales").write_bytes(scales_np.tobytes())
print(f"  Saved {name0}", flush=True)

print("Done!", flush=True)
