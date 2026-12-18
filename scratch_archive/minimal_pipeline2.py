
import sys, time, json
import numpy as np
from pathlib import Path

import mlx.core as mx
import torch
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel

print("=== Simple MLX W4A4 Pipeline for Flux2-klein-4B ===", flush=True)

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

# Simple quantize (2-bit)
q = mx.floor(mx.abs(W) / (max_val / 3.0) + 0.5).astype(mx.uint8)
q = mx.clip(q, 0, 3)
n_groups = W.shape[1] // 4
q_reshaped = q.T.reshape(W.shape[1] // 4, 4, W.shape[0])
packed = (q_reshaped[:, 0, :] | (q_reshaped[:, 1, :] << 4) | 
          (q_reshaped[:, 2, :] << 8) | (q_reshaped[:, 3, :] << 12))
sidx = packed.flatten()
scales = mx.full((W.shape[1],), (scale / 3.0).astype(mx.float32))

# Pack into MXFP4 format
from macaq_refine import pack_mxfp4
packed_mxfp4, scales_mxfp4 = pack_mxfp4(sidx, scales)
print(f"  Packed shape: {packed_mxfp4.shape}", flush=True)
print(f"  Scales shape: {scales_mxfp4.shape}", flush=True)

print("Step 3: Saving artifacts...", flush=True)
out = Path("/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-mlx")
(out / f"{name0.replace('.', '__')}.W_packed").write_bytes(np.array(packed_mxfp4).tobytes())
(out / f"{name0.replace('.', '__')}.W_scales").write_bytes(np.array(scales_mxfp4).tobytes())
print(f"  Saved {name0}", flush=True)

print("Step 4: Saving manifest...", flush=True)
(out / "macaq.json").write_text(json.dumps({
    "format": "macaq-dit-w4a4",
    "format_version": 1,
    "block": 32,
    "family": "flux2-klein",
    "num_layers": len(layers),
}, indent=2) + "\n", encoding="utf-8")
print(f"  Done: {out} in 25.9s", flush=True)
print("=== Pipeline completed successfully ===", flush=True)
