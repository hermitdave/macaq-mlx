#!/usr/bin/env python3
"""Debug mx.quantize for large layers"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import mlx.core as mx
import numpy as np
from macaq_dit import rotate_block, compute_d1_scale

# Load problematic layer weights
from safetensors.mlx import load_file
weights = load_file("/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates/model.safetensors")

# Get BF16 reference for comparison
import torch
from diffusers import Flux2Transformer2DModel
bf16_path = "/Users/hermit.dave/.cache/huggingface/hub/models--black-forest-labs--FLUX.2-klein-4B/snapshots/e7b7dc27f91deacad38e78976d1f2b499d76a294/transformer/"
model_bf16 = Flux2Transformer2DModel.from_pretrained(bf16_path, torch_dtype=torch.bfloat16)
model_bf16.eval()

# Test problematic layer
layer_name = "transformer_blocks__0__ff__linear_in"
pt_name = layer_name.replace("__", ".")
bf16_layer = dict(model_bf16.named_modules()).get(pt_name)
W = bf16_layer.weight.data.to(torch.float32).numpy().astype(np.float32)

print(f"Original W: shape={W.shape}, mean={W.mean():.4f}, std={W.std():.4f}")

# Simulate the quantization pipeline
W_mx = mx.array(W, dtype=mx.float32)

# Compute dummy Hessian for pre-scale
Hdiag = mx.ones((W.shape[1],), dtype=mx.float32)
t = compute_d1_scale(W_mx, Hdiag, n_tokens=200000)
print(f"pre_scale t: shape={t.shape}, mean={t.mean():.4f}, std={t.std():.4f}")

# Rotate
Wp = rotate_block(W_mx)
print(f"Rotated Wp: shape={Wp.shape}, mean={Wp.mean():.4f}, std={Wp.std():.4f}")

# Quantize with mx.quantize
print("\nRunning mx.quantize...")
try:
    q, sc = mx.quantize(Wp, bits=4, group_size=32, mode="mxfp4")
    print(f"q shape: {q.shape}, dtype: {q.dtype}")
    print(f"sc shape: {sc.shape}, dtype: {sc.dtype}")
    print(f"sc stats: min={sc.min():.4f}, max={sc.max():.4f}, mean={sc.mean():.4f}")
    
    # Check log2 scales
    log2s = mx.log2(sc)
    print(f"log2s: min={log2s.min():.4f}, max={log2s.max():.4f}, mean={log2s.mean():.4f}")
    
    # Check E8M0 conversion
    e8m0 = (log2s + 127).astype(mx.uint8)
    print(f"E8M0: min={e8m0.min()}, max={e8m0.max()}, mean={e8m0.mean():.2f}")
    print(f"  0 count: {(e8m0 == 0).sum().item()}")
    print(f"  255 count: {(e8m0 == 255).sum().item()}")
    
except Exception as e:
    print(f"mx.quantize ERROR: {e}")
    import traceback
    traceback.print_exc()

# Also test a working layer
print("\n\n=== Testing working layer: transformer_blocks__0__attn__to_q ===")
layer_name2 = "transformer_blocks__0__attn__to_q"
pt_name2 = layer_name2.replace("__", ".")
bf16_layer2 = dict(model_bf16.named_modules()).get(pt_name2)
W2 = bf16_layer2.weight.data.to(torch.float32).numpy().astype(np.float32)

W_mx2 = mx.array(W2, dtype=mx.float32)
Hdiag2 = mx.ones((W2.shape[1],), dtype=mx.float32)
t2 = compute_d1_scale(W_mx2, Hdiag2, n_tokens=200000)
Wp2 = rotate_block(W_mx2)

try:
    q2, sc2 = mx.quantize(Wp2, bits=4, group_size=32, mode="mxfp4")
    print(f"q shape: {q2.shape}, sc shape: {sc2.shape}")
    log2s2 = mx.log2(sc2)
    print(f"log2s: min={log2s2.min():.4f}, max={log2s2.max():.4f}")
    e8m0_2 = (log2s2 + 127).astype(mx.uint8)
    print(f"E8M0: min={e8m0_2.min()}, max={e8m0_2.max()}")
    print(f"  0 count: {(e8m0_2 == 0).sum().item()}")
    print(f"  255 count: {(e8m0_2 == 255).sum().item()}")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()