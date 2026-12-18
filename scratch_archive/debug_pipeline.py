#!/usr/bin/env python3
"""Debug full quantization pipeline for one large layer"""

import os
os.environ["PYTHONPATH"] = "/Users/hermit.dave/Projects/ml/macaq-mlx:" + os.environ.get("PYTHONPATH", "")

import mlx.core as mx
import numpy as np
from macaq_dit import (
    rotate_block, compute_d1_scale, quantize_layer,
    unpack_mxfp4, pack_mxfp4, screen_exponents, flip_refine
)

# Load BF16 reference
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

print(f"=== {layer_name} (in={W.shape[1]}, out={W.shape[0]}) ===")
print(f"Original W: mean={W.mean():.4f}, std={W.std():.4f}")

W_mx = mx.array(W, dtype=mx.float32)
Hdiag = mx.ones((W.shape[1],), dtype=mx.float32)
t = compute_d1_scale(W_mx, Hdiag, n_tokens=200000)

# Step 1: Rotate
Wp = rotate_block(W_mx)
print(f"\n1. Rotated Wp: mean={Wp.mean():.4f}, std={Wp.std():.4f}")

# Step 2: mx.quantize
q, sc = mx.quantize(Wp, bits=4, group_size=32, mode="mxfp4")
print(f"\n2. mx.quantize: q={q.shape}, sc={sc.shape}")
print(f"   sc (uint8): min={sc.min()}, max={sc.max()}")

# Step 3: unpack_mxfp4
sidx, log2s = unpack_mxfp4(q, sc)
print(f"\n3. unpack_mxfp4: sidx={sidx.shape}, log2s={log2s.shape}")
print(f"   log2s: min={log2s.min():.4f}, max={log2s.max():.4f}")

# Step 4: screen_exponents
print(f"\n4. screen_exponents...")
Hdiag_flip = mx.ones((W.shape[0],), dtype=mx.float32)  # dummy
try:
    sidx_s, log2s_s = screen_exponents(Wp, sidx, log2s, Hdiag, offsets=(-1, 0, 1))
    print(f"   sidx_s={sidx_s.shape}, log2s_s={log2s_s.shape}")
    print(f"   log2s_s: min={log2s_s.min():.4f}, max={log2s_s.max():.4f}")
except Exception as e:
    print(f"   ERROR: {e}")
    import traceback
    traceback.print_exc()
    sidx_s, log2s_s = sidx, log2s

# Step 5: flip_refine
print(f"\n5. flip_refine (1 iteration)...")
try:
    sidx_f, sweeps = flip_refine(sidx_s, log2s_s, Wp, Hdiag_flip, 1)
    print(f"   sidx_f={sidx_f.shape}, sweeps={sweeps}")
    print(f"   log2s_s (unchanged): min={log2s_s.min():.4f}, max={log2s_s.max():.4f}")
except Exception as e:
    print(f"   ERROR: {e}")
    import traceback
    traceback.print_exc()
    sidx_f = sidx_s

# Step 6: pack_mxfp4
print(f"\n6. pack_mxfp4...")
packed, scales = pack_mxfp4(sidx_f, log2s_s)
print(f"   packed={packed.shape}, scales={scales.shape}")
print(f"   scales (uint8): min={scales.min()}, max={scales.max()}")

# Step 7: dequantize and verify
print(f"\n7. Dequantize and verify...")
W_dequant = mx.dequantize(packed, scales, group_size=32, bits=4, mode="mxfp4")
print(f"   W_dequant: mean={W_dequant.mean():.4f}, std={W_dequant.std():.4f}")
print(f"   has_nan: {mx.isnan(W_dequant).any().item()}")

# Compare with original
diff = mx.abs(W_dequant - W_mx).mean()
rel = diff / mx.abs(W_mx).mean()
print(f"   Mean abs diff: {diff:.6f}, Rel: {rel*100:.2f}%")