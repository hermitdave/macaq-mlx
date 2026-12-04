#!/usr/bin/env python3
"""Guard tests for MACaQLinear.quant_mode (w4a4 default / w4a16 opt-in)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mlx.core as mx

from macaq_model import MACaQLinear


def check(name, cond, extra=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        raise SystemExit(1)


print("=" * 60)
print("W4A16 mode guard tests")
print("=" * 60)

# 1) default is w4a4
layer = MACaQLinear(64, 32, block=32)
check("default quant_mode is w4a4", layer.quant_mode == "w4a4", layer.quant_mode)

# 2) unknown mode fails loudly instead of silently falling back
try:
    MACaQLinear(64, 32, block=32, quant_mode="w8a8")
    check("unknown quant_mode raises ValueError", False)
except ValueError as e:
    check("unknown quant_mode raises ValueError", "w8a8" in str(e), str(e))

# 3) valid modes construct
for mode in ("w4a4", "w4a16"):
    m = MACaQLinear(64, 32, block=32, quant_mode=mode)
    check(f"constructs with {mode}", m.quant_mode == mode)

# 4) w4a16 ignores the fused GEMV shortcut (which would return W4A4 output)
W = mx.random.normal((32, 64)).astype(mx.bfloat16)
packed, scales = mx.quantize(W, bits=4, group_size=32, mode="mxfp4")

def make(mode, fused):
    l = MACaQLinear(64, 32, block=32, rotate=False, fused=fused, quant_mode=mode)
    l.weight = packed
    l.scales = scales
    l.t = mx.ones((64,), dtype=mx.bfloat16)
    return l

x = mx.random.normal((2, 5, 64)).astype(mx.bfloat16)
mx.eval(x)

y_fused = make("w4a16", "gemm")(x)
y_ref = make("w4a16", "none")(x)
mx.eval(y_fused, y_ref)
check("w4a16 fused == w4a16 non-fused",
      float(mx.abs(y_fused - y_ref).max()) < 1e-3,
      f"maxdiff={float(mx.abs(y_fused - y_ref).max()):.2e}")

# 5) w4a16 equals the explicit dequantize + matmul
Wd = mx.dequantize(packed, scales, group_size=32, bits=4, mode="mxfp4").astype(mx.bfloat16)
manual = x @ Wd.T
mx.eval(manual)
check("w4a16 == dequant(W) @ x^T",
      float(mx.abs(y_ref - manual).max()) < 1e-3,
      f"maxdiff={float(mx.abs(y_ref - manual).max()):.2e}")

# 6) w4a4 dispatch matches a direct quantized_matmul call
y4 = make("w4a4", "none")(x)
mx.eval(y4)
manual4 = mx.quantized_matmul(x, packed, scales, transpose=True,
                             group_size=32, bits=4, mode="mxfp4")
mx.eval(manual4)
check("w4a4 == direct quantized_matmul",
      float(mx.abs(y4 - manual4).max()) < 1e-3,
      f"maxdiff={float(mx.abs(y4 - manual4).max()):.2e}")
print(f"  (info) w4a4 vs w4a16 maxdiff: {float(mx.abs(y4 - y_ref).max()):.3e}")

print("\n" + "=" * 60)
print("W4A16 guard tests PASSED")
print("=" * 60)