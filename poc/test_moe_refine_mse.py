"""Batched (flattened-rows) MSE flip must agree with per-expert dense MSE flips.

Validates the expert refinement path in macaq_refine_stream_qwen4.py:
rows are independent under weight MSE, so flattening (E, out, in) to
(E*out, in) and running flip_refine_mse must reproduce looping
flip_refine_mse per expert exactly.
"""
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")
from macaq_refine import (  # noqa: E402
    flip_refine_mse, screen_exponents_mse, weight_mse)
from macaq_refine_stream_qwen4 import refine_switch_linear_mse  # noqa: E402

mx.set_default_device(mx.gpu)
E, out_d, in_d = 4, 24, 128
rng = np.random.default_rng(0)

W = mx.array(rng.standard_normal((E, out_d, in_d)).astype(np.float32) * 0.1)
sidx0 = mx.array(rng.integers(0, 15, (E, out_d, in_d)).astype(np.int32))
log2s0 = mx.array(rng.integers(-2, 3, (E, out_d, in_d // 32)).astype(np.int32))

# ---- screen: batched vs per-expert ----
s_b, l_b = screen_exponents_mse(W, sidx0, log2s0)
ok = True
for e in range(E):
    s_e, l_e = screen_exponents_mse(W[e], sidx0[e], log2s0[e])
    d = float(mx.max(mx.abs(s_b[e] - s_e))) + float(mx.max(mx.abs(l_b[e] - l_e)))
    ok &= d == 0.0
print(f"screen matches per-expert: {ok}")

# ---- flip: flattened vs per-expert ----
sidx_f, sweeps_f = flip_refine_mse(
    s_b.reshape(E * out_d, in_d), l_b.reshape(E * out_d, -1),
    W.reshape(E * out_d, in_d), 60)
s_batched = sidx_f.reshape(E, out_d, in_d)

all_ok = True
for e in range(E):
    s_e, _ = flip_refine_mse(s_b[e], l_b[e], W[e], 60)
    d = int(mx.max(mx.abs(s_batched[e] - s_e)))
    obj_b = weight_mse(W[e], s_batched[e], l_b[e])
    obj_e = weight_mse(W[e], s_e, l_b[e])
    all_ok &= d == 0
    print(f"  expert {e}: sidx diff={d}  mse batched={obj_b:.6e} loop={obj_e:.6e}")
print(f"\nflip matches per-expert: {all_ok} (sweeps {sweeps_f})")
print(f"objective: before={weight_mse(W, sidx0, log2s0):.6e} "
      f"after={weight_mse(W, s_batched, l_b):.6e}")

# ---- switch wrapper: improves and packs round-trip ----
import mlx.nn as nn


class FakeSwitch(nn.Module):
    pass


from macaq_refine import pack_mxfp4  # noqa: E402

q = FakeSwitch()
q.weight, q.scales = pack_mxfp4(sidx0, log2s0)
before, after, sweeps = refine_switch_linear_mse(q, W, 60, (-1, 0, 1), chunk=2)
print(f"\nswitch wrapper: {before:.6e} -> {after:.6e} ({100*(1-after/before):.1f}%), "
      f"sweeps<=60: {sweeps}")
assert after < before
print("OK")
