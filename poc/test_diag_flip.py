"""Diagonal-Hessian flip: reduces to MSE flip at Hd=1, optimizes the
diagonal objective otherwise."""
import sys

import mlx.core as mx
import numpy as np

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")
from macaq_refine import (  # noqa: E402
    flip_refine_diag, flip_refine_mse, weight_mse_diag)

mx.set_default_device(mx.gpu)
rng = np.random.default_rng(1)
out_d, in_d = 48, 256

W = mx.array(rng.standard_normal((out_d, in_d)).astype(np.float32) * 0.1)
# RTN codes from a real mxfp4 quantize (unlike random codes, flips have room)
packed, scales = mx.quantize(W, group_size=32, mode="mxfp4")
mx.eval(packed, scales)

import macaq_refine as mr  # noqa: E402
from macaq_refine import screen_exponents, screen_exponents_mse  # noqa: E402
sidx0, log2s0 = mr.unpack_mxfp4(packed, scales)
mx.eval(sidx0, log2s0)

# Hd = 1 must reproduce the MSE screen+flip exactly. NB: flips alone find
# nothing on RTN codes (already nearest per element); the screen stage
# (exponent re-selection) is what creates room, so test the full pipeline.
ones = mx.ones((in_d,))
s_scr_mse, l_scr_mse = screen_exponents_mse(W, sidx0, log2s0)
s_mse, sw_mse = flip_refine_mse(s_scr_mse, l_scr_mse, W, 256)
s_scr_d, l_scr_d = screen_exponents(W, sidx0, log2s0, ones)
s_diag1, sw_diag1 = flip_refine_diag(s_scr_d, l_scr_d, W, ones, 256)
d = int(mx.max(mx.abs(s_diag1 - s_mse)))
dl = int(mx.max(mx.abs(l_scr_d - l_scr_mse)))
print(f"Hd=1: screen log2s diff={dl}, sidx diff vs MSE pipeline = {d}, "
      f"sweeps mse={sw_mse} diag={sw_diag1}")
assert d == 0 and dl == 0 and sw_mse == sw_diag1

# Random lognormal diagonal: diag objective must improve over RTN, and the
# diag pipeline's endpoint must beat the MSE pipeline's on that objective.
Hd = mx.array(np.exp(rng.standard_normal(in_d) * 1.5).astype(np.float32))
Hd = Hd / mx.mean(Hd)
before = weight_mse_diag(W, sidx0, log2s0, Hd)
s_scr_d, l_scr_d = screen_exponents(W, sidx0, log2s0, Hd)
s_diag, sweeps = flip_refine_diag(s_scr_d, l_scr_d, W, Hd, 256)
after_diag = weight_mse_diag(W, s_diag, l_scr_d, Hd)
after_mse_at_diag = weight_mse_diag(W, s_mse, l_scr_mse, Hd)
print(f"diag objective: before={before:.6e} diag-pipeline={after_diag:.6e} "
      f"mse-pipeline={after_mse_at_diag:.6e} sweeps={sweeps}")
assert after_diag < before
assert after_diag <= after_mse_at_diag * 1.001 + 1e-12
print("OK")
