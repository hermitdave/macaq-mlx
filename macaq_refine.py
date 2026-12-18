"""MACaQ for MLX: refine native mxfp4 codes against a BF16 teacher.

No runtime change, no format change, no online transforms. For every quantized
linear layer we:
  1. unpack MLX's E2M1 nibbles + E8M0 block scales,
  2. re-screen the block exponents with the activation Hessian,
  3. run Flip-Refinement (greedy coordinate descent on the E2M1 codes),
  4. repack and write back.

Usage:
  python macaq_refine.py --model LFM3-1.7B-MLX-mxfp4 \
      --bf16 LFM3-1.7B-MLX-BF16 --output LFM3-1.7B-MLX-mxfp4-refined
"""
import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from datasets import load_dataset
from mlx.utils import tree_flatten
try:
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear
except ImportError:  # newer mlx-lm trees moved MoE layers
    from mlx_lm.layers.moe import QuantizedSwitchLinear
from mlx_lm.utils import load, load_config, save

BLOCK = 32
SG = mx.array([-6., -4., -3., -2., -1.5, -1., -0.5, 0.,
               0.5, 1., 1.5, 2., 3., 4., 6.], mx.float32)
SHIFTS = mx.power(mx.array(2, mx.uint32), mx.arange(0, 32, 4, dtype=mx.uint32))
INF = float("inf")


# ---------------------------------------------------------------- unpack/pack
# The packer multiplies nibbles by powers of two (1, 16, 256, ...). To unpack
# you must shift by the EXPONENTS (0, 4, 8, ...), not by those powers. Getting
# this wrong fails silently: a shift count >= 32 wraps modulo 32 on x86/ARM, so
# `x >> 256` evaluates as `x >> 0` and returns the unshifted value, not zero.
SHIFT_AMT = mx.arange(0, 32, 4, dtype=mx.uint32)


def unpack_mxfp4(packed, scales):
    """MLX packed uint32 + e8m0 scales -> (signed-grid index, per-block log2 scale).

    Accepts (out, in//8) for dense layers and (E, out, in//8) for MoE experts.
    """
    *lead, pw = packed.shape
    in_d = pw * 8
    nib = ((packed[..., None] >> SHIFT_AMT) & 0xF).reshape(*lead, in_d)
    nib = nib.astype(mx.int32)
    sidx = mx.where(nib >= 8, 15 - nib, nib + 7)
    log2s = scales.astype(mx.int32) - 127
    return sidx, log2s


def pack_mxfp4(sidx, log2s):
    """
    Pack MXFP4 codes and scales into MLX's native format.
    
    Args:
        sidx: quantized codes, shape (out_dim, in_dim) - one code per element (int32)
        log2s: log2 scales, either:
            - per-row: shape (out_dim,) or (out_dim, 1) [legacy fast_mode]
            - per-block: shape (out_dim, in_dim//32) [real mxfp4 from mx.quantize]
    
    Returns:
        packed: uint32 codes, shape (out_dim, in_dim//8) - 8 4-bit codes per uint32
        scales: uint8 E8M0 scales, shape (out_dim, in_dim//32) - one per 32 elements
    """
    # Handle scalar log2s (debug fallback)
    if not hasattr(log2s, 'ndim'):
        log2s = mx.array(log2s, dtype=mx.float32)

    # Flatten lead dims (e.g. stacked MoE experts (E, out, in)) so the 2D
    # packing below serves switch linears too; shapes are restored on return.
    _orig_shape = sidx.shape
    if len(_orig_shape) > 2:
        sidx = sidx.reshape(-1, _orig_shape[-1])
        if getattr(log2s, "ndim", 0) >= 2:
            log2s = log2s.reshape(sidx.shape[0], -1)

    def _restore(packed, scales):
        if len(_orig_shape) > 2:
            packed = packed.reshape(*_orig_shape[:-2], _orig_shape[-2], -1)
            scales = scales.reshape(*_orig_shape[:-2], _orig_shape[-2], -1)
        return packed, scales

    out_dim, in_dim = sidx.shape
    nblk = in_dim // 32
    
    # Detect if log2s is per-block (real mxfp4) or per-row (legacy)
    if log2s.ndim == 2 and log2s.shape[1] == nblk:
        # Per-block scales - already in correct format for MXFP4
        # Just need to pack the codes
        nib = mx.where(sidx >= 7, sidx - 7, 15 - sidx).astype(mx.uint32)
        packed = mx.sum(mx.unflatten(nib, -1, (-1, 8)) * SHIFTS, axis=-1)
        scales = (log2s + 127).astype(mx.uint8)
        return _restore(packed, scales)
    
    # Legacy per-row scales: broadcast to per-block
    if log2s.ndim == 0:
        log2s = mx.full((out_dim,), log2s, dtype=mx.float32)
    if log2s.ndim == 1:
        log2s = log2s[:, None]  # shape (out_dim, 1)
    # Broadcast per-row to per-block
    log2s = mx.broadcast_to(log2s, (out_dim, nblk))
    
    nib = mx.where(sidx >= 7, sidx - 7, 15 - sidx).astype(mx.uint32)
    packed = mx.sum(mx.unflatten(nib, -1, (-1, 8)) * SHIFTS, axis=-1)
    scales = (log2s + 127).astype(mx.uint8)
    return _restore(packed, scales)


def scale_elem(log2s, in_d):
    *lead, nblk = log2s.shape
    return mx.broadcast_to(mx.power(2.0, log2s)[..., None], (*lead, nblk, BLOCK)).reshape(*lead, in_d)


def dequant(sidx, log2s, in_d):
    return mx.take(SG, sidx) * scale_elem(log2s, in_d)


# ------------------------------------------------------------------ refinement
def screen_exponents(W, sidx, log2s, Hd, offsets=(-1, 0, 1)):
    """Per-(row, block) exponent re-selection under the diagonal Hessian metric.

    Accepts (out, in) or (E, out, in) weights with matching (in,) or (E, in)
    diagonal Hessians.
    """
    *lead, out_d, in_d = W.shape
    nblk = in_d // BLOCK
    Wg = W.reshape(*lead, out_d, nblk, BLOCK)
    Hdb = Hd.reshape(*lead, nblk, BLOCK)
    Hdb_b = mx.expand_dims(Hdb, axis=-3)
    best_err = None
    best_log2s = None
    best_sidx = None
    for off in offsets:
        e = log2s + off
        sc = mx.power(2.0, e)
        abs_s = mx.abs(Wg) / sc[..., None]
        code = mx.where(abs_s > 5.0, 7,
               mx.where(abs_s > 3.5, 6,
               mx.where(abs_s > 2.5, 5,
               mx.where(abs_s > 1.75, 4,
               mx.where(abs_s > 1.25, 3,
               mx.where(abs_s > 0.75, 2,
               mx.where(abs_s > 0.25, 1, 0.0))))))).astype(mx.int32)
        neg = Wg < 0
        s = mx.where(code == 0, 7, mx.where(neg, 7 - code, 7 + code))
        deq = mx.take(SG, s) * sc[..., None]
        err = mx.sum(Hdb_b * (Wg - deq) ** 2, axis=-1)
        if best_err is None:
            best_err, best_log2s, best_sidx = err, e, s
        else:
            better = err < best_err
            best_err = mx.where(better, err, best_err)
            best_log2s = mx.where(better, e, best_log2s)
            best_sidx = mx.where(better[..., None], s, best_sidx)
    return best_sidx.reshape(*lead, out_d, in_d), best_log2s


def flip_refine(sidx, log2s, W, Hf, n_iters):
    """Greedy coordinate descent on E2M1 codes; block exponents held fixed.

    Stops early once no row has an improving move. Returns (sidx, sweeps_used).
    """
    out_d, in_d = sidx.shape
    lead = ()  # no leading dims for dense layers
    print(f"  DEBUG: flip_refine: sidx.shape={sidx.shape}, W.shape={W.shape}, Hf.shape={Hf.shape}", flush=True)
    # Hf may be 1D (diagonal) or 2D (full matrix) - use the diagonal either way
    Hdiag = Hf if Hf.ndim == 1 else mx.diagonal(Hf)
    Hd_b = Hdiag.reshape(1, -1)  # (1, in_d) broadcasts with (out_d, in_d)
    print(f"  DEBUG: flip_refine: Hdiag.shape={Hdiag.shape}, Hd_b.shape={Hd_b.shape}", flush=True)
    # Broadcast Hd to match any batch dims of W (currently only dense layers, out_d only)
    # Hd_b is (1, in_d) and multiplies c_up/c_dn of shape (out_d, in_d).
    se = scale_elem(log2s, in_d)
    What = mx.take(SG, sidx) * se
    # XTyq = W * diag(H) elementwise per input feature; using the full
    # Hf[:, None] would broadcast to 3D when Hf is (in_d, in_d).
    XTyfp = W * Hdiag[None, :]
    XTyq = What * Hdiag[None, :]
    rows = mx.arange(out_d)

    @mx.compile
    def sweep(sidx, XTyq):
        g = (XTyfp - XTyq)  # shape (out_d, in_d)
        up_ok = sidx < 14
        c_up = (mx.take(SG, mx.where(up_ok, sidx + 1, sidx)) - mx.take(SG, sidx)) * se
        dl_up = mx.where(up_ok, c_up * c_up * Hd_b - 2 * c_up * g, INF)
        dn_ok = sidx > 0
        c_dn = (mx.take(SG, mx.where(dn_ok, sidx - 1, sidx)) - mx.take(SG, sidx)) * se
        dl_dn = mx.where(dn_ok, c_dn * c_dn * Hd_b - 2 * c_dn * g, INF)
        up_better = dl_up <= dl_dn
        dl = mx.where(up_better, dl_up, dl_dn)
        best_dL = mx.min(dl, axis=1)
        best_j = mx.argmin(dl, axis=1).astype(mx.int32)
        best_j_col = best_j[:, None] if best_j.ndim == 1 else best_j
        best_j_1d = best_j.reshape(-1)
        improving = best_dL < -1e-12
        ub = mx.take_along_axis(up_better, best_j_col, axis=1)[:, 0]
        c_sel = mx.where(ub,
                         mx.take_along_axis(c_up, best_j_col, axis=1)[:, 0],
                         mx.take_along_axis(c_dn, best_j_col, axis=1)[:, 0])
        c_sel = mx.where(improving, c_sel, 0.0)
        c_sel = mx.reshape(c_sel, (-1,))
        delta = mx.where(ub, 1, -1).astype(mx.int32) * improving.astype(mx.int32)
        sidx = sidx.at[rows, best_j_1d].add(delta)
        # Hf is 1D (diagonal) - use mx.take without axis, then reshape to (out_d, 1)
        Hf_1d = Hdiag
        # Changing column j by c adds Hf[row] * c to XTyq[row, j] only.
        vals = mx.take(Hf_1d, best_j_1d) * c_sel
        XTyq = XTyq.at[rows, best_j_1d].add(vals)
        return sidx, XTyq, mx.sum(improving.astype(mx.int32))

    sweeps = 0
    for _ in range(n_iters):
        sidx, XTyq, n_imp = sweep(sidx, XTyq)
        sweeps += 1
        if int(n_imp) == 0:
            break
    return sidx, sweeps


def screen_exponents_mse(W, sidx, log2s, offsets=(-1, 0, 1)):
    """Per-(row, block) exponent re-selection under plain weight MSE.

    Same structure as ``screen_exponents`` but with the diagonal Hessian
    replaced by ones -- i.e. minimises ||W - dequant||^2 rather than the
    activation-weighted output error.
    """
    *lead, out_d, in_d = W.shape
    nblk = in_d // BLOCK
    Wg = W.reshape(*lead, out_d, nblk, BLOCK)
    best_err = None
    best_log2s = None
    best_sidx = None
    for off in offsets:
        e = log2s + off
        sc = mx.power(2.0, e)
        abs_s = mx.abs(Wg) / sc[..., None]
        code = mx.where(abs_s > 5.0, 7,
               mx.where(abs_s > 3.5, 6,
               mx.where(abs_s > 2.5, 5,
               mx.where(abs_s > 1.75, 4,
               mx.where(abs_s > 1.25, 3,
               mx.where(abs_s > 0.75, 2,
               mx.where(abs_s > 0.25, 1, 0.0))))))).astype(mx.int32)
        neg = Wg < 0
        s = mx.where(code == 0, 7, mx.where(neg, 7 - code, 7 + code))
        deq = mx.take(SG, s) * sc[..., None]
        err = mx.sum((Wg - deq) ** 2, axis=-1)
        if best_err is None:
            best_err, best_log2s, best_sidx = err, e, s
        else:
            better = err < best_err
            best_err = mx.where(better, err, best_err)
            best_log2s = mx.where(better, e, best_log2s)
            best_sidx = mx.where(better[..., None], s, best_sidx)
    return best_sidx.reshape(*lead, out_d, in_d), best_log2s


def flip_refine_mse(sidx, log2s, W, n_iters):
    """Greedy coordinate descent on E2M1 codes minimising plain weight MSE.

    Equivalent to ``flip_refine`` with H = I, but without materialising the
    identity: the gradient is simply ``W - What`` and the rank-1 update
    touches only the chosen column.
    """
    out_d, in_d = sidx.shape
    se = scale_elem(log2s, in_d)
    What = mx.take(SG, sidx) * se
    rows = mx.arange(out_d)

    @mx.compile
    def sweep(sidx, What):
        g = W - What
        up_ok = sidx < 14
        c_up = (mx.take(SG, mx.where(up_ok, sidx + 1, sidx)) - mx.take(SG, sidx)) * se
        dl_up = mx.where(up_ok, c_up * c_up - 2 * c_up * g, INF)
        dn_ok = sidx > 0
        c_dn = (mx.take(SG, mx.where(dn_ok, sidx - 1, sidx)) - mx.take(SG, sidx)) * se
        dl_dn = mx.where(dn_ok, c_dn * c_dn - 2 * c_dn * g, INF)
        up_better = dl_up <= dl_dn
        dl = mx.where(up_better, dl_up, dl_dn)
        best_dL = mx.min(dl, axis=1)
        best_j = mx.argmin(dl, axis=1).astype(mx.int32)
        improving = best_dL < -1e-12
        ub = mx.take_along_axis(up_better, best_j[:, None], axis=1)[:, 0]
        c_sel = mx.where(ub,
                         mx.take_along_axis(c_up, best_j[:, None], axis=1)[:, 0],
                         mx.take_along_axis(c_dn, best_j[:, None], axis=1)[:, 0])
        c_sel = mx.where(improving, c_sel, 0.0)
        delta = mx.where(ub, 1, -1).astype(mx.int32) * improving.astype(mx.int32)
        sidx = sidx.at[rows, best_j].add(delta)
        What = What.at[rows, best_j].add(c_sel)
        return sidx, What, mx.sum(improving.astype(mx.int32))

    sweeps = 0
    for _ in range(n_iters):
        sidx, What, n_imp = sweep(sidx, What)
        sweeps += 1
        if int(n_imp) == 0:
            break
    return sidx, sweeps


def flip_refine_diag(sidx, log2s, W, Hd, n_iters):
    """Greedy coordinate descent on E2M1 codes under a diagonal Hessian.

    Objective per row: sum_j Hd[j] * (W - What)^2_j. Hd is the activation
    diagonal (imatrix / captured Hdiag), normalized by the caller. With
    Hd == 1 this is identical to flip_refine_mse. Rows are independent, so
    callers may flatten leading dims (e.g. experts) into the row axis.
    """
    out_d, in_d = sidx.shape
    se = scale_elem(log2s, in_d)
    What = mx.take(SG, sidx) * se
    Hd_b = Hd.reshape(1, in_d)
    rows = mx.arange(out_d)

    @mx.compile
    def sweep(sidx, What):
        g = (W - What) * Hd_b
        up_ok = sidx < 14
        c_up = (mx.take(SG, mx.where(up_ok, sidx + 1, sidx)) - mx.take(SG, sidx)) * se
        dl_up = mx.where(up_ok, Hd_b * c_up * c_up - 2 * c_up * g, INF)
        dn_ok = sidx > 0
        c_dn = (mx.take(SG, mx.where(dn_ok, sidx - 1, sidx)) - mx.take(SG, sidx)) * se
        dl_dn = mx.where(dn_ok, Hd_b * c_dn * c_dn - 2 * c_dn * g, INF)
        up_better = dl_up <= dl_dn
        dl = mx.where(up_better, dl_up, dl_dn)
        best_dL = mx.min(dl, axis=1)
        best_j = mx.argmin(dl, axis=1).astype(mx.int32)
        improving = best_dL < -1e-12
        ub = mx.take_along_axis(up_better, best_j[:, None], axis=1)[:, 0]
        c_sel = mx.where(ub,
                         mx.take_along_axis(c_up, best_j[:, None], axis=1)[:, 0],
                         mx.take_along_axis(c_dn, best_j[:, None], axis=1)[:, 0])
        c_sel = mx.where(improving, c_sel, 0.0)
        delta = mx.where(ub, 1, -1).astype(mx.int32) * improving.astype(mx.int32)
        sidx = sidx.at[rows, best_j].add(delta)
        What = What.at[rows, best_j].add(c_sel)
        return sidx, What, mx.sum(improving.astype(mx.int32))

    sweeps = 0
    for _ in range(n_iters):
        sidx, What, n_imp = sweep(sidx, What)
        sweeps += 1
        if int(n_imp) == 0:
            break
    return sidx, sweeps


def weight_mse_diag(W, sidx, log2s, Hd):
    """Diagonal-Hessian objective: sum_j Hd[j] * (W - dequant)^2 summed."""
    R = W - dequant(sidx, log2s, W.shape[-1])
    return float(mx.sum(R * R * Hd.reshape(1, -1)))


def weight_mse(W, sidx, log2s):
    """Plain per-element weight MSE (the quantity the MSE objective targets)."""
    R = W - dequant(sidx, log2s, W.shape[-1])
    return float(mx.mean(R * R))


def hessian_objective(W, sidx, log2s, H):
    R = W - dequant(sidx, log2s, W.shape[-1])
    return float(mx.sum(R * (R @ H)))


# ------------------------------------------------------------------ hessians
class Catcher(nn.Module):
    """Wraps a linear layer and accumulates H = sum x^T x in float32."""

    def __init__(self, module):
        super().__init__()
        self.module = module
        self.H = None

    def __call__(self, x, *args, **kwargs):
        xf = x.flatten(0, -2).astype(mx.float32)
        h = xf.T @ xf
        self.H = h if self.H is None else self.H + h
        return self.module(x, *args, **kwargs)


# ------------------------------------------------------------------ MoE
class SwitchCatcher(nn.Module):
    """Per-expert Hessian catcher for SwitchLinear / QuantizedSwitchLinear.

    MLX-LM collapses an MoE layer's experts into one stacked
    (E, out, in) tensor, so a dense-style hook would mix tokens that never
    visited the same expert. This wrapper instead scatters each token into a
    per-expert slot and forms H[e] = sum_{tokens routed to e} x x^T.

    Tokens are sorted by expert, so each expert's rows are contiguous; the
    scatter uses a lazily-sized padding buffer, so no host sync is needed.
    """

    def __init__(self, module):
        super().__init__()
        self.module = module
        self.H = None

    def __call__(self, x, indices, sorted_indices=False):
        in_d = x.shape[-1]
        E = self.module.num_experts
        xf = x.reshape(-1, in_d)
        idx = indices.reshape(-1)
        if xf.shape[0] != idx.shape[0]:
            # x carries one row per token while indices carry k per token
            k = idx.shape[0] // xf.shape[0]
            xf = mx.take(xf, mx.arange(idx.shape[0]) // k, axis=0)
        order = mx.argsort(idx)
        idx_s = idx[order]
        xf_s = xf[order]
        counts = mx.sum((idx_s[None, :] == mx.arange(E)[:, None]).astype(mx.int32), axis=1)
        offsets = mx.cumsum(counts) - counts
        rank = mx.arange(xf_s.shape[0]) - mx.take(offsets, idx_s)
        n_max = mx.max(counts)
        Xp = mx.zeros((E, n_max, in_d))
        Xp = Xp.at[idx_s, rank].add(xf_s)
        h = Xp.transpose(0, 2, 1) @ Xp
        self.H = h if self.H is None else self.H + h
        return self.module(x, indices, sorted_indices=sorted_indices)


def bf16_switch_weight(mod, E, out_d, in_d):
    """Pull the (E, out, in) BF16 weight out of a SwitchLinear.

    MLX-LM's SwitchLinear stores the stacked expert weight directly; older
    builds exposed per-projection nn.Linear children instead, so accept both.
    """
    w = getattr(mod, "weight", None)
    if w is not None and tuple(w.shape) == (E, out_d, in_d):
        return w
    for attr in ("gate_proj", "up_proj", "down_proj"):
        sub = getattr(mod, attr, None)
        cw = getattr(sub, "weight", None)
        if cw is not None and cw.ndim == 2 and cw.shape[0] == E * out_d and cw.shape[1] == in_d:
            return cw.reshape(E, out_d, in_d)
    raise RuntimeError(
        f"could not locate a ({E}, {out_d}, {in_d}) weight inside {type(mod).__name__}"
    )


def flip_refine_b(sidx, log2s, W, Hf, n_iters):
    """Batched Flip-Refinement over experts.

    sidx/log2s/W are (E, out, in) and Hf is (E, in, in); each expert is
    refined independently but the sweeps run as one batched graph.
    """
    E, out_d, in_d = sidx.shape
    Hd = mx.diagonal(Hf, axis1=1, axis2=2)          # (E, in)
    Hd_b = Hd[:, None, :]                            # (E, 1, in)
    se = scale_elem(log2s, in_d)                      # (E, out, in)
    What = mx.take(SG, sidx) * se
    XTyfp = Hf @ W.transpose(0, 2, 1)                 # (E, in, out)
    XTyq = Hf @ What.transpose(0, 2, 1)               # (E, in, out)
    sidx2d = sidx.reshape(E * out_d, in_d)
    rows = mx.arange(E * out_d)

    @mx.compile
    def sweep(sidx2d, XTyq, se, Hd_b, Hf, XTyfp):
        sidx_b = sidx2d.reshape(E, out_d, in_d)
        g = (XTyfp - XTyq).transpose(0, 2, 1)         # (E, out, in)
        up_ok = sidx_b < 14
        c_up = (mx.take(SG, mx.where(up_ok, sidx_b + 1, sidx_b)) - mx.take(SG, sidx_b)) * se
        dl_up = mx.where(up_ok, c_up * c_up * Hd_b - 2 * c_up * g, INF)
        dn_ok = sidx_b > 0
        c_dn = (mx.take(SG, mx.where(dn_ok, sidx_b - 1, sidx_b)) - mx.take(SG, sidx_b)) * se
        dl_dn = mx.where(dn_ok, c_dn * c_dn * Hd_b - 2 * c_dn * g, INF)
        up_better = dl_up <= dl_dn
        dl = mx.where(up_better, dl_up, dl_dn)
        best_dL = mx.min(dl, axis=-1)
        best_j = mx.argmin(dl, axis=-1).astype(mx.int32)
        improving = best_dL < -1e-12
        ub = mx.take_along_axis(up_better, best_j[:, :, None], axis=-1)[:, :, 0]
        c_sel = mx.where(ub,
                         mx.take_along_axis(c_up, best_j[:, :, None], axis=-1)[:, :, 0],
                         mx.take_along_axis(c_dn, best_j[:, :, None], axis=-1)[:, :, 0])
        c_sel = mx.where(improving, c_sel, 0.0)
        delta = mx.where(ub, 1, -1).astype(mx.int32) * improving.astype(mx.int32)
        sidx2d = sidx2d.at[rows, best_j.reshape(-1)].add(delta.reshape(-1))
        Hf_cols = mx.take_along_axis(
            Hf, mx.broadcast_to(best_j[:, None, :], (E, in_d, out_d)), axis=2)
        XTyq = XTyq + Hf_cols * c_sel[:, None, :]
        return sidx2d, XTyq, mx.sum(improving.astype(mx.int32))

    sweeps = 0
    for _ in range(n_iters):
        sidx2d, XTyq, n_imp = sweep(sidx2d, XTyq, se, Hd_b, Hf, XTyfp)
        sweeps += 1
        if int(n_imp) == 0:
            break
    return sidx2d.reshape(E, out_d, in_d), sweeps


def refine_switch_linear(q_mod, w_bf, H, ridge, n_flips, screen_offsets, chunk):
    """Screen + Flip-Refine every expert of one QuantizedSwitchLinear."""
    E, out_d, pw = q_mod.weight.shape
    in_d = pw * 8
    sidx, log2s = unpack_mxfp4(q_mod.weight, q_mod.scales)
    mx.eval(sidx, log2s)
    if H is None:
        # Plain weight-MSE objective: identity Hessian per expert.
        before = weight_mse(w_bf, sidx, log2s)
        sidx_parts, log2s_parts, sweeps_max = [], [], 0
        for e0 in range(0, E, chunk):
            e1 = min(e0 + chunk, E)
            C = e1 - e0
            Wc = w_bf[e0:e1]
            Hf = mx.broadcast_to(mx.eye(in_d), (C, in_d, in_d))
            Hd = mx.ones((C, in_d))
            sidx_c, log2s_c = screen_exponents(
                Wc, sidx[e0:e1], log2s[e0:e1], Hd, offsets=screen_offsets)
            sidx_c, sweeps = flip_refine_b(sidx_c, log2s_c, Wc, Hf, n_flips)
            sweeps_max = max(sweeps_max, sweeps)
            sidx_parts.append(sidx_c)
            log2s_parts.append(log2s_c)
        sidx = mx.concatenate(sidx_parts, axis=0)
        log2s = mx.concatenate(log2s_parts, axis=0)
        after = weight_mse(w_bf, sidx, log2s)
        packed, scales = pack_mxfp4(sidx, log2s)
        q_mod.weight = packed
        q_mod.scales = scales
        mx.eval(q_mod.weight, q_mod.scales)
        return before, after, sweeps_max
    before = hessian_objective(w_bf, sidx, log2s, H)

    sidx_parts, log2s_parts, sweeps_max = [], [], 0
    for e0 in range(0, E, chunk):
        e1 = min(e0 + chunk, E)
        Hc = H[e0:e1]
        Hd = mx.diagonal(Hc, axis1=1, axis2=2)                     # (C, in)
        ridge_c = ridge * mx.mean(Hd, axis=1)[:, None, None]
        Hf = Hc + ridge_c * mx.eye(in_d)
        sidx_c, log2s_c = screen_exponents(
            w_bf[e0:e1], sidx[e0:e1], log2s[e0:e1], Hd, offsets=screen_offsets)
        sidx_c, sweeps = flip_refine_b(sidx_c, log2s_c, w_bf[e0:e1], Hf, n_flips)
        sweeps_max = max(sweeps_max, sweeps)
        sidx_parts.append(sidx_c)
        log2s_parts.append(log2s_c)

    sidx = mx.concatenate(sidx_parts, axis=0)
    log2s = mx.concatenate(log2s_parts, axis=0)
    after = hessian_objective(w_bf, sidx, log2s, H)
    packed, scales = pack_mxfp4(sidx, log2s)
    q_mod.weight = packed
    q_mod.scales = scales
    mx.eval(q_mod.weight, q_mod.scales)
    return before, after, sweeps_max


def _step(cur, p):
    if isinstance(cur, (list, tuple)):
        return cur[int(p)]
    return getattr(cur, p)


def get_module(root, path):
    cur = root
    for p in path.split("."):
        cur = _step(cur, p)
    return cur


def set_module(root, path, new):
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = _step(parent, p)
    last = parts[-1]
    if isinstance(parent, (list, tuple)):
        parent[int(last)] = new
    else:
        setattr(parent, last, new)


def layer_index(path):
    m = re.search(r"layers\.(\d+)\.", path)
    return int(m.group(1)) if m else -1


def calibration_batches(tokenizer, seq_len, batch_size, max_tokens):
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ids = []
    for t in ds["text"]:
        if t and t.strip():
            ids.extend(tokenizer.encode(t))
        if len(ids) >= max_tokens:
            break
    ids = ids[: (len(ids) // seq_len) * seq_len]
    data = mx.array(ids, mx.uint32).reshape(-1, seq_len)
    print(f"  calibration: {data.shape[0]} sequences x {seq_len} tokens")
    return [data[i : i + batch_size] for i in range(0, len(data), batch_size)]


class ShardTeacher:
    """Lazy per-shard BF16 weight loader.

    The full BF16 MLX model is ~106 GB; loading it (even lazily) puts the
    machine under memory pressure during refinement.  The BF16 repo is a
    normal sharded safetensors file, so for weight-MSE refinement we only
    need each path's logical weight.  This keeps one ~3 GB shard resident
    at a time instead of the whole 106 GB model.
    """

    def __init__(self, path):
        self.path = path
        self.index = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self.cache = None
        self.shard = None

    def key_for(self, p):
        base = p[:-7] if p.endswith(".weight") else p
        if base == "lm_head":
            return "lm_head.weight"
        if base.startswith("model.layers."):
            return "model.language_model." + base[len("model."):] + ".weight"
        if base.startswith("model."):
            return "model.language_model." + base[len("model."):] + ".weight"
        return base + ".weight"

    def _load_shard(self, shard):
        if self.cache is None or self.shard != shard:
            if self.cache is not None:
                del self.cache
                mx.clear_cache()
            self.cache = mx.load(os.path.join(self.path, shard))
            self.shard = shard
        return self.cache

    def get(self, p):
        if "switch_mlp." in p:
            # HF stores the fused gate/up expert weights as one (E, 2I, H)
            # tensor; the MLX switch has separate gate/up projections.
            layer = re.search(r"layers\.(\d+)\.", p).group(1)
            if p.endswith("switch_mlp.down_proj"):
                key = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
                return self._load_shard(self.index[key])[key].astype(mx.float32)
            fused_key = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
            w = self._load_shard(self.index[fused_key])[fused_key]
            mid = w.shape[1] // 2
            if p.endswith("switch_mlp.gate_proj"):
                return w[:, :mid, :].astype(mx.float32)
            return w[:, mid:, :].astype(mx.float32)
        key = self.key_for(p)
        return self._load_shard(self.index[key])[key].astype(mx.float32)


# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="MLX mxfp4 model to refine")
    ap.add_argument("--bf16", required=True, help="matching BF16 MLX model")
    ap.add_argument("--output", required=True)
    ap.add_argument("--calib-tokens", type=int, default=200_000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--flips", type=int, default=256)
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--group-size", type=int, default=24)
    ap.add_argument("--hessian-cache", default="", help="dir to cache per-layer Hessians")
    ap.add_argument("--screen-offsets", default="-1,0,1",
                    help="comma-separated exponent offsets for the screen")
    ap.add_argument("--expert-chunk", type=int, default=8,
                    help="experts refined per graph batch (MoE memory knob)")
    ap.add_argument("--limit-layers", type=int, default=0)
    ap.add_argument("--objective", choices=["hessian", "mse"], default="hessian",
                    help="refinement metric: Hessian output error (default) or plain weight MSE")
    ap.add_argument("--flip-impl", choices=["mlx", "metal"], default="mlx",
                    help="fused Metal flip kernel for 2-D dense layers only")
    args = ap.parse_args()
    screen_offsets = tuple(int(x) for x in args.screen_offsets.split(","))
    if args.flip_impl == "metal":
        from macaq_flip_kernel import flip_refine_metal
        dense_flip_refine = flip_refine_metal
    else:
        dense_flip_refine = flip_refine

    mx.set_default_device(mx.gpu)
    t0 = time.time()
    model_q, tokenizer = load(args.model, trust_remote_code=True)
    if args.objective == "mse":
        teacher = ShardTeacher(args.bf16)
        model_bf = None
        print(f"loaded student in {time.time()-t0:.1f}s; "
              f"BF16 teacher via per-shard loader", flush=True)
    else:
        model_bf, _ = load(args.bf16, trust_remote_code=True, lazy=True)
        print(f"loaded models in {time.time()-t0:.1f}s", flush=True)

    dense_targets = [
        (k, m) for k, m in tree_flatten(model_q.leaf_modules(), is_leaf=nn.Module.is_module)
        if isinstance(m, nn.QuantizedLinear)
        and getattr(m, "mode", "mxfp4") == "mxfp4"
        and getattr(m, "group_size", 32) == 32
    ]
    skipped = [
        k for k, m in tree_flatten(model_q.leaf_modules(), is_leaf=nn.Module.is_module)
        if isinstance(m, nn.QuantizedLinear)
        and not (getattr(m, "mode", "mxfp4") == "mxfp4"
                 and getattr(m, "group_size", 32) == 32)
    ]
    if skipped:
        print(f"skipping {len(skipped)} non-mxfp4 modules "
              f"(e.g. {skipped[0]}): mixed-precision base has per-tensor overrides "
              f"the refiner cannot touch")
    moe_targets = [
        (k, m) for k, m in tree_flatten(model_q.leaf_modules(), is_leaf=nn.Module.is_module)
        if isinstance(m, QuantizedSwitchLinear)
    ]
    print(f"{len(dense_targets)} quantized linear layers, "
          f"{len(moe_targets)} MoE switch layers")
    if not dense_targets and not moe_targets:
        raise RuntimeError("no quantized layers found in --model")
    if args.limit_layers:
        dense_targets = dense_targets[: args.limit_layers]
        moe_targets = moe_targets[: args.limit_layers]

    # group by transformer layer; each entry is (path, kind)
    groups = {}
    for k, _ in dense_targets:
        groups.setdefault(layer_index(k), []).append((k, "dense"))
    for k, _ in moe_targets:
        groups.setdefault(layer_index(k), []).append((k, "moe"))
    order = sorted(groups)
    print(f"{len(order)} transformer layers, group size {args.group_size}")

    batches = (calibration_batches(tokenizer, args.seq_len, args.batch_size, args.calib_tokens)
               if args.objective != "mse" else [])

    # ---- Hessian cache ----
    cache_root = None
    if args.hessian_cache:
        cache_root = Path(args.hessian_cache) / f"tok{args.calib_tokens}_seq{args.seq_len}"
        meta = {"bf16": str(Path(args.bf16).resolve()),
                "calib_tokens": args.calib_tokens, "seq_len": args.seq_len}
        meta_path = cache_root / "meta.json"
        use_cache = meta_path.exists() and json.loads(meta_path.read_text()) == meta
        cache_root.mkdir(parents=True, exist_ok=True)
        if not use_cache:
            meta_path.write_text(json.dumps(meta, indent=2))
        print(f"hessian cache: {cache_root} ({'reuse' if use_cache else 'capture'})")

    def cpath(p):
        return cache_root / (p.replace(".", "__") + ".npy")

    total_before = total_after = 0.0
    n_done = 0
    sweep_stats = []
    t_run = time.time()
    for gi in range(0, len(order), args.group_size):
        idxs = order[gi : gi + args.group_size]
        paths = [p for i in idxs for p in groups[i]]
        n_moe = sum(1 for _, k in paths if k == "moe")
        print(f"\n[groups {idxs}] {len(paths)} layers ({n_moe} MoE)")

        if args.objective == "mse":
            Hs = {}          # plain-MSE refinement needs no Hessian capture
        elif cache_root is not None and all(cpath(p).exists() for p, _ in paths):
            t1 = time.time()
            Hs = {p: mx.array(np.load(cpath(p))) for p, _ in paths}
            print(f"  hessian load: {time.time()-t1:.1f}s")
        else:
            catchers = []
            for p, kind in paths:
                print(f"capture {p} kind={kind}", flush=True)
                mod = get_module(model_bf, p)
                c = Catcher(mod) if kind == "dense" else SwitchCatcher(mod)
                set_module(model_bf, p, c)
                catchers.append((p, c, mod))
            t1 = time.time()
            for b in batches:
                model_bf(b)
                mx.eval([c.H for _, c, _ in catchers])
            print(f"  hessian capture: {time.time()-t1:.1f}s")
            Hs = {}
            for p, c, orig in catchers:
                Hs[p] = c.H
                if cache_root is not None:
                    np.save(cpath(p), np.array(c.H))
                set_module(model_bf, p, orig)

        for p, kind in paths:
            H = Hs.pop(p) if Hs else None
            if H is not None:
                mx.eval(H)
            q = get_module(model_q, p)
            if args.objective == "mse":
                W = teacher.get(p)
                in_d = q.weight.shape[1] * 8 if kind == "dense" else q.weight.shape[2] * 8
            elif kind == "moe":
                E, out_d, pw = q.weight.shape
                in_d = pw * 8
                W = bf16_switch_weight(get_module(model_bf, p), E, out_d, in_d).astype(mx.float32)
            else:
                in_d = q.weight.shape[1] * 8
                W = get_module(model_bf, p).weight.astype(mx.float32)
            sidx, log2s = unpack_mxfp4(q.weight, q.scales)
            mx.eval(W, sidx, log2s)
            print(f"PATH {p} kind={kind} q={q.weight.shape} W={W.shape} "
                  f"sidx={sidx.shape} log2s={log2s.shape}", flush=True)

            # one-time self-check: our unpack must reproduce mx.dequantize
            if n_done == 0:
                chk = float(mx.max(mx.abs(
                    dequant(sidx, log2s, in_d)
                    - mx.dequantize(q.weight, q.scales, group_size=32, mode="mxfp4").astype(mx.float32))))
                print(f"  [self-check] unpack vs mx.dequantize max diff = {chk:.3e}")
                if chk > 1e-6:
                    raise RuntimeError(f"unpack self-check failed for {p}: {chk}")

            if kind == "dense":
                if args.objective == "mse":
                    before = weight_mse(W, sidx, log2s)
                    sidx, log2s = screen_exponents_mse(W, sidx, log2s, offsets=screen_offsets)
                    sidx, sweeps = flip_refine_mse(sidx, log2s, W, args.flips)
                    after_flip = weight_mse(W, sidx, log2s)
                else:
                    H = H + args.ridge * mx.mean(mx.diagonal(H)) * mx.eye(H.shape[0])
                    before = hessian_objective(W, sidx, log2s, H)
                    sidx, log2s = screen_exponents(W, sidx, log2s, mx.diagonal(H), offsets=screen_offsets)
                    after_screen = hessian_objective(W, sidx, log2s, H)
                    sidx, sweeps = dense_flip_refine(sidx, log2s, W, H, args.flips)
                    after_flip = hessian_objective(W, sidx, log2s, H)
                packed, scales = pack_mxfp4(sidx, log2s)
                q.weight = packed
                q.scales = scales
                mx.eval(q.weight, q.scales)
            else:
                before, after_flip, sweeps = refine_switch_linear(
                    q, W, H, args.ridge, args.flips, screen_offsets, args.expert_chunk)
            sweep_stats.append(sweeps)

            total_before += before
            total_after += after_flip
            n_done += 1
            print(f"  {p:52s} {before:.4e} -> {after_flip:.4e} "
                  f"({100*(1-after_flip/before):5.1f}%)  sweeps {sweeps}")
            del H

    obj_label = "weight MSE" if args.objective == "mse" else "Hessian objective"
    print(f"\ntotal {obj_label}: {total_before:.6e} -> {total_after:.6e} "
          f"({100*(1-total_after/total_before):.1f}% reduction) over {n_done} layers")
    print(f"flip sweeps: mean {np.mean(sweep_stats):.1f}  max {max(sweep_stats)}  "
          f"(budget {args.flips})")
    print(f"refine wall time: {time.time()-t_run:.1f}s")

    print(f"\nsaving to {args.output}")
    save(args.output, args.model, model_q, tokenizer, load_config(Path(args.model)))
    print("done")


if __name__ == "__main__":
    main()
