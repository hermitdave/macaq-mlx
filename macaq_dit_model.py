"""Loader shim for MACaQ W4A4-diT checkpoints (diffusion transformers).

Shipped next to config.json. mlx-lm / oMLX load it via
  "model_file": "macaq_dit_model.py"  +  trust_remote_code=True

Weights are MXFP4 codes (E2M1 nibble pack + E8M0 block scales) of the rotated
matrix W' = ((W / t) @ B), where B is the orthonormal 32-block Walsh-Hadamard
transform and t is the per-input-channel D1 pre-scale. The layer computes
  y = dequantize(W') (with online MXFP4 activation quant) @ x^T
  then reverse the rotation by applying B online (B is orthonormal).

Checkpoint layout
  model.safetensors (or the usual mlx-lm safetensors tree):
    "<name>.W_packed"     [out, in//8]   uint32  (MXFP4 codes)
    "<name>.W_scales"     [out, in//32]  uint8   (E8M0, exponent = byte - 127)
    "<name>.pre_scale"    [in]           bf16    (D1 channel scale)
    "<name>.BH"           [in]          *(32,32) bf16 (stored for the fused
                                             kernel; online rotation uses B)
    "<name>.bias"         [out]          bf16    (optional)
  macaqr.json:
    format: "macaq-dit-w4a4"
    format_version: 1
    block: 32
    family: "flux2-klein" | "wan" | ...
    modules: {layer_path: {"in": int, "out": int, "bias": bool, "has_t": true}}
"""
import json
import hashlib
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten
from mlx_lm.utils import _get_classes

FORMAT = "macaq-dit-w4a4"
FORMAT_VERSION = 1
BLOCK = 32

# One online rotation is enough: x -> B x, then the MXFP4 GEMM dequantizes W'.
# The stored "BH" is B^T (i.e. the inverse, since B is orthogonal).
_ROTATE_SOURCE = """
    uint lane = thread_position_in_threadgroup.x;
    uint gid = threadgroup_position_in_grid.y;
    int groups = K_DIM / 32;
    uint row = gid / uint(groups);
    int g = int(gid % uint(groups));
    threadgroup float buf[32];
    {
        int idx = int(row) * K_DIM + g * 32 + int(lane);
        float a = float(x[idx]) * float(t[g * 32 + int(lane)]);
        for (int s = 1; s < 32; s *= 2) {
            buf[lane] = a;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int k = (int(lane) / s) % 2;
            int base = int(lane) - k * s;
            float a0 = buf[base];
            float a1 = buf[base + s];
            a = (k == 0) ? (a0 + a1) : (a0 - a1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        out[idx] = T(a * 0.1767766952966369f);
    }
"""

_kernel_cache = {}
_kernel_failed = False


def _rotate_kernel():
    if "kernel" not in _kernel_cache:
        try:
            _kernel_cache["kernel"] = mx.fast.metal_kernel(
                name="macaq_dit_rotate32",
                input_names=["x", "t"],
                output_names=["out"],
                source=_ROTATE_SOURCE,
            )
        except Exception as e:  # pragma: no cover - fallback path
            global _kernel_failed
            _kernel_failed = True
            _kernel_cache["kernel"] = None
    return _kernel_cache["kernel"]


def fused_rotate(x, t):
    """Fused x*t + orthonormal 32-block Hadamard, bf16 in/out."""
    shape = x.shape
    m = math_prod(shape[:-1])
    k = shape[-1]
    xf = mx.contiguous(x).reshape(m, k)
    tf = mx.contiguous(t.astype(xf.dtype))
    kernel = _rotate_kernel()
    if kernel is None:
        raise RuntimeError("rotate kernel unavailable")
    out = kernel(
        inputs=[xf, tf],
        template=[("T", xf.dtype), ("K_DIM", k)],
        grid=(32, m * (k // BLOCK), 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(m, k)],
        output_dtypes=[xf.dtype],
    )[0]
    return out.reshape(shape)


def math_prod(xs):
    p = 1
    for x in xs:
        p *= x
    return p


class MACaQLinearDit(nn.Module):
    """W4A4 linear for diffusion transformers.

    y = dequant(W_packed, W_scales) applied in the rotated basis.
    Activation path: x -> (x * pre_scale) -> online orthonormal 32-block
    Hadamard rotation -> MXFP4 quant (on-the-fly) -> mx.quantized_matmul -> bias.
    Weights are stored pre-rotated (W' = (W / t) B), so the online B cancels the
    stored B exactly and gives y = (B (x t)) @ (W' ^T) = ((x t) B) @ W^T.
    If rotate=False (no-Hadamard control build), W' = W / t and the online B
    is skipped.
    """

    def __init__(self, input_dims, output_dims, has_bias=True, rotate=True):
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.rotate = bool(rotate)
        self.weight = mx.zeros((output_dims, input_dims // BLOCK), dtype=mx.uint32)
        self.scales = mx.zeros((output_dims, input_dims // BLOCK), dtype=mx.uint8)
        self.pre_scale = mx.ones((input_dims,), dtype=mx.bfloat16)
        self.has_t = True
        if has_bias:
            self.bias = mx.zeros((output_dims,), dtype=mx.bfloat16)
        else:
            self.bias = None
        self.freeze()

    def __call__(self, x):
        xt = x * self.pre_scale.astype(x.dtype)
        if not self.rotate:
            xr = xt
        else:
            shape = x.shape
            k = shape[-1]
            # fused_rotate applies t internally, so pass the raw activation.
            # (Passing xt here would apply the D1 scale twice.)
            if not _kernel_failed:
                try:
                    xr = fused_rotate(x, self.pre_scale)
                except Exception:
                    xr = None
                if xr is None:
                    xr = mx.hadamard_transform(
                        xt.reshape(*shape[:-1], k // BLOCK, BLOCK)
                    ).reshape(shape)
            else:
                xr = mx.hadamard_transform(
                    xt.reshape(*shape[:-1], k // BLOCK, BLOCK)
                ).reshape(shape)
        return mx.quantized_matmul(
            xr,
            self.weight,
            self.scales,
            transpose=True,
            group_size=BLOCK,
            bits=4,
            mode="mxfp4",
        )


def load_transformer(config):
    """Build the base model + wrap every target linear with MACaQLinearDit."""
    from diffusers import Flux2Transformer2DModel, WanTransformer3DModel, StableAudioDiTModel
    from torch import nn

    meta = config.get("macaq", {})
    if meta.get("format") != FORMAT:
        raise ValueError(f"config mactag format is {meta.get('format')!r}, want {FORMAT}")

    family = meta.get("family", "flux2-klein")
    if family == "flux2-klein":
        cls = Flux2Transformer2DModel
    elif family == "wan":
        cls = WanTransformer3DModel
    elif family == "stable-audio":
        cls = StableAudioDiTModel
    else:
        raise ValueError(f"unknown DiT family {family!r}")

    model = cls.from_config(config)
    mods = dict(model.named_modules())
    for path, spec in meta.get("modules", {}).items():
        # Convert manifest path (double underscore) to PyTorch path (dot)
        pt_path = path.replace("__", ".")
        mod = mods.get(pt_path)
        if not isinstance(mod, nn.Linear):
            raise ValueError(f"MACaQ DiT module {pt_path} (manifest: {path}) is not a Linear")
        ml = MACaQLinearDit(spec["in"], spec["out"],
                           has_bias=bool(spec.get("bias", True)),
                           rotate=bool(spec.get("rotate", True)))
        setattr(model, pt_path, ml)
    return model
