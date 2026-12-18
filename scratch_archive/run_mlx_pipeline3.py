#!/usr/bin/env python3
"""Run the model-side pipeline with the config file directly.

This is a workaround for the load_config() function which expects a local path,
not an HF model ID.
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

# Load config from the config file
cfg_path = Path("/Users/hermit.dave/Projects/ml/macaq-mlx/flux2-klein-w4a4-config.json")
cfg = json.load(open(cfg_path))

print("Config loaded: head_dim={}, num_layers={}".format(
    cfg.get("attention_head_dim"), cfg.get("num_layers")))

# Import MLX and MLX-LM
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.utils import load, save

# Import macaq modules
from macaq_hadamard import rotate_block
from macaq_refine import (
    Catcher,
    calibration_batches,
    flip_refine,
    screen_exponents,
    set_module,
    unpack_mxfp4,
    pack_mxfp4,
)

BLOCK = 32
INF = float("inf")
NOISE = 1e-8


def targets_dit(model):
    """Return [(name, module)] for every Linear layer in the DiT transformer."""
    result = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if "transformer_blocks" not in name and "single_transformer_blocks" not in name:
            continue
        low = name.lower()
        if any(low.startswith(s) for s in ("norm", "modulation", "embed", "time_")):
            continue
        if low.endswith("proj_out"):
            continue
        result.append((name, module))
    return result


def compute_d1_scale(W, Hdiag, n_tokens, alpha=0.75):
    """Activation-aware D1 channel scale."""
    w_col_mean = W.mean(axis=0)
    w_std = mx.sqrt(((W - w_col_mean) ** 2).mean(axis=0) + NOISE)
    act_rms = mx.sqrt(Hdiag.astype(mx.float32) / n_tokens)
    return (w_std ** alpha / act_rms ** (1 - alpha)).astype(mx.bfloat16)


def quantize_layer(W, Hdiag, n_tokens, t=None, flips=256, offsets=(-1, 0, 1),
                   do_flip=True, group_size=32):
    """Rotate, pre-scale, quantize, optionally refine one linear layer."""
    W = W.astype(mx.float32)
    out_dim, in_dim = W.shape
    if t is not None:
        t = t.astype(mx.float32)
        Wp = rotate_block((W / t)[None, :]) if t is not None else rotate_block(W)
    else:
        Wp = rotate_block(W)

    if Hdiag.ndim == 2:
        Hdiag = Hdiag.diagonal(axis1=0, axis2=1)
    Hdiag = Hdiag.astype(mx.float32).reshape(-1)
    assert Hdiag.shape[0] == in_dim, (Hdiag.shape, in_dim)

    q, sc = mx.quantize(Wp, bits=4, group_size=group_size, mode="mxfp4")
    sidx, log2s = unpack_mxfp4(q, sc)
    if do_flip:
        sidx, log2s = screen_exponents(Wp, sidx, log2s, Hdiag, offsets=offsets)
        sidx, log2s = flip_refine(sidx, log2s, Wp, Hdiag, flips)
    packed, scales = pack_mxfp4(sidx, log2s)
    return packed, scales, None, None, out_dim, in_dim


# Load model from HuggingFace
print("Loading model from HuggingFace...")
import mlx.utils
from mlx_lm.utils import load

# Use the config dict directly (bypass load_config which expects a local path)
model = load("black-forest-labs/FLUX.2-klein-4B", model_config=cfg)
model.eval()
print(f"Model loaded: {type(model)}")
print(f"transformer_blocks: {len(model.transformer_blocks)}")
print(f"single_transformer_blocks: {len(model.single_transformer_blocks)}")

# Select DiT layers
layers = targets_dit(model)
print(f"selected {len(layers)} DiT linear layers", flush=True)

# Use placeholder diagonals (as documented in the code)
placeholders = {}
for name, mod in layers:
    key = name.replace(".", "__")
    W = mod.weight.data.astype(mx.float32)
    in_dim = W.shape[1]
    placeholders[key] = mx.ones((in_dim,), dtype=mx.float32)
    print(f"  {name:70s} W {W.shape} in_dim={in_dim}", flush=True)

# Quantize + save artifacts
out = Path("output/flux2-klein-w4a4-mlx")
out.mkdir(parents=True, exist_ok=True)

specs = {}
for key, Hdiag in placeholders.items():
    name = key.replace(".", ".")
    for ln, mod in layers:
        if ln.replace(".", "__") == key:
            W = mod.weight.data.astype(mx.float32)
            t = compute_d1_scale(W, Hdiag, n_tokens=1000)
            packed, scales, pre_scale, bias, od, id_ = quantize_layer(
                W, Hdiag=Hdiag, n_tokens=1000, t=t,
                flips=0, offsets=(-1, 0, 1), do_flip=True, group_size=32,
            )
            break
    specs[key] = {"in": id_, "out": od, "has_t": True,
                  "block": BLOCK, "rotate": True,
                  "group_size": 32,
                  "activation_precision": "w4a4"}
    (out / f"{key}.W_packed").write_bytes(packed.tobytes())
    (out / f"{key}.W_scales").write_bytes(scales.tobytes())
    (out / f"{key}.pre_scale").write_bytes(
        (t if t is not None else mx.ones((W.shape[1],), dtype=mx.bfloat16)).tobytes())
    (out / f"{key}.bias").write_bytes(mod.bias.data.to(mx.bfloat16).tobytes())
    print(f"  {key:70s} packed {packed.shape}", flush=True)

# Manifest
(out / "macaq.json").write_text(json.dumps({
    "format": "macaq-dit-w4a4",
    "format_version": 1,
    "block": BLOCK,
    "family": "flux2-klein",
    "modules": specs,
}, indent=2) + "\n", encoding="utf-8")
print(f"done: {out}", flush=True)
print("PIPELINE COMPLETE")
