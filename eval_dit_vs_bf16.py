#!/usr/bin/env python3
"""Compare the MACaQ W4A4 FLUX.2-klein DiT against the BF16 transformer.

Loads the BF16 Flux2Transformer2DModel in float32, then builds an identical
model whose 100 quantized linears are replaced by exact dequantizations of the
stored MXFP4 codes (W' = (W / t) B, applied as B(x*t) @ W'^T).  Non-quantized
layers (norms, embeddings, projections) are shared, so the measured difference
isolates the 4-bit weights.

Reports weight-space reconstruction error per layer and output-space error for
a fixed transformer input.
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch

os.environ.setdefault("PYTHONPATH", "/Users/hermit.dave/Projects/ml/macaq-mlx")

BASE = sys.argv[1] if len(sys.argv) > 1 else "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates"
BF16 = ("/Users/hermit.dave/.cache/huggingface/hub/"
        "models--black-forest-labs--FLUX.2-klein-4B/snapshots/"
        "e7b7dc27f91deacad38e78976d1f2b499d76a294/transformer/")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

import mlx.core as mx  # noqa: E402
from diffusers import Flux2Transformer2DModel  # noqa: E402


def hadamard32():
    """Normalized 32x32 Walsh-Hadamard (orthonormal, matches mx.hadamard_transform)."""
    H = np.array([[1.0]])
    while H.shape[0] < 32:
        H = np.block([[H, H], [H, -H]])
    return torch.tensor(H / np.sqrt(H.shape[0]), dtype=torch.float32)


H32 = hadamard32()


def unrotate(Wq, t):
    """Inverse of W' = (W / t) @ blockdiag(H32), per 32-column block."""
    out = Wq.clone()
    for i in range(Wq.shape[1] // 32):
        sl = slice(i * 32, (i + 1) * 32)
        out[:, sl] = Wq[:, sl] @ H32.T
    return out * t


class QuantLinear(torch.nn.Module):
    """B(x*t) @ W'^T, with W' dequantized from MXFP4 (W' = (W/t) B)."""

    def __init__(self, Wq: torch.Tensor, t: torch.Tensor):
        super().__init__()
        self.Wq = torch.nn.Parameter(Wq.float(), requires_grad=False)
        self.t = torch.nn.Parameter(t.float(), requires_grad=False)

    def forward(self, x):
        xt = x * self.t
        b, s, k = xt.shape
        xr = xt.reshape(b, s, k // 32, 32) @ H32.to(xt.device).T
        return xr.reshape(b, s, k) @ self.Wq.T


def load_model():
    return Flux2Transformer2DModel.from_pretrained(BF16, torch_dtype=torch.float32).to(DEV).eval()


def set_submodule(root, dotted, new):
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new)


def main():
    cfg = json.load(open(os.path.join(BASE, "config.json")))
    mods = cfg["macaq"]["modules"]
    print(f"modules: {len(mods)}  device: {DEV}")

    print("loading BF16 (float32) ...")
    t0 = time.time()
    bf = load_model()
    print(f"  loaded in {time.time()-t0:.1f}s")

    # ---- dequantize all stored layers with MLX -------------------------------
    print("dequantizing MXFP4 weights ...")
    t0 = time.time()
    raw = mx.load(os.path.join(BASE, "model.safetensors"))
    Wq, T = {}, {}
    for name in mods:
        Wq[name] = np.array(mx.dequantize(
            raw[f"{name}.W_packed"], raw[f"{name}.W_scales"],
            group_size=32, bits=4, mode="mxfp4").astype(mx.float32))
        T[name] = np.array(raw[f"{name}.pre_scale"].astype(mx.float32))
    print(f"  dequantized {len(Wq)} layers in {time.time()-t0:.1f}s")

    bf_state = bf.state_dict()

    # ---- validate rotation convention on a few layers ------------------------
    print("\nrotation check (reconstructed W vs BF16 W):")
    for name in list(mods)[:3] + list(mods)[-2:]:
        pt = name.replace("__", ".")
        W_bf = bf_state[f"{pt}.weight"].float().cpu()
        W_rec = unrotate(torch.tensor(Wq[name]), torch.tensor(T[name]))
        rel = ((W_rec - W_bf).norm() / W_bf.norm()).item()
        mx_abs = (W_rec - W_bf).abs().max().item()
        print(f"  {name:70s} rel={rel:.5f} maxabs={mx_abs:.5f}")

    # ---- weight-space error for all layers -----------------------------------
    print("\nweight-space error (dequantized + unscaled reconstruction vs BF16):")
    rels, maxs = [], []
    rows = []
    for name, spec in mods.items():
        pt = name.replace("__", ".")
        W_bf = bf_state[f"{pt}.weight"].float().cpu()
        W_rec = unrotate(torch.tensor(Wq[name]), torch.tensor(T[name]))
        rel = ((W_rec - W_bf).norm() / W_bf.norm()).item()
        mx_abs = (W_rec - W_bf).abs().max().item()
        rels.append(rel)
        maxs.append(mx_abs)
        rows.append((name, rel, mx_abs))
    rels = np.array(rels)
    print(f"  rel L2: mean={rels.mean():.5f} median={np.median(rels):.5f} "
          f"p95={np.percentile(rels,95):.5f} max={rels.max():.5f}")
    print(f"  max abs: mean={np.mean(maxs):.5f} max={np.max(maxs):.5f}")

    # ---- fixed input ----------------------------------------------------------
    torch.manual_seed(42)
    np.random.seed(42)
    b, s, k = 1, 128, 128
    x = torch.randn(b, s, k, device=DEV, dtype=torch.float32)
    t = torch.full((b,), 0.5, device=DEV, dtype=torch.float32)
    img_ids = torch.randint(0, 3, (b, s, 4), device=DEV)
    txt_ids = torch.randint(0, 3, (b, 8, 4), device=DEV)
    enc = torch.randn(b, 8, 7680, device=DEV, dtype=torch.float32) * 0.5

    def run(model):
        with torch.no_grad():
            return model(hidden_states=x, encoder_hidden_states=enc, timestep=t,
                         img_ids=img_ids, txt_ids=txt_ids).sample

    print("\nrunning BF16 reference ...")
    t0 = time.time()
    out_bf = run(bf)
    print(f"  done in {time.time()-t0:.1f}s")
    # keep the model alive: the W4A4 pass replaces its quantized linears in place

    print("replacing the 100 quantized linears in place ...")
    for name in mods:
        pt = name.replace("__", ".")
        set_submodule(bf, pt, QuantLinear(torch.tensor(Wq[name]), torch.tensor(T[name])).to(DEV))
    print(f"  replaced {len(mods)} linears")

    print("running W4A4 ...")
    t0 = time.time()
    out_wa = run(bf)
    print(f"  done in {time.time()-t0:.1f}s")

    a = out_bf.float()
    b_ = out_wa.float()
    diff = (a - b_).abs()
    denom = a.norm() + 1e-12
    rel_l2 = (diff.norm() / a.norm()).item()
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b_.flatten(), dim=0).item()
    snr_db = 10 * torch.log10((a.pow(2).sum() / diff.pow(2).sum()).clamp_min(1e-12)).item()

    print("\n" + "=" * 70)
    print("OUTPUT-LEVEL DIFFERENCE (full DiT, fixed input)")
    print("=" * 70)
    print(f"  output shape:        {tuple(a.shape)}")
    print(f"  BF16  mean/std:      {a.mean():.5f} / {a.std():.5f}")
    print(f"  W4A4  mean/std:      {b_.mean():.5f} / {b_.std():.5f}")
    print(f"  max abs diff:        {diff.max().item():.6f}")
    print(f"  mean abs diff:       {diff.mean().item():.6f}")
    print(f"  rel L2:              {rel_l2:.6f}  ({rel_l2*100:.3f}%)")
    print(f"  cosine similarity:   {cos:.8f}")
    print(f"  SNR:                 {snr_db:.2f} dB")
    print("=" * 70)

    # worst layers by weight error
    rows.sort(key=lambda r: -r[1])
    print("\nworst 5 layers by relative weight error:")
    for name, rel, mx_abs in rows[:5]:
        print(f"  {name:70s} rel={rel:.5f} maxabs={mx_abs:.5f}")


if __name__ == "__main__":
    main()