#!/usr/bin/env python3
"""End-to-end W4A4 measurement for the FLUX.2-klein DiT.

Loads the BF16 transformer in float32, then builds two quantized variants in
place and compares each against the BF16 reference on the same fixed input:

  1. weight-only  : dequantize the stored MXFP4 weights, bf16/fp32 matmul
                    (isolates the 4-bit *weight* error; same as the earlier eval)
  2. true W4A4    : also MXFP4-quantize the rotated activation to 4 bits
                    (isolates the activation-quantization error on top)

The W4A4 path mirrors macaq_dit_model.MACAQLinearDit:
    y = dequant(W') @ dequant(MXFP4(B (x * t)))
with 32-element E2M1/E8M0 blocks and the orthonormal block-Hadamard rotation.

Reports weight-space error and output-space rel L2 / cosine / SNR for both.
"""
import json
import os
import sys
import time

import numpy as np
import torch

BASE = sys.argv[1] if len(sys.argv) > 1 else "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates"
BF16 = ("/Users/hermit.dave/.cache/huggingface/hub/"
        "models--black-forest-labs--FLUX.2-klein-4B/snapshots/"
        "e7b7dc27f91deacad38e78976d1f2b499d76a294/transformer/")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

import mlx.core as mx  # noqa: E402
from diffusers import Flux2Transformer2DModel  # noqa: E402

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
MID = (E2M1[:-1] + E2M1[1:]) / 2  # nearest-level boundaries


def hadamard32():
    H = np.array([[1.0]])
    while H.shape[0] < 32:
        H = np.block([[H, H], [H, -H]])
    return torch.tensor(H / np.sqrt(H.shape[0]), dtype=torch.float32)


H32 = hadamard32()


def unrotate(Wq, t):
    out = Wq.clone()
    for i in range(Wq.shape[1] // 32):
        sl = slice(i * 32, (i + 1) * 32)
        out[:, sl] = Wq[:, sl] @ H32.T
    return out * t


def mxfp4_quantize(x, block=32):
    """Quantize the last dim into E2M1 codes with per-block E8M0 scales."""
    lead = x.shape[:-1]
    nblk = x.shape[-1] // block
    xf = x.reshape(-1, nblk, block).float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    # E8M0: 2^ceil(log2(amax/6)); clamp to representable exponents
    exp = torch.ceil(torch.log2((amax / 6.0).clamp_min(2.0**-127)))
    scale = torch.exp2(exp).clamp(max=2.0**127)
    q = xf.abs() / scale  # level index from magnitude; sign applied below
    idx = torch.bucketize(q, MID.to(q.device)).clamp(max=7)
    levels = E2M1.to(q.device)[idx]
    neg = xf < 0
    xq = torch.where(neg, -levels, levels) * scale
    return xq.reshape(*lead, x.shape[-1])


class W4A4ActLinear(torch.nn.Module):
    """True W4A4: quantized activation + dequantized rotated weight."""

    def __init__(self, Wq: torch.Tensor, t: torch.Tensor, rotate: bool = True):
        super().__init__()
        self.Wq = torch.nn.Parameter(Wq.float(), requires_grad=False)
        self.t = torch.nn.Parameter(t.float(), requires_grad=False)
        self.rotate = bool(rotate)

    def forward(self, x):
        xt = x * self.t
        b, s, k = xt.shape
        if self.rotate:
            xr = xt.reshape(b, s, k // 32, 32) @ H32.to(xt.device).T
        else:
            xr = xt.reshape(b, s, k)
        xq = mxfp4_quantize(xr)
        return xq.reshape(b, s, k) @ self.Wq.T

class WeightOnlyLinear(torch.nn.Module):
    def __init__(self, Wq: torch.Tensor, t: torch.Tensor, rotate: bool = True):
        super().__init__()
        self.Wq = torch.nn.Parameter(Wq.float(), requires_grad=False)
        self.t = torch.nn.Parameter(t.float(), requires_grad=False)
        self.rotate = bool(rotate)

    def forward(self, x):
        xt = x * self.t
        b, s, k = xt.shape
        if self.rotate:
            xr = xt.reshape(b, s, k // 32, 32) @ H32.to(xt.device).T
        else:
            xr = xt.reshape(b, s, k)
        return xr.reshape(b, s, k) @ self.Wq.T


def set_submodule(root, dotted, new):
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new)


def metrics(name, a, b):
    diff = (a - b).abs()
    rel = (diff.norm() / a.norm()).item()
    cos = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    snr = (10 * torch.log10((a.pow(2).sum() / diff.pow(2).sum()).clamp_min(1e-12))).item()
    print(f"\n{name}")
    print(f"  max abs:      {diff.max().item():.6f}")
    print(f"  mean abs:     {diff.mean().item():.6f}")
    print(f"  rel L2:       {rel:.6f}  ({rel*100:.3f}%)")
    print(f"  cosine:       {cos:.8f}")
    print(f"  SNR:          {snr:.2f} dB")


def main():
    cfg = json.load(open(os.path.join(BASE, "config.json")))
    mods = cfg["macaq"]["modules"]
    print(f"modules: {len(mods)}  device: {DEV}")

    print("loading BF16 (float32) ...")
    t0 = time.time()
    model = Flux2Transformer2DModel.from_pretrained(BF16, torch_dtype=torch.float32).to(DEV).eval()
    print(f"  loaded in {time.time()-t0:.1f}s")

    print("dequantizing MXFP4 weights ...")
    raw = mx.load(os.path.join(BASE, "model.safetensors"))
    Wq, T = {}, {}
    for name in mods:
        Wq[name] = np.array(mx.dequantize(
            raw[f"{name}.W_packed"], raw[f"{name}.W_scales"],
            group_size=32, bits=4, mode="mxfp4").astype(mx.float32))
        T[name] = np.array(raw[f"{name}.pre_scale"].astype(mx.float32))

    bf_state = model.state_dict()
    print("\nrotation check:")
    for name in list(mods)[:2] + list(mods)[-2:]:
        pt = name.replace("__", ".")
        W_bf = bf_state[f"{pt}.weight"].float().cpu()
        W_rec = unrotate(torch.tensor(Wq[name]), torch.tensor(T[name]))
        rel = ((W_rec - W_bf).norm() / W_bf.norm()).item()
        print(f"  {name:65s} rel={rel:.5f}")

    torch.manual_seed(42)
    b, s, k = 1, 128, 128
    x = torch.randn(b, s, k, device=DEV, dtype=torch.float32)
    t = torch.full((b,), 0.5, device=DEV, dtype=torch.float32)
    img_ids = torch.randint(0, 3, (b, s, 4), device=DEV)
    txt_ids = torch.randint(0, 3, (b, 8, 4), device=DEV)
    enc = torch.randn(b, 8, 7680, device=DEV, dtype=torch.float32) * 0.5

    def run():
        with torch.no_grad():
            return model(hidden_states=x, encoder_hidden_states=enc, timestep=t,
                         img_ids=img_ids, txt_ids=txt_ids).sample

    print("\nrunning BF16 reference ...")
    t0 = time.time()
    out_bf = run()
    print(f"  done in {time.time()-t0:.1f}s")

    print("\nrunning true W4A4 (quantized activation) ...")
    for name in mods:
        set_submodule(model, name.replace("__", "."),
                      W4A4ActLinear(torch.tensor(Wq[name]), torch.tensor(T[name])).to(DEV))
    t0 = time.time()
    out_w4a4 = run()
    print(f"  done in {time.time()-t0:.1f}s")
    metrics("TRUE W4A4 (weight + activation quant)", out_bf.float(), out_w4a4.float())

    print("\nrunning weight-only (dequantized weights, fp32 matmul) ...")
    for name in mods:
        set_submodule(model, name.replace("__", "."),
                      WeightOnlyLinear(torch.tensor(Wq[name]), torch.tensor(T[name])).to(DEV))
    t0 = time.time()
    out_wo = run()
    print(f"  done in {time.time()-t0:.1f}s")
    metrics("WEIGHT-ONLY (W4A4 storage, no act quant)", out_bf.float(), out_wo.float())


if __name__ == "__main__":
    main()