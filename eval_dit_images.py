#!/usr/bin/env python3
"""End-to-end image comparison: BF16 vs true W4A4 FLUX.2-klein through FluxPipeline.

The BF16 pipeline is generated first, then the transformer's 100 linear layers are
replaced with torch modules that reproduce the MACaQ W4A4 forward:
    y = dequant(W') @ dequant(MXFP4(B (x * t)))   # E2M1/E8M0, block 32
Text encoders and VAE stay BF16. Same prompt/seed/steps for both.

Usage: python3 eval_dit_images.py [prompt] [seed] [steps] [quant_dir]
"""
import os
import sys
import json

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

BASE = "/Users/hermit.dave/Projects/ml/macaq-mlx/output/flux2-klein-w4a4-gates"
MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

prompt = sys.argv[1] if len(sys.argv) > 1 else (
    "A futuristic cityscape at sunset, neon lights reflecting on wet streets, "
    "cyberpunk aesthetic, highly detailed")
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 6
quant_dir = sys.argv[4] if len(sys.argv) > 4 else BASE
W = H = 512
GUIDANCE = 3.5

import mlx.core as mx  # noqa: E402
from diffusers import Flux2KleinPipeline as FluxPipeline  # FLUX.2-klein class

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
MID = (E2M1[:-1] + E2M1[1:]) / 2


def hadamard32():
    h = np.array([[1.0]])
    while h.shape[0] < 32:
        h = np.block([[h, h], [h, -h]])
    return torch.tensor(h / np.sqrt(h.shape[0]), dtype=torch.float32)


H32 = hadamard32()


def mxfp4_quantize(x, block=32):
    lead = x.shape[:-1]
    nblk = x.shape[-1] // block
    xf = x.reshape(-1, nblk, block).float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    exp = torch.ceil(torch.log2((amax / 6.0).clamp_min(2.0**-127)))
    scale = torch.exp2(exp).clamp(max=2.0**127)
    q = xf.abs() / scale  # level index from magnitude; sign applied below
    idx = torch.bucketize(q, MID.to(q.device)).clamp(max=7)
    levels = E2M1.to(q.device)[idx]
    neg = xf < 0
    xq = torch.where(neg, -levels, levels) * scale
    return xq.reshape(*lead, x.shape[-1])


class W4A4Linear(nn.Module):
    def __init__(self, wq, t):
        super().__init__()
        self.Wq = nn.Parameter(wq, requires_grad=False)
        self.t = nn.Parameter(t, requires_grad=False)

    def forward(self, x):
        xt = x * self.t
        b, s, k = xt.shape
        xr = xt.reshape(b, s, k // 32, 32) @ H32.to(device=xt.device, dtype=xt.dtype).T
        xq = mxfp4_quantize(xr).to(xt.dtype)
        return xq.reshape(b, s, k) @ self.Wq.T


def set_submodule(root, dotted, new):
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new)


def ssim_torch(a, b, win=11, sigma=1.5):
    """Standard Gaussian-windowed SSIM (a,b: uint8 HxWx3 tensors)."""
    a = a.float().permute(2, 0, 1)[None] / 255.0
    b = b.float().permute(2, 0, 1)[None] / 255.0
    coords = torch.arange(win, dtype=torch.float32) - win // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :])[None, None].repeat(3, 1, 1, 1)
    c1, c2 = (0.01) ** 2, (0.03) ** 2
    pad = win // 2
    mu_x = torch.nn.functional.conv2d(a, k, padding=pad, groups=3)
    mu_y = torch.nn.functional.conv2d(b, k, padding=pad, groups=3)
    sigma_x = torch.nn.functional.conv2d(a * a, k, padding=pad, groups=3) - mu_x * mu_x
    sigma_y = torch.nn.functional.conv2d(b * b, k, padding=pad, groups=3) - mu_y * mu_y
    sigma_xy = torch.nn.functional.conv2d(a * b, k, padding=pad, groups=3) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2))
    return s.mean().item()


def main():
    print(f"quant dir: {quant_dir}")
    print("loading pipeline ...")
    pipe = FluxPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16,
                                       local_files_only=True).to(DEV)
    pipe.set_progress_bar_config(disable=True)
    print(f"  pipeline on {DEV}")

    def generate(tag):
        g = torch.Generator(device=DEV).manual_seed(seed)
        img = pipe(prompt=prompt, height=H, width=W, num_inference_steps=steps,
                   guidance_scale=GUIDANCE, generator=g).images[0]
        path = os.path.join(quant_dir, f"e2e_{tag}_seed{seed}.png")
        img.save(path)
        return path, img

    print("generating BF16 ...")
    bf_path, bf_img = generate("bf16")

    print("loading quantized weights ...")
    raw = mx.load(os.path.join(quant_dir, "model.safetensors"))
    cfg = json.load(open(os.path.join(quant_dir, "config.json")))["macaq"]
    transformer = pipe.transformer
    n = 0
    for name, spec in cfg["modules"].items():
        wq = mx.dequantize(raw[f"{name}.W_packed"], raw[f"{name}.W_scales"],
                           group_size=32, bits=4, mode="mxfp4").astype(mx.float32)
        t = raw[f"{name}.pre_scale"].astype(mx.float32)
        set_submodule(transformer, name.replace("__", "."),
                      W4A4Linear(torch.tensor(np.array(wq)).bfloat16(),
                                 torch.tensor(np.array(t)).bfloat16()).to(DEV))
        n += 1
    print(f"  replaced {n} linears with W4A4 (activation-quantized)")

    print("generating W4A4 ...")
    q_path, q_img = generate("w4a4")

    a = np.asarray(bf_img).astype(np.float32)
    b = np.asarray(q_img).astype(np.float32)
    mse = float(((a - b) ** 2).mean())
    psnr = float(10 * np.log10(255.0 ** 2 / max(mse, 1e-12)))
    mae = float(np.abs(a - b).mean())
    s = ssim_torch(torch.from_numpy(a), torch.from_numpy(b))
    print("\n" + "=" * 60)
    print(f"IMAGE COMPARISON  seed={seed}  steps={steps}  {W}x{H}")
    print("=" * 60)
    print(f"  MSE:   {mse:.2f}")
    print(f"  PSNR:  {psnr:.2f} dB")
    print(f"  MAE:   {mae:.3f} / 255")
    print(f"  SSIM:  {s:.5f}")
    print(f"  BF16:  {bf_path}")
    print(f"  W4A4:  {q_path}")

    # side-by-side
    comp = Image.new("RGB", (W * 2 + 20, H + 40), "black")
    comp.paste(bf_img, (0, 40))
    comp.paste(q_img, (W + 20, 40))
    d = ImageDraw.Draw(comp)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    except Exception:
        font = ImageFont.load_default()
    d.text((10, 8), "BF16", fill="white", font=font)
    d.text((W + 30, 8), "W4A4 (true, activation-quantized)", fill="white", font=font)
    comp_path = os.path.join(quant_dir, f"e2e_compare_seed{seed}.png")
    comp.save(comp_path)
    print(f"  compare: {comp_path}")


if __name__ == "__main__":
    main()