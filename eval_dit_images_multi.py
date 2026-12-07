#!/usr/bin/env python3
"""Multi-prompt BF16 vs true W4A4 image comparison for MACaQ DiT builds.

One BF16 reference per prompt is generated, then one true W4A4 image per
(build, prompt). For each pair: PSNR / SSIM / MAE vs the BF16 reference,
per-prompt comparison sheets, and a summary CSV.

Usage:
  python eval_dit_images_multi.py <outdir> <seed> <steps> <build_dir>[,<build_dir>...]
                                 [--names gates,v5_real] [--limit N]

Defaults: seed 42, 4 steps, 512x512, guidance 3.5 (same as the single-prompt eval).
"""
import argparse
import csv
import gc
import json
import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import mlx.core as mx
from diffusers import Flux2KleinPipeline as FluxPipeline

import eval_dit_images as ev
from eval_dit_w4a4_e2e import WeightOnlyLinear

W = H = 512
GUIDANCE = 3.5

PROMPTS = [
    ("01_cyberpunk",
     "A futuristic cityscape at sunset, neon lights reflecting on wet streets, "
     "cyberpunk aesthetic, highly detailed"),
    ("02_fox_snow",
     "A red fox in a snowy forest, soft morning light, highly detailed, naturalistic"),
    ("03_library",
     "A cozy library with warm lamplight, tall bookshelves, a cat asleep on a chair, "
     "painterly"),
    ("04_astronaut_horse",
     "An astronaut riding a horse on an alien desert planet, vivid colors, cinematic, "
     "highly detailed"),
    ("05_ukiyo_village",
     "A Japanese woodblock-style mountain village with cherry blossoms, soft rain, "
     "artistic"),
]


def load_pipe():
    pipe = FluxPipeline.from_pretrained(ev.MODEL_ID, torch_dtype=torch.bfloat16,
                                       local_files_only=True).to(ev.DEV)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def replace_linears(pipe, quant_dir, mode="w4a4", rotate=True):
    raw = mx.load(os.path.join(quant_dir, "model.safetensors"))
    cfg = json.load(open(os.path.join(quant_dir, "config.json")))["macaq"]
    transformer = pipe.transformer
    for name in cfg["modules"]:
        wq = mx.dequantize(raw[f"{name}.W_packed"], raw[f"{name}.W_scales"],
                           group_size=32, bits=4, mode="mxfp4").astype(mx.float32)
        t = raw[f"{name}.pre_scale"].astype(mx.float32)
        if mode == "w4a16":
            lin = WeightOnlyLinear(
                torch.tensor(np.array(wq)).bfloat16(),
                torch.tensor(np.array(t)).bfloat16(),
                rotate=rotate,
            )
        else:
            lin = ev.W4A4Linear(torch.tensor(np.array(wq)).bfloat16(),
                                torch.tensor(np.array(t)).bfloat16())
        ev.set_submodule(
            transformer, name.replace("__", "."),
            lin.to(ev.DEV),
        )
    return len(cfg["modules"])


def generate(pipe, prompt, seed, steps):
    g = torch.Generator(device=ev.DEV).manual_seed(seed)
    return pipe(prompt=prompt, height=W, width=W, num_inference_steps=steps,
                guidance_scale=GUIDANCE, generator=g).images[0]


def metrics(ref_img, out_img):
    a = np.asarray(ref_img).astype(np.uint8)
    b = np.asarray(out_img).astype(np.uint8)
    af, bf = a.astype(np.float32), b.astype(np.float32)
    mse = float(((af - bf) ** 2).mean())
    psnr = float(10 * np.log10(255.0 ** 2 / max(mse, 1e-12)))
    mae = float(np.abs(af - bf).mean())
    s = float(ev.ssim_torch(torch.from_numpy(a), torch.from_numpy(b)))
    return psnr, s, mae


def save_compare(path, panels, labels):
    w, h = panels[0].size
    pad, label_h = 20, 34
    canvas = Image.new("RGB", (len(panels) * w + (len(panels) + 1) * pad,
                              h + label_h + pad), "black")
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    except Exception:
        font = ImageFont.load_default()
    for i, (im, lab) in enumerate(zip(panels, labels)):
        x = pad + i * (w + pad)
        canvas.paste(im, (x, label_h))
        d.text((x, 8), lab, fill="white", font=font)
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("seed", type=int, nargs="?", default=42)
    ap.add_argument("steps", type=int, nargs="?", default=4)
    ap.add_argument("builds", help="comma-separated build dirs")
    ap.add_argument("--names", default=None, help="comma-separated short names")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts")
    args = ap.parse_args()

    builds = [b for b in args.builds.split(",") if b]
    names = (args.names.split(",") if args.names
             else [os.path.basename(os.path.normpath(b)) for b in builds])
    if len(names) != len(builds):
        raise SystemExit("--names must match the number of builds")
    prompts = PROMPTS[:args.limit] if args.limit else PROMPTS

    os.makedirs(args.outdir, exist_ok=True)
    for sub in ["bf16"] + names + ["compare"]:
        os.makedirs(os.path.join(args.outdir, sub), exist_ok=True)

    print(f"outdir={args.outdir} seed={args.seed} steps={args.steps} "
          f"builds={dict(zip(names, builds))}", flush=True)

    # Phase 1: one BF16 reference per prompt.
    pipe = load_pipe()
    for pid, prompt in prompts:
        t0 = time.time()
        img = generate(pipe, prompt, args.seed, args.steps)
        path = os.path.join(args.outdir, "bf16", f"{pid}.png")
        img.save(path)
        print(f"[bf16] {pid} in {time.time() - t0:.1f}s -> {path}", flush=True)
    del pipe
    gc.collect()

    # Phase 2: one W4A4 generation per build, reusing the replaced transformer.
    rows = []
    for name, bdir in zip(names, builds):
        print(f"[{name}] loading pipeline and replacing linears ...", flush=True)
        pipe = load_pipe()
        n = replace_linears(pipe, bdir)
        print(f"[{name}] replaced {n} linears", flush=True)
        for pid, prompt in prompts:
            t0 = time.time()
            row = {"prompt_id": pid, "prompt": prompt, "build": name,
                   "seed": args.seed, "steps": args.steps}
            try:
                img = generate(pipe, prompt, args.seed, args.steps)
                wpath = os.path.join(args.outdir, name, f"{pid}.png")
                img.save(wpath)
                bpath = os.path.join(args.outdir, "bf16", f"{pid}.png")
                psnr, ssim, mae = metrics(Image.open(bpath), img)
                row.update(psnr=psnr, ssim=ssim, mae=mae,
                           bf16_image=bpath, w4a4_image=wpath,
                           seconds=round(time.time() - t0, 1))
                print(f"[{name}] {pid}: PSNR {psnr:.4f} SSIM {ssim:.6f} "
                      f"MAE {mae:.3f} ({time.time() - t0:.1f}s)", flush=True)
            except Exception as e:
                row.update(error=repr(e), seconds=round(time.time() - t0, 1))
                print(f"[{name}] {pid}: ERROR {e!r}", flush=True)
            rows.append(row)
        del pipe
        gc.collect()

    # Per-prompt comparison sheets.
    for pid, _ in prompts:
        panels = [Image.open(os.path.join(args.outdir, "bf16", f"{pid}.png"))]
        labels = ["BF16"]
        for name in names:
            p = os.path.join(args.outdir, name, f"{pid}.png")
            if os.path.exists(p):
                panels.append(Image.open(p))
                labels.append(name)
        save_compare(os.path.join(args.outdir, "compare", f"{pid}.png"),
                     panels, labels)
    print("wrote comparison sheets", flush=True)

    # CSV summary.
    csv_path = os.path.join(args.outdir, "summary.csv")
    fields = ["prompt_id", "prompt", "build", "seed", "steps", "psnr", "ssim",
              "mae", "seconds", "bf16_image", "w4a4_image", "error"]
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in fields})
    print(f"wrote {csv_path}", flush=True)

    # Console summary.
    print("\nPer-prompt (PSNR / SSIM / MAE):", flush=True)
    header = f"{'prompt':18s}" + "".join(f"{n:>26s}" for n in names)
    print(header, flush=True)
    for pid, _ in prompts:
        cells = []
        for n in names:
            r = next((x for x in rows
                      if x["prompt_id"] == pid and x["build"] == n), None)
            cells.append(f"{r['psnr']:.3f}/{r['ssim']:.4f}/{r['mae']:.2f}"
                         if r and "error" not in r else "FAIL")
        print(f"{pid:18s}" + "".join(f"{c:>26s}" for c in cells), flush=True)
    print("\nMean per build:", flush=True)
    for n in names:
        vals = [r for r in rows if r["build"] == n and "error" not in r]
        if vals:
            print(f"  {n}: PSNR {np.mean([r['psnr'] for r in vals]):.4f}  "
                  f"SSIM {np.mean([r['ssim'] for r in vals]):.6f}  "
                  f"MAE {np.mean([r['mae'] for r in vals]):.3f}  "
                  f"(N={len(vals)})", flush=True)
    if len(names) == 2:
        a, b = names
        diffs = []
        for pid, _ in prompts:
            ra = next((r for r in rows if r["prompt_id"] == pid and r["build"] == a), None)
            rb = next((r for r in rows if r["prompt_id"] == pid and r["build"] == b), None)
            if ra and rb and "error" not in ra and "error" not in rb:
                diffs.append((pid, rb["psnr"] - ra["psnr"],
                              rb["ssim"] - ra["ssim"], rb["mae"] - ra["mae"]))
        if diffs:
            print(f"\nPaired {b} - {a}:", flush=True)
            for pid, dp, ds, dm in diffs:
                print(f"  {pid}: dPSNR {dp:+.4f}  dSSIM {ds:+.6f}  dMAE {dm:+.3f}",
                      flush=True)
            print(f"  mean: dPSNR {np.mean([d[1] for d in diffs]):+.4f}  "
                  f"dSSIM {np.mean([d[2] for d in diffs]):+.6f}  "
                  f"dMAE {np.mean([d[3] for d in diffs]):+.3f}", flush=True)


if __name__ == "__main__":
    main()