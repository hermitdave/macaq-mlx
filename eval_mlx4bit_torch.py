#!/usr/bin/env python3
"""Evaluate the popular MLX 4-bit FLUX.2-klein-4B quant in the torch pipeline.

The MLX repo ``mlx-community/FLUX.2-Klein-4B-4bit`` is a standard MLX affine
4-bit, weight-only (W4A16) quantization of the FLUX.2-klein-4B transformer
(group size 64, per-group scales/biases).  This script dequantizes those
weights with MLX, loads them into the torch ``Flux2KleinPipeline``, and runs
the same prompts/seeds/steps as the MACaQ multi-prompt eval.  That gives a
same-stack, same-seed comparison of the MLX 4-bit weights against the BF16
reference and against the W4A4 MACaQ builds.

Note on the comparison: the MLX repo is W4A16 (weight-only), while the MACaQ
v5-real build is W4A4 (weight + activation quantization).  The numbers are
directly comparable as image fidelity against the BF16 reference, but the
quantization schemes are not identical.

Usage:
  python eval_mlx4bit_torch.py [--outdir output/mlx_compare/mlx4bit_torch]
                              [--model mlx-community/FLUX.2-Klein-4B-4bit]
                              [--seed 42] [--steps 4] [--limit N]
"""
import argparse
import csv
import glob
import os
import sys

import mlx.core as mx
import numpy as np
import torch
from PIL import Image


def remap_key(k: str) -> str:
    """Map the mflux MLX key names to the torch diffusers transformer names."""
    if k.startswith("time_guidance_embed.linear_"):
        return k.replace(
            "time_guidance_embed.linear_",
            "time_guidance_embed.timestep_embedder.linear_",
            1,
        )
    # The double-stream blocks use a Sequential(Dropout, Linear) for to_out;
    # the single-stream blocks use a plain Linear.  Only remap the former.
    if k.startswith("transformer_blocks.") and k.endswith(".attn.to_out.weight"):
        return k[: -len(".weight")] + ".0.weight"
    return k


def load_mlx4bit_state(model_id: str):
    """Dequantize the MLX 4-bit safetensors into a torch BF16 state dict."""
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        model_id,
        allow_patterns=["transformer/*"],
        local_files_only=False,
    )
    raw = {}
    for f in sorted(glob.glob(os.path.join(snapshot, "transformer", "*.safetensors"))):
        raw.update(mx.load(f))

    state = {}
    n_quant = 0
    for k, v in raw.items():
        if k.endswith((".scales", ".biases")):
            continue
        if k.endswith(".weight"):
            sk, bk = k[:-7] + ".scales", k[:-7] + ".biases"
            if sk in raw and bk in raw:
                v = mx.dequantize(
                    v, raw[sk], raw[bk], group_size=64, bits=4, mode="affine"
                )
                n_quant += 1
        tk = remap_key(k)
        state[tk] = torch.from_numpy(
            np.array(v.astype(mx.float32), dtype=np.float32)
        ).to(torch.bfloat16)
    print(f"mlx4bit: loaded {len(state)} tensors ({n_quant} dequantized linears)")
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="output/mlx_compare/mlx4bit_torch")
    ap.add_argument("--model", default="mlx-community/FLUX.2-Klein-4B-4bit")
    ap.add_argument("--ref-dir", default="output/multi_prompt/run1/bf16")
    ap.add_argument("--build", default="mlx4bit")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    # eval_dit_images.py parses sys.argv at import time; give it a compatible argv.
    sys.argv = [sys.argv[0], "dummy", str(args.seed), str(args.steps)]
    import eval_dit_images as ev  # noqa: E402
    from eval_dit_images_multi import (  # noqa: E402
        PROMPTS, generate, load_pipe, metrics, save_compare,
    )

    prompts = PROMPTS[: args.limit] if args.limit else PROMPTS
    build_dir = os.path.join(args.outdir, args.build)
    cmp_dir = os.path.join(args.outdir, "compare")
    os.makedirs(build_dir, exist_ok=True)
    os.makedirs(cmp_dir, exist_ok=True)

    print(f"outdir={args.outdir} model={args.model} seed={args.seed} "
          f"steps={args.steps}", flush=True)

    pipe = load_pipe()
    state = load_mlx4bit_state(args.model)
    missing, unexpected = pipe.transformer.load_state_dict(state, strict=False)
    print(f"transformer load: missing={len(missing)} unexpected={len(unexpected)}",
          flush=True)
    if missing or unexpected:
        print("  missing:", missing[:10])
        print("  unexpected:", unexpected[:10])

    rows = []
    for pid, prompt in prompts:
        t0 = __import__("time").time()
        img = generate(pipe, prompt, args.seed, args.steps)
        wpath = os.path.join(build_dir, f"{pid}.png")
        img.save(wpath)
        ref = Image.open(os.path.join(args.ref_dir, f"{pid}.png"))
        psnr, ssim, mae = metrics(ref, img)
        rows.append(dict(prompt_id=pid, prompt=prompt, build=args.build,
                         seed=args.seed, steps=args.steps, psnr=psnr, ssim=ssim,
                         mae=mae, seconds=round(__import__("time").time() - t0, 1),
                         bf16_image=os.path.join(args.ref_dir, f"{pid}.png"),
                         w4a4_image=wpath))
        print(f"[{args.build}] {pid}: PSNR {psnr:.4f} SSIM {ssim:.6f} "
              f"MAE {mae:.3f} ({rows[-1]['seconds']}s)", flush=True)

    for pid, _ in prompts:
        panels = [Image.open(os.path.join(args.ref_dir, f"{pid}.png"))]
        labels = ["BF16"]
        extra = [
            ("gates", "output/multi_prompt/run1/gates"),
            ("v5_real", "output/multi_prompt/run1/v5_real"),
        ]
        for name, d in extra:
            p = os.path.join(d, f"{pid}.png")
            if os.path.exists(p):
                panels.append(Image.open(p))
                labels.append(name)
        p = os.path.join(build_dir, f"{pid}.png")
        if os.path.exists(p):
            panels.append(Image.open(p))
            labels.append(args.build)
        save_compare(os.path.join(cmp_dir, f"{pid}.png"), panels, labels)

    csv_path = os.path.join(args.outdir, "summary.csv")
    fields = ["prompt_id", "prompt", "build", "seed", "steps", "psnr", "ssim",
              "mae", "seconds", "bf16_image", "w4a4_image"]
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: r.get(k, "") for k in fields})

    print("\nPer-prompt (PSNR / SSIM / MAE):")
    for r in rows:
        print(f"  {r['prompt_id']:18s} {r['psnr']:.4f} / {r['ssim']:.6f} / "
              f"{r['mae']:.3f}")
    print(f"\nMean {args.build}: PSNR {np.mean([r['psnr'] for r in rows]):.4f}  "
          f"SSIM {np.mean([r['ssim'] for r in rows]):.6f}  "
          f"MAE {np.mean([r['mae'] for r in rows]):.3f}  "
          f"(N={len(rows)})")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()