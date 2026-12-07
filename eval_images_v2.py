#!/usr/bin/env python3
"""Better real-image measurement for the MACaQ FLUX.2-klein W4A4 builds.

Design
------
* 10 prompts x 2 seeds (42, 43) = 20 samples per build.  The existing 5
  prompts/seed 42 images are reused/copied; the other 15 samples per build
  are generated.
* Builds: gates (W4A4), v5_real (W4A4, real-text Hessians), and
  mlx4bit_w4a16 (the popular MLX 4-bit W4A16 quant, used as the upper
  reference; it is NOT a same-scheme W4A4 comparison).
* Metrics vs the BF16 reference: PSNR / SSIM / MAE + LPIPS (VGG, perceptual).
* Long-format JSONL (raw, resumable), summary CSVs, a summary.txt, and
  per-sample 5-panel comparison sheets (BF16 + the three builds).

Usage:
  python eval_images_v2.py [--outdir output/measurement_v2]
                           [--seeds 42,43] [--limit N]
                           [--builds gates,v5_real,mlx4bit_w4a16]
                           [--reuse-existing] [--force]

The script is resumable: existing images/metrics are skipped unless
--force is passed.  Use --limit/--builds for a smoke run.
"""
import argparse
import csv
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from PIL import Image
from lpips import LPIPS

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
    ("06_hand_cube",
     "A human hand holding a translucent glass cube, studio lighting, highly detailed, "
     "realistic"),
    ("07_night_market",
     "A crowded night market in Asia, colorful lanterns, wet streets, cinematic, "
     "highly detailed"),
    ("08_koi_pond",
     "A red koi fish swimming in a clear pond, lily pads, soft sunlight, macro "
     "photography, highly detailed"),
    ("09_mechanic_portrait",
     "A portrait of an old mechanic with a greasy face and wrench, dramatic side "
     "lighting, photorealistic"),
    ("10_abstract_landscape",
     "An abstract geometric landscape with long shadows, bold colors, minimalist, "
     "highly detailed"),
]
SEEDS = [42, 43]

# Existing 5 prompts / seed 42 live here (reused, not regenerated).
EXISTING_DIRS = {
    "bf16": "output/multi_prompt/run1/bf16",
    "gates": "output/multi_prompt/run1/gates",
    "v5_real": "output/multi_prompt/run1/v5_real",
    "mlx4bit_w4a16": "output/mlx_compare/mlx4bit_torch/mlx4bit",
}
BUILDS = {
    "gates": ("w4a4", "output/flux2-klein-w4a4-gates", True),
    "v5_real": ("w4a4", "output/v5-real", True),
    "mlx4bit_w4a16": ("mlx4bit", "mlx-community/FLUX.2-Klein-4B-4bit", True),
    # Internal MACaQ W4A16 controls: same packed weights as gates, but
    # bf16 activations (no activation quant). The no-Hadamard build is a
    # separate MXFP4 quantization with rotate=False.
    "w4a16_had": ("w4a16", "output/flux2-klein-w4a4-gates", True),
    "w4a16_nohad": ("w4a16", "output/flux2-klein-w4a4-nohad-noflip", False),
    "w4a16_had_noflip": ("w4a16", "output/flux2-klein-w4a4-had-noflip", True),
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="output/measurement_v2")
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N prompts (smoke test)")
    ap.add_argument("--builds", default="gates,v5_real,mlx4bit_w4a16")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--reuse-existing", action="store_true", default=True,
                    help="copy the existing 5 prompts/seed 42 images and skip them")
    ap.add_argument("--no-reuse-existing", dest="reuse_existing", action="store_false")
    ap.add_argument("--force", action="store_true",
                    help="regenerate images even if they exist")
    return ap.parse_args()


def main():
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    prompts = PROMPTS[: args.limit] if args.limit else PROMPTS
    builds = [b for b in args.builds.split(",") if b]
    unknown = [b for b in builds if b not in BUILDS]
    if unknown:
        raise SystemExit(f"unknown builds: {unknown}; choose from {list(BUILDS)}")

    # eval_dit_images.py parses sys.argv at import time; give it a compatible argv.
    sys.argv = [sys.argv[0], "dummy", "42", "4"]
    import eval_dit_images as ev  # noqa: E402
    from eval_dit_images_multi import (  # noqa: E402
        generate, load_pipe, metrics, replace_linears, save_compare,
    )
    from eval_mlx4bit_torch import load_mlx4bit_state  # noqa: E402

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    for sub in ["bf16"] + builds + ["compare"]:
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)
    jsonl_path = os.path.join(outdir, "summary.jsonl")
    done = {}
    if os.path.exists(jsonl_path) and not args.force:
        with open(jsonl_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[(r["prompt_id"], int(r["seed"]), r["build"])] = r

    # Reuse the existing 5 prompts / seed 42 images.
    copied = 0
    if args.reuse_existing:
        for pid, _ in prompts:
            if 42 not in seeds:
                continue
            for build in ["bf16"] + builds:
                src = os.path.join(EXISTING_DIRS.get(build, ""), f"{pid}.png")
                dst = os.path.join(outdir, build, f"{pid}_s42.png")
                if os.path.exists(src) and not os.path.exists(dst):
                    shutil.copy2(src, dst)
                    copied += 1
    print(f"outdir={outdir} prompts={len(prompts)} seeds={seeds} builds={builds} "
          f"steps={args.steps} reused_jsonl={len(done)} copied_existing={copied}",
          flush=True)

    # LPIPS (VGG) on CPU; 512x512, 20 samples/build is fast.
    lpips_fn = LPIPS(net="vgg").eval()

    def lpips_metric(ref, out):
        x = torch.from_numpy(
            np.asarray(ref).astype(np.float32) / 255.0
        ).permute(2, 0, 1).unsqueeze(0)
        y = torch.from_numpy(
            np.asarray(out).astype(np.float32) / 255.0
        ).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            return float(lpips_fn(x * 2 - 1, y * 2 - 1).item())

    def bf16_path(pid, seed):
        return os.path.join(outdir, "bf16", f"{pid}_s{seed}.png")

    def build_path(build, pid, seed):
        return os.path.join(outdir, build, f"{pid}_s{seed}.png")

    def append_row(row):
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        done[(row["prompt_id"], int(row["seed"]), row["build"])] = row

    def metric_row(pid, prompt, seed, build):
        ref = Image.open(bf16_path(pid, seed)).convert("RGB")
        out = Image.open(build_path(build, pid, seed)).convert("RGB")
        psnr, ssim, mae = metrics(ref, out)
        lp = lpips_metric(ref, out)
        return dict(prompt_id=pid, prompt=prompt, seed=int(seed), build=build,
                    psnr=float(psnr), ssim=float(ssim), mae=float(mae),
                    lpips=float(lp), bf16_image=bf16_path(pid, seed),
                    w4a4_image=build_path(build, pid, seed), error="")

    # 1) BF16 references (generate only the missing samples).
    missing_bf16 = [(pid, prompt, seed) for pid, prompt in prompts for seed in seeds
                    if not os.path.exists(bf16_path(pid, seed))]
    if missing_bf16:
        print(f"generating {len(missing_bf16)} BF16 references ...", flush=True)
        pipe = load_pipe()
        for pid, prompt, seed in missing_bf16:
            t0 = time.time()
            img = generate(pipe, prompt, seed, args.steps)
            img.save(bf16_path(pid, seed))
            print(f"  [bf16] {pid} s{seed}: {time.time()-t0:.1f}s", flush=True)
        del pipe
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # 2) Build images (generate only the missing samples for each build).
    gen_times = {}
    for build in builds:
        kind, path, rotate = BUILDS[build]
        missing = [(pid, prompt, seed) for pid, prompt in prompts for seed in seeds
                   if not os.path.exists(build_path(build, pid, seed))]
        if not missing:
            print(f"[{build}] all images exist; skipping generation", flush=True)
            continue
        print(f"[{build}] generating {len(missing)} images ...", flush=True)
        pipe = load_pipe()
        if kind in ("w4a4", "w4a16"):
            n = replace_linears(pipe, path, mode=kind, rotate=rotate)
            print(f"[{build}] replaced {n} linears (mode={kind}, rotate={rotate})", flush=True)
        elif kind == "mlx4bit":
            state = load_mlx4bit_state(path)
            missing_keys, unexpected = pipe.transformer.load_state_dict(
                state, strict=False)
            print(f"[{build}] transformer load: missing={len(missing_keys)} "
                  f"unexpected={len(unexpected)}", flush=True)
            if missing_keys or unexpected:
                raise SystemExit("4-bit transformer load mismatch")
        else:
            raise SystemExit(f"unknown build kind {kind}")
        for pid, prompt, seed in missing:
            t0 = time.time()
            img = generate(pipe, prompt, seed, args.steps)
            img.save(build_path(build, pid, seed))
            gen_times[(build, pid, seed)] = time.time() - t0
            print(f"  [{build}] {pid} s{seed}: {time.time()-t0:.1f}s", flush=True)
        del pipe
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # 3) Metrics for any sample not already in the JSONL.
    pending = []
    for build in builds:
        for pid, prompt in prompts:
            for seed in seeds:
                key = (pid, seed, build)
                if key not in done:
                    pending.append((pid, prompt, seed, build))
    print(f"computing metrics for {len(pending)} samples ...", flush=True)
    for pid, prompt, seed, build in pending:
        t0 = time.time()
        try:
            row = metric_row(pid, prompt, seed, build)
            row["seconds"] = round(time.time() - t0, 2)
            row["gen_seconds"] = round(gen_times.get((build, pid, seed), 0.0), 2)
            append_row(row)
            print(f"  [{build}] {pid} s{seed}: "
                  f"PSNR {row['psnr']:.3f} SSIM {row['ssim']:.4f} "
                  f"MAE {row['mae']:.2f} LPIPS {row['lpips']:.4f}", flush=True)
        except Exception as e:
            row = dict(prompt_id=pid, prompt=prompt, seed=int(seed), build=build,
                       error=repr(e), seconds=round(time.time() - t0, 2))
            append_row(row)
            print(f"  [{build}] {pid} s{seed}: ERROR {e!r}", flush=True)

    # 4) Comparison sheets.
    print("writing comparison sheets ...", flush=True)
    for pid, _ in prompts:
        for seed in seeds:
            panels = [Image.open(bf16_path(pid, seed)).convert("RGB")]
            labels = ["BF16"]
            ok = True
            for build in builds:
                p = build_path(build, pid, seed)
                if not os.path.exists(p):
                    ok = False
                    break
                panels.append(Image.open(p).convert("RGB"))
                labels.append(build.replace("_", " "))
            if ok:
                save_compare(os.path.join(outdir, "compare", f"{pid}_s{seed}.png"),
                             panels, labels)
    print("wrote comparison sheets", flush=True)

    # 5) Summary / aggregates.
    rows = list(done.values())
    # Re-read to include rows appended after the initial load.
    if os.path.exists(jsonl_path):
        with open(jsonl_path) as f:
            rows = [json.loads(l) for l in f if l.strip()]
    # Dedupe by (pid, seed, build), keeping the last.
    latest = {}
    for r in rows:
        latest[(r["prompt_id"], int(r["seed"]), r["build"])] = r
    rows = list(latest.values())
    good = [r for r in rows if not r.get("error")]
    by_build = {}
    for r in good:
        by_build.setdefault(r["build"], []).append(r)

    print("\nPer-build mean +- std over samples:")
    header = f"{'build':18s} {'n':>3s} {'PSNR':>16s} {'SSIM':>16s} {'MAE':>16s} {'LPIPS':>16s}"
    print(header)
    for build in builds:
        rs = by_build.get(build, [])
        if not rs:
            continue
        def ms(key):
            v = np.array([r[key] for r in rs], dtype=np.float64)
            return f"{v.mean():.4f}+-{v.std():.4f}"
        print(f"{build:18s} {len(rs):3d} {ms('psnr'):>16s} {ms('ssim'):>16s} "
              f"{ms('mae'):>16s} {ms('lpips'):>16s}")

    # Paired diffs per sample.
    def lookup(pid, seed, build):
        return next((r for r in good
                    if r["prompt_id"] == pid and int(r["seed"]) == seed
                    and r["build"] == build), None)

    pairs = []
    for pid, _ in prompts:
        for seed in seeds:
            g = lookup(pid, seed, "gates")
            v = lookup(pid, seed, "v5_real")
            m = lookup(pid, seed, "mlx4bit_w4a16")
            if not (g and v and m):
                continue
            for metric in ["psnr", "ssim", "mae", "lpips"]:
                pairs.append(dict(prompt_id=pid, seed=int(seed), metric=metric,
                                  gates=g[metric], v5_real=v[metric],
                                  mlx4bit_w4a16=m[metric],
                                  d_v5_minus_gates=v[metric] - g[metric],
                                  d_mlx4bit_minus_v5_real=m[metric] - v[metric],
                                  d_mlx4bit_minus_gates=m[metric] - g[metric]))
    if pairs:
        with open(os.path.join(outdir, "paired_diffs.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(pairs[0].keys()))
            wr.writeheader()
            wr.writerows(pairs)

    def paired_stats(metric, sign=1.0):
        vals = np.array([p["d_v5_minus_gates"] * sign for p in pairs
                        if p["metric"] == metric], dtype=np.float64)
        if len(vals) == 0:
            return None
        return float(vals.mean()), float(vals.std()), len(vals)

    print("\nPaired v5_real - gates (MAE/LPIPS sign-flipped so positive "
          "= v5_real better):")
    for metric, sign, label in [
        ("psnr", 1.0, "PSNR (higher better)"),
        ("ssim", 1.0, "SSIM (higher better)"),
        ("mae", -1.0, "MAE (lower better)"),
        ("lpips", -1.0, "LPIPS (lower better)"),
    ]:
        st = paired_stats(metric, sign)
        if st:
            mean, std, n = st
            wins = int(np.sum(np.array([p["d_v5_minus_gates"] for p in pairs
                                       if p["metric"] == metric]) * sign > 0))
            print(f"  {label:26s} {mean:+.4f} +- {std:.4f}  N={n}  "
                  f"v5_real wins {wins}/{n}")

    # Per-prompt means (over seeds).
    print("\nPer-prompt means (over seeds):")
    print(f"{'prompt':24s} {'gates P/S/M/L':>28s} {'v5_real P/S/M/L':>28s} "
          f"{'mlx4bit_w4a16 P/S/M/L':>32s}")
    for pid, prompt in prompts:
        cells = []
        for build in ["gates", "v5_real", "mlx4bit_w4a16"]:
            rs = [r for r in good if r["prompt_id"] == pid and r["build"] == build]
            if rs:
                cells.append(
                    f"{np.mean([r['psnr'] for r in rs]):.3f}/"
                    f"{np.mean([r['ssim'] for r in rs]):.4f}/"
                    f"{np.mean([r['mae'] for r in rs]):.2f}/"
                    f"{np.mean([r['lpips'] for r in rs]):.4f}")
            else:
                cells.append("-")
        print(f"{pid:24s} {cells[0]:>28s} {cells[1]:>28s} {cells[2]:>32s}")

    # CSVs.
    with open(os.path.join(outdir, "summary_by_build.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["build", "n", "psnr_mean", "psnr_std", "ssim_mean",
                    "ssim_std", "mae_mean", "mae_std", "lpips_mean", "lpips_std",
                    "gen_seconds_mean"])
        for build in builds:
            rs = by_build.get(build, [])
            if not rs:
                continue
            row = [build, len(rs)]
            for k in ["psnr", "ssim", "mae", "lpips"]:
                v = np.array([r[k] for r in rs], dtype=np.float64)
                row += [round(float(v.mean()), 6), round(float(v.std()), 6)]
            row.append(round(float(np.mean([r.get("gen_seconds", 0.0) for r in rs])), 4))
            wr.writerow(row)

    with open(os.path.join(outdir, "summary_by_prompt.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["prompt_id", "prompt", "n_seeds", "build", "psnr_mean",
                    "ssim_mean", "mae_mean", "lpips_mean", "gen_seconds_mean"])
        for pid, prompt in prompts:
            for build in builds:
                rs = [r for r in good if r["prompt_id"] == pid and r["build"] == build]
                if not rs:
                    continue
                wr.writerow([pid, prompt, len(rs), build] + [
                    round(float(np.mean([r[k] for r in rs])), 6)
                    for k in ["psnr", "ssim", "mae", "lpips"]
                ] + [round(float(np.mean([r.get("gen_seconds", 0.0) for r in rs])), 4)])

    with open(os.path.join(outdir, "summary.txt"), "w") as f:
        f.write("Measurement v2: 10 prompts x 2 seeds = 20 samples/build; "
                "metrics vs BF16 (PSNR/SSIM/MAE) + LPIPS (VGG), plus generation time.\n")
        f.write(f"Builds: {', '.join(builds)}.\n\n")
        f.write("Per-build mean +- std:\n")
        for build in builds:
            rs = by_build.get(build, [])
            if not rs:
                continue
            f.write(f"  {build}: n={len(rs)} " + " ".join(
                f"{k}={np.mean([r[k] for r in rs]):.4f}+-{np.std([r[k] for r in rs]):.4f}"
                for k in ["psnr", "ssim", "mae", "lpips"]) +
                f" gen_seconds={np.mean([r.get('gen_seconds', 0.0) for r in rs]):.2f}\n")
        f.write("\nPaired v5_real - gates (MAE/LPIPS sign-flipped so "
                "positive = v5_real better):\n")
        for metric, sign, label in [
            ("psnr", 1.0, "PSNR (higher better)"),
            ("ssim", 1.0, "SSIM (higher better)"),
            ("mae", -1.0, "MAE (lower better)"),
            ("lpips", -1.0, "LPIPS (lower better)"),
        ]:
            st = paired_stats(metric, sign)
            if st:
                f.write(f"  {label}: {st[0]:+.4f} +- {st[1]:.4f} N={st[2]}\n")
        f.write("\nPer-prompt means (over seeds):\n")
        for pid, prompt in prompts:
            cells = []
            for build in ["gates", "v5_real", "mlx4bit_w4a16"]:
                rs = [r for r in good if r["prompt_id"] == pid and r["build"] == build]
                cells.append(
                    f"{np.mean([r['psnr'] for r in rs]):.3f}/"
                    f"{np.mean([r['ssim'] for r in rs]):.4f}/"
                    f"{np.mean([r['mae'] for r in rs]):.2f}/"
                    f"{np.mean([r['lpips'] for r in rs]):.4f}"
                    if rs else "-")
            f.write(f"  {pid}: {cells[0]} | {cells[1]} | {cells[2]}\n")
    print(f"\nwrote {outdir}/summary.jsonl, summary_by_build.csv, "
          f"summary_by_prompt.csv, paired_diffs.csv, summary.txt")


if __name__ == "__main__":
    main()