#!/usr/bin/env python3
"""Per-block real-activation diagnostic for the MACaQ FLUX.2-klein W4A4 builds.

For a real prompt/seed, capture the last diffusion step's transformer block
inputs from the BF16 pipeline.  Then, for each transformer block and each
build (gates / v5_real), replace that block's quantized linears with one of
three variants and compare the block output against the same block with the
original BF16 weights (float32 compute):

  w4a4   : dequantized 4-bit weight + quantized activation  (true W4A4)
  wonly  : dequantized 4-bit weight + BF16 activation        (weight-only)
  aonly  : BF16 weight + quantized activation                (activation-only)

This is a 2x2 decomposition per block on real activations.  It shows where
the W4A4 error is concentrated and whether the weight quant or the activation
quant (or both) dominates.

Usage:
  python layerwise_w4a4_real.py --prompts 02_fox_snow,03_library,04_astronaut_horse \
      --builds gates,v5_real --outdir output/layerwise_v1

Smoke:
  python layerwise_w4a4_real.py --prompts 02_fox_snow --builds gates --outdir /tmp/lw
"""
import argparse
import gc
import json
import os
import sys
import time

import mlx.core as mx
import numpy as np
import torch
import torch.nn as nn
from diffusers import Flux2Transformer2DModel

BASE = "/Users/hermit.dave/Projects/ml/macaq-mlx"
BF16 = ("/Users/hermit.dave/.cache/huggingface/hub/"
        "models--black-forest-labs--FLUX.2-klein-4B/snapshots/"
        "e7b7dc27f91deacad38e78976d1f2b499d76a294/transformer/")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

BUILDS = {
    "gates": "output/flux2-klein-w4a4-gates",
    "v5_real": "output/v5-real",
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="02_fox_snow,03_library,04_astronaut_horse")
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--builds", default="gates,v5_real")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--outdir", default="output/layerwise_v1")
    return ap.parse_args()


def to_float32(x):
    if torch.is_tensor(x):
        return x.float() if x.is_floating_point() else x
    if isinstance(x, list):
        return [to_float32(v) for v in x]
    if isinstance(x, tuple):
        return tuple(to_float32(v) for v in x)
    if isinstance(x, dict):
        return {k: to_float32(v) for k, v in x.items()}
    return x


def block_out(out):
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def block_metrics(ref, out):
    ref = ref.detach().float().flatten()
    out = out.detach().float().flatten()
    diff = ref - out
    adiff = diff.abs()
    rel = (diff.norm() / ref.norm().clamp_min(1e-12)).item()
    cos = torch.nn.functional.cosine_similarity(ref, out, dim=0).item()
    snr = (10 * torch.log10(
        (ref.pow(2).sum() / diff.pow(2).sum()).clamp_min(1e-12))).item()
    return rel, cos, snr, adiff.max().item(), adiff.mean().item()


def dequant(raw, name):
    wq = mx.dequantize(
        raw[f"{name}.W_packed"], raw[f"{name}.W_scales"],
        group_size=32, bits=4, mode="mxfp4",
    ).astype(mx.float32)
    t = raw[f"{name}.pre_scale"].astype(mx.float32)
    return torch.tensor(np.array(wq)), torch.tensor(np.array(t))


def make_variant(variant, wq, t, base_w, ev, WeightOnlyLinear, W4A4ActLinear, H32):
    if variant == "w4a4":
        return ev.W4A4Linear(wq, t).to(DEV)
    if variant == "wonly":
        return WeightOnlyLinear(wq, t).to(DEV)
    if variant == "aonly":
        # The W4A4 path expects the weight in the rotated basis.  The BF16
        # reference must be rotated too, otherwise this is not an
        # activation-only variant (the original code passed the original-basis
        # W and produced meaningless >90% A-only values).
        Wq_bf16 = (base_w.float().cpu() / t.float().cpu()).clone()
        for i in range(Wq_bf16.shape[1] // 32):
            sl = slice(i * 32, (i + 1) * 32)
            Wq_bf16[:, sl] = Wq_bf16[:, sl] @ H32
        return W4A4ActLinear(Wq_bf16, t.float().cpu()).to(DEV)
    raise ValueError(variant)


def capture_block_inputs(pipe, prompt, seed, steps):
    cap = {}
    transformer = pipe.transformer
    blocks = [(f"transformer_blocks", i, b)
              for i, b in enumerate(transformer.transformer_blocks)] + \
             [(f"single_transformer_blocks", i, b)
              for i, b in enumerate(transformer.single_transformer_blocks)]
    handles = []

    def clear():
        cap.clear()

    h0 = transformer.register_forward_pre_hook(
        lambda m, args, kwargs: clear(), with_kwargs=True)
    for kind, idx, block in blocks:
        def make_pre(kind, idx):
            def hook(mod, args, kwargs):
                cap[(kind, idx)] = (args, kwargs)
            return hook
        handles.append(block.register_forward_pre_hook(
            make_pre(kind, idx), with_kwargs=True))
    from eval_dit_images_multi import generate
    generate(pipe, prompt, seed, steps)
    for h in handles + [h0]:
        h.remove()
    return cap


def main():
    args = parse_args()
    # eval_dit_images.py / eval_dit_w4a4_e2e.py parse sys.argv at import time.
    sys.argv = [sys.argv[0], "dummy", "42", "4"]

    import eval_dit_images as ev  # noqa: E402
    from eval_dit_w4a4_e2e import (  # noqa: E402
        WeightOnlyLinear, W4A4ActLinear, H32,
    )
    from eval_dit_images_multi import PROMPTS  # noqa: E402

    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    builds = [b for b in args.builds.split(",") if b]
    prompt_map = dict(PROMPTS)
    ids = [p.strip() for p in args.prompts.split(",") if p.strip()]
    prompts = [(pid, prompt_map[pid]) for pid in ids if pid in prompt_map]
    if len(prompts) != len(ids):
        missing = [p for p in ids if p not in prompt_map]
        raise SystemExit(f"unknown prompts: {missing}; have {list(prompt_map)}")

    t0 = time.time()
    print(f"loading BF16 float32 transformer ...", flush=True)
    base = Flux2Transformer2DModel.from_pretrained(
        BF16, torch_dtype=torch.float32).to(DEV).eval()
    base_state = base.state_dict()
    blocks = [(f"transformer_blocks", i, b)
              for i, b in enumerate(base.transformer_blocks)] + \
             [(f"single_transformer_blocks", i, b)
              for i, b in enumerate(base.single_transformer_blocks)]
    print(f"  blocks: {len(blocks)}  device: {DEV}", flush=True)

    from eval_dit_images_multi import load_pipe
    pipe = load_pipe()
    captures = {}
    for pid, prompt in prompts:
        for seed in seeds:
            cap = capture_block_inputs(pipe, prompt, seed, args.steps)
            captures[(pid, seed)] = cap
            print(f"captured {pid} s{seed}: {len(cap)} blocks", flush=True)
    del pipe
    gc.collect()
    if torch.mps.is_available():
        torch.mps.empty_cache()
    print(f"captures done in {time.time()-t0:.1f}s", flush=True)

    rows = []
    for build in builds:
        quant_dir = BUILDS[build]
        raw = mx.load(os.path.join(quant_dir, "model.safetensors"))
        cfg = json.load(open(os.path.join(quant_dir, "config.json")))["macaq"]
        mod_names = (list(cfg["modules"].keys())
                     if isinstance(cfg["modules"], dict) else list(cfg["modules"]))
        build_dotted_to_raw = {name.replace("__", "."): name for name in mod_names}
        print(f"[{build}] modules: {len(mod_names)}", flush=True)
        for pid, prompt in prompts:
            for seed in seeds:
                cap = captures[(pid, seed)]
                for kind, idx, block in blocks:
                    specs = []
                    for mname, module in block.named_modules():
                        if not isinstance(module, nn.Linear):
                            continue
                        full_dotted = f"{kind}.{idx}.{mname}"
                        raw_full = build_dotted_to_raw.get(full_dotted)
                        if raw_full is None:
                            continue
                        wq, t = dequant(raw, raw_full)
                        base_key = full_dotted + ".weight"
                        base_w = base_state[base_key].float()
                        specs.append((mname, module, wq, t, base_w))
                    if not specs:
                        continue
                    args32, kwargs32 = cap[(kind, idx)]
                    args32 = to_float32(args32)
                    kwargs32 = to_float32(kwargs32)
                    with torch.no_grad():
                        ref = block_out(block(*args32, **kwargs32))
                    for variant in ["w4a4", "wonly", "aonly"]:
                        for mname, module, wq, t, base_w in specs:
                            new = make_variant(
                                variant, wq, t, base_w, ev,
                                WeightOnlyLinear, W4A4ActLinear, H32,
                            )
                            ev.set_submodule(block, mname, new)
                        with torch.no_grad():
                            out = block_out(block(*args32, **kwargs32))
                        rel, cos, snr, maxabs, meanabs = block_metrics(ref, out)
                        rows.append(dict(
                            prompt_id=pid, seed=int(seed), build=build,
                            block_type=kind, block_idx=idx, variant=variant,
                            rel_l2=float(rel), cosine=float(cos), snr=float(snr),
                            max_abs=float(maxabs), mean_abs=float(meanabs),
                        ))
                        for mname, module, _, _, _ in specs:
                            ev.set_submodule(block, mname, module)
        del raw
        gc.collect()
        if torch.mps.is_available():
            torch.mps.empty_cache()
        print(f"[{build}] done in {time.time()-t0:.1f}s, rows={len(rows)}", flush=True)

    jsonl_path = os.path.join(outdir, "layerwise_w4a4_real.jsonl")
    with open(jsonl_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # Per-block means over prompts/seeds.
    from collections import defaultdict
    grp = defaultdict(list)
    for r in rows:
        grp[(r["build"], r["block_type"], r["block_idx"], r["variant"])].append(r)
    by_block = {}
    for (build, btype, bidx, variant), rs in grp.items():
        by_block.setdefault((build, btype, bidx), {})[variant] = rs
    csv_path = os.path.join(outdir, "layerwise_by_block.csv")
    with open(csv_path, "w") as f:
        f.write("build,block_type,block_idx,n,rel_w4a4,rel_wonly,rel_aonly,"
                "snr_w4a4,snr_wonly,snr_aonly,dom,d_wonly_minus_w4a4,"
                "d_aonly_minus_w4a4\n")
        for (build, btype, bidx), d in sorted(
                by_block.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
            def mv(variant, key):
                rs = d.get(variant, [])
                return float(np.mean([r[key] for r in rs])) if rs else float("nan")
            w4, wo, ao = mv("w4a4", "rel_l2"), mv("wonly", "rel_l2"), mv("aonly", "rel_l2")
            dom = "weight" if wo > ao else ("activation" if ao > wo else "tie")
            f.write(f"{build},{btype},{bidx},{len(d.get('w4a4', []))},"
                    f"{w4:.6f},{wo:.6f},{ao:.6f},"
                    f"{mv('w4a4','snr'):.2f},{mv('wonly','snr'):.2f},{mv('aonly','snr'):.2f},"
                    f"{dom},{wo-w4:.6f},{ao-w4:.6f}\n")

    # Print the top blocks by W4A4 error.
    print("\nTop blocks by mean rel L2 (W4A4):")
    for build in builds:
        entries = []
        for (b, btype, bidx), d in by_block.items():
            if b != build or "w4a4" not in d:
                continue
            entries.append((np.mean([r["rel_l2"] for r in d["w4a4"]]),
                            btype, bidx, d))
        entries.sort(reverse=True, key=lambda x: x[0])
        print(f"\n  {build}:")
        for rel, btype, bidx, d in entries[:15]:
            wo = np.mean([r["rel_l2"] for r in d.get("wonly", [])]) if "wonly" in d else float("nan")
            ao = np.mean([r["rel_l2"] for r in d.get("aonly", [])]) if "aonly" in d else float("nan")
            dom = "weight" if wo > ao else ("activation" if ao > wo else "tie")
            print(f"    {btype}{bidx:02d}  w4a4={rel:.4f}  wonly={wo:.4f}  "
                  f"aonly={ao:.4f}  dom={dom}")

    print(f"\nwrote {jsonl_path}\nwrote {csv_path}\n"
          f"done in {time.time()-t0:.1f}s  rows={len(rows)}")


if __name__ == "__main__":
    main()