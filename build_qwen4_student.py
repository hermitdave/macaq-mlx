#!/usr/bin/env python3
"""Build a mixed-mode MXFP4/MXFP8 student for Qwen4-35B-A3B (qwen4_exp).

Stock mlx_lm convert quantizes with one global mode. This builder is the
MACaQ-track analogue of the RCO v2+attn8 recipe: attention projections (and
embeddings) at MXFP8 (8.25 bpw, g32), everything else MXFP4 (4.25 bpw, g32).
MACaQ refinement then applies only to the MXFP4 modules (the refiner filters
on mode == mxfp4), leaving MXFP8 attention RTN -- exactly the attn8 split.

Usage:
  PYTHONPATH=<pr2140-mlx-lm> python build_qwen4_student.py \
      --bf16 <BF16-dir> --output <out-dir> \
      [--attention-mode mxfp8|mxfp4] [--embed-mode mxfp8|mxfp4]
"""
import argparse
import time
from pathlib import Path

import mlx.core as mx
from mlx_lm.utils import load, load_config, quantize_model, save

ATTN_MARKERS = ("linear_attn.", "self_attn.", "indexer.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--attention-mode", default="mxfp8",
                    choices=["mxfp8", "mxfp4"])
    ap.add_argument("--embed-mode", default="mxfp8",
                    choices=["mxfp8", "mxfp4", "bf16"])
    ap.add_argument("--ple-mode", default="mxfp4",
                    choices=["mxfp4", "mxfp8", "affine6", "separate"],
                    help="PLE n-gram table quantization ('separate' keeps them out of the main model)")
    ap.add_argument("--hyper-mode", default="mxfp8",
                    choices=["mxfp8", "mxfp4"],
                    help="Hyper-connection mixer quantization")
    args = ap.parse_args()

    # NOTE: do not set_default_device(gpu) before load -- qwen4_exp sanitize
    # stacks 64 GB of BF16 experts; on GPU that materializes copies and jetsam
    # kills the process. Load on CPU (mmap), quantize on GPU after.
    mx.set_default_device(mx.cpu)
    t0 = time.time()
    # lazy=True is essential: eager load evals the sanitize stacks (64 GB
    # experts + 41 GB PLE copies) and gets jetsam-killed. Convert uses lazy.
    model, tokenizer = load(args.bf16, trust_remote_code=True, lazy=True)
    print(f"BF16 loaded in {time.time() - t0:.1f}s", flush=True)
    mx.set_default_device(mx.gpu)

    def predicate(path, module):
        if "ngram_embedding" in path:
            if args.ple_mode == "separate":
                return False
            if args.ple_mode == "mxfp8":
                return {"group_size": 32, "bits": 8, "mode": "mxfp8"}
            if args.ple_mode == "affine6":
                return {"group_size": 32, "bits": 6, "mode": "affine"}
            return True
        if "hyper_connection." in path or "hyper_connection_mixer." in path:
            if args.hyper_mode == "mxfp4":
                return True
            return {"group_size": 32, "bits": 8, "mode": "mxfp8"}
        if any(s in path for s in ATTN_MARKERS):
            if args.attention_mode == "mxfp4":
                return True
            return {"group_size": 32, "bits": 8, "mode": "mxfp8"}
        if path in ("model.embed_tokens", "lm_head"):
            if args.embed_mode == "bf16":
                return False
            if args.embed_mode == "mxfp4":
                return True
            return {"group_size": 32, "bits": 8, "mode": "mxfp8"}
        return True

    cfg = load_config(Path(args.bf16))
    t0 = time.time()
    model, qcfg = quantize_model(model, cfg, group_size=32, bits=4,
                                 mode="mxfp4", quant_predicate=predicate)
    print(f"quantized in {time.time() - t0:.1f}s", flush=True)

    if args.ple_mode == "separate":
        cleared = 0
        for layer in model.layers:
            ple = getattr(layer, "ple", None)
            pe = getattr(ple, "ple_embedding", None) if ple is not None else None
            ng = getattr(pe, "ngram_embedding", None) if pe is not None else None
            if ng is not None:
                cleared += len(ng)
                ng.clear()
        print(f"removed {cleared} ngram embedding tables from the main model",
              flush=True)

    q = qcfg.get("quantization", {})
    attn_entries = {k: v for k, v in q.items()
                    if any(s in k for s in ATTN_MARKERS)}
    print(f"quantization entries: {len(q)} total, {len(attn_entries)} attention/8-bit",
          flush=True)
    for k in sorted(attn_entries)[:3]:
        print(f"  {k}: {attn_entries[k]}", flush=True)

    t0 = time.time()
    save(args.output, args.bf16, model, tokenizer, qcfg)
    print(f"saved to {args.output} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
