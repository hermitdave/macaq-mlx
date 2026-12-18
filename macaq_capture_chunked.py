#!/usr/bin/env python3
"""MACaQ streamed Pass 1: per-layer Hessian capture with expert chunking for large MoE."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from macaq_refine import (  # noqa: E402
    Catcher,
    calibration_batches,
    get_module,
    layer_index,
    set_module,
)


class ChunkedSwitchCatcher(nn.Module):
    """SwitchCatcher that processes experts in chunks and saves partial Hessians."""

    def __init__(self, module, expert_chunk: int = 32):
        super().__init__()
        self.module = module
        self.expert_chunk = expert_chunk
        self.H_parts = []  # List of (expert_start, expert_end, H_chunk)
        self._orig_forward = module.__call__

    def __call__(self, x, indices, sorted_indices=False):
        # Run original module
        out = self._orig_forward(x, indices, sorted_indices=sorted_indices)

        # Process experts in chunks
        in_d = x.shape[-1]
        E = self.module.num_experts

        xf = x.reshape(-1, in_d)
        idx = indices.reshape(-1)
        if xf.shape[0] != idx.shape[0]:
            k = idx.shape[0] // xf.shape[0]
            xf = mx.take(xf, mx.arange(idx.shape[0]) // k, axis=0)

        # Process each expert chunk
        for e0 in range(0, E, self.expert_chunk):
            e1 = min(e0 + self.expert_chunk, E)
            # Filter tokens for this expert chunk
            mask = (idx >= e0) & (idx < e1)
            # mx.where with 3 args returns indices where condition is True
            token_indices = mx.where(mask, mx.arange(mask.shape[0]), -1)
            token_indices = token_indices[token_indices >= 0]
            if token_indices.size == 0:
                continue
            xf_chunk = mx.take(xf, token_indices, axis=0)
            idx_chunk = mx.take(idx, token_indices) - e0

            # Sort by expert
            order = mx.argsort(idx_chunk)
            idx_s = idx_chunk[order]
            xf_s = xf_chunk[order]

            counts = mx.sum((idx_s[None, :] == mx.arange(e1 - e0)[:, None]).astype(mx.int32), axis=1)
            offsets = mx.cumsum(counts) - counts
            rank = mx.arange(xf_s.shape[0]) - mx.take(offsets, idx_s)
            n_max = mx.max(counts)

            Xp = mx.zeros((e1 - e0, n_max, in_d))
            Xp = Xp.at[idx_s, rank].add(xf_s)
            h_chunk = Xp.transpose(0, 2, 1) @ Xp  # (chunk_E, in, in)
            self.H_parts.append((e0, e1, h_chunk))

        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", required=True, help="MLX BF16 teacher dir")
    ap.add_argument("--targets", required=True, help="targets.json")
    ap.add_argument("--cache", required=True, help="output Hessian cache dir")
    ap.add_argument("--group-size", type=int, default=1,
                    help="layers captured per forward-pass group")
    ap.add_argument("--expert-chunk", type=int, default=32,
                    help="experts processed per chunk for MoE")
    ap.add_argument("--calib-tokens", type=int, default=50000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--only-layer", type=int, default=None)
    ap.add_argument("--limit-layers", type=int, default=0)
    args = ap.parse_args()

    mx.set_default_device(mx.gpu)

    tgt = json.loads(Path(args.targets).read_text())
    entries = [(t["path"], "dense") for t in tgt["dense"]]
    entries += [(t["path"], "moe") for t in tgt["moe"]]

    groups: dict[int, list[tuple[str, str]]] = {}
    for p, kind in entries:
        groups.setdefault(layer_index(p), []).append((p, kind))
    order = sorted(groups)
    if args.only_layer is not None:
        order = [i for i in order if i == args.only_layer]
    if args.limit_layers:
        order = order[: args.limit_layers]
    print(f"{len(order)} layers to capture, group size {args.group_size}, expert chunk {args.expert_chunk}", flush=True)

    cache_root = Path(args.cache)
    cache_root.mkdir(parents=True, exist_ok=True)

    from mlx_lm.utils import load
    t0 = time.time()
    model_bf, tokenizer = load(args.bf16, trust_remote_code=True)
    model_bf.eval()
    print(f"teacher loaded in {time.time()-t0:.1f}s", flush=True)

    batches = calibration_batches(tokenizer, args.seq_len, args.batch_size,
                                  args.calib_tokens)
    print(f"{len(batches)} calibration batches x {args.batch_size} x {args.seq_len}",
          flush=True)

    def cpath(p: str) -> Path:
        return cache_root / (p.replace(".", "__") + ".npy")

    n_done = 0
    t_run = time.time()
    for gi in range(0, len(order), args.group_size):
        idxs = order[gi : gi + args.group_size]
        paths = [p for i in idxs for p in groups[i]]
        n_moe = sum(1 for _, k in paths if k == "moe")
        print(f"\n[layers {idxs}] {len(paths)} modules ({n_moe} MoE)", flush=True)

        catchers = []
        moe_info_map = {}
        for p, kind in paths:
            mod = get_module(model_bf, p)
            if kind == "dense":
                c = Catcher(mod)
                set_module(model_bf, p, c)
                catchers.append((p, c, mod, None))
            else:
                # Get MoE dimensions
                if hasattr(mod, 'weight'):
                    E, out_d, pw = mod.weight.shape
                    in_d = pw * 8
                else:
                    E = mod.num_experts
                    out_d = mod.output_dims
                    in_d = mod.input_dims
                c = ChunkedSwitchCatcher(mod, expert_chunk=args.expert_chunk)
                set_module(model_bf, p, c)
                catchers.append((p, c, mod, (E, in_d)))
                moe_info_map[p] = (E, in_d)

        t1 = time.time()
        for bi, b in enumerate(batches):
            model_bf(b)
            mx.eval([c.H for _, c, _, _ in catchers if hasattr(c, 'H')])
            mx.eval([h for _, c, _, _ in catchers for h in getattr(c, 'H_parts', [])])
            if (bi + 1) % 25 == 0:
                print(f"  batch {bi+1}/{len(batches)}  ({time.time()-t1:.0f}s)",
                      flush=True)
        t_cap = time.time() - t1

        # Save Hessians
        for p, c, orig, moe_info in catchers:
            if moe_info is None:
                # Dense - save directly
                np.save(cpath(p), np.array(c.H))
            else:
                # MoE - concatenate chunks
                E, in_d = moe_info
                chunks = [h for e0, e1, h in c.H_parts]
                if chunks:
                    H_full = mx.concatenate(chunks, axis=0)
                    np.save(cpath(p), np.array(H_full))
            set_module(model_bf, p, orig)
        mx.clear_cache()
        n_done += len(idxs)
        print(f"  captured in {t_cap:.1f}s -> {cache_root}", flush=True)

    meta = {
        "bf16": str(Path(args.bf16).resolve()),
        "calib_tokens": args.calib_tokens,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "layers": len(order),
        "targets": len(entries),
        "wall_time_s": round(time.time() - t_run, 1),
    }
    (cache_root / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\ncapture done: {n_done} layers, {time.time()-t_run:.1f}s", flush=True)


if __name__ == "__main__":
    main()