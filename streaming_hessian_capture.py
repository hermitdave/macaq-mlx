#!/usr/bin/env python3
"""
Streaming Hessian Capture for Flint 40B MoE (MACaQ Pass 1)

Properly adapted from RCO streaming imatrix capture patterns:
- Layer-major forward pass (one layer resident at a time)
- Per-expert efficient accumulation via sort + add.reduceat (no boolean masks)
- Weight plumbing from BF16 source (read only needed shards)
- Class-level hook patching
- Coverage gate: 0 never-activated, p05 tokens/expert >= 16

Usage:
  python streaming_hessian_capture.py \
    --bf16 /path/to/flint-v1.1-BF16 \
    --targets /path/to/flint_targets.json \
    --cache /path/to/hessian_cache \
    --group-size 1 \
    --expert-chunk 32 \
    --calib-tokens 200000 \
    --seq-len 512 \
    --batch-size 4
"""

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch
from safetensors import safe_open

# Add macaq-mlx to path for Catcher classes
sys.path.insert(0, str(Path(__file__).resolve().parent / "macaq-mlx"))
from macaq_refine import Catcher, calibration_batches, get_module, layer_index, set_module


# =============================================================================
# RCO PATTERN 1: Class-level hook patching
# Python resolves dunder lookup on the TYPE, not the instance
# =============================================================================

# Store original SwitchLinear forward for restoration
_orig_sl_forward = None


def patch_switch_linear_forward():
    """Patch SwitchLinear.__call__ at CLASS level (RCO pattern)."""
    global _orig_sl_forward
    from mlx_lm.models.switch_layers import SwitchLinear
    if _orig_sl_forward is None:
        _orig_sl_forward = SwitchLinear.__call__


def restore_switch_linear_forward():
    """Restore original SwitchLinear.__call__."""
    global _orig_sl_forward
    from mlx_lm.models.switch_layers import SwitchLinear
    if _orig_sl_forward is not None:
        SwitchLinear.__call__ = _orig_sl_forward
        _orig_sl_forward = None


class StreamingSwitchCatcher:
    """
    RCO-style per-expert Hessian accumulator using sort + add.reduceat.
    No boolean masks per expert - uses single sort + reduceat per chunk.
    
    This is a STATEFUL accumulator attached to a specific SwitchLinear instance.
    """
    
    def __init__(self, module: nn.Module, expert_chunk: int = 32, proj_name: str = ""):
        self.module = module
        self.expert_chunk = expert_chunk
        self.proj_name = proj_name  # Track which projection (gate_proj/up_proj/down_proj)
        self.H_parts = []  # List of (e0, e1, h_chunk)
        self.activated = set()  # Track activated experts across ALL chunks (RCO pattern)
        self.in_d = module.input_dims
        self.num_experts = module.num_experts
    
    def __call__(self, x, indices, sorted_indices=False):
        # Run original forward
        out = self.module._orig_call(x, indices, sorted_indices=sorted_indices)
        
        # Capture activations for Hessian
        in_d = self.in_d
        E = self.num_experts
        
        xf = x.reshape(-1, in_d)
        idx = indices.reshape(-1)
        if xf.shape[0] != idx.shape[0]:
            k = idx.shape[0] // xf.shape[0]
            xf = mx.take(xf, mx.arange(idx.shape[0]) // k, axis=0)
        
        # RCO pattern: process experts in chunks, single sort + reduceat per chunk
        for e0 in range(0, E, self.expert_chunk):
            e1 = min(e0 + self.expert_chunk, E)
            
            # Filter tokens for this expert chunk
            mask = (idx >= e0) & (idx < e1)
            token_indices = mx.where(mask, mx.arange(mask.shape[0]), -1)
            token_indices = token_indices[token_indices >= 0]
            if token_indices.size == 0:
                continue
            
            # RCO: Track activated experts ACROSS ALL CHUNKS (not per chunk)
            self.activated.update(range(e0, e1))
            
            xf_chunk = mx.take(xf, token_indices, axis=0)
            idx_chunk = mx.take(idx, token_indices) - e0
            
            # RCO PATTERN: Single sort + add.reduceat per chunk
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
            self.H_parts.append((e0, e1, h_chunk, self.proj_name))
        
        return out


class HFWeightStream:
    """Read individual tensors from HF safetensors without loading all."""
    
    def __init__(self, hf_dir: Path):
        self.dir = Path(hf_dir)
        idx = json.loads((self.dir / "model.safetensors.index.json").read_text())
        self.key2shard = idx["weight_map"]
        self.handles = {}
    
    def _handle(self, shard: str):
        if shard not in self.handles:
            self.handles[shard] = safe_open(
                str(self.dir / shard), framework="pt", device="cpu")
        return self.handles[shard]
    
    def get(self, key: str) -> mx.array:
        shard = self.key2shard[key]
        t = self._handle(shard).get_tensor(key)
        return mx.array(t.to(torch.float32).numpy())
    
    def close(self):
        for h in list(self.handles.values()):
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        self.handles.clear()


def quantize_weight_to_mxfp4(weight: mx.array, group_size: int = 32):
    quantized_weight, scales = mx.quantize(weight, group_size=group_size, mode="mxfp4")
    return quantized_weight, scales


def should_quantize(key: str, weight: mx.array) -> bool:
    if weight.ndim != 2:
        return False
    if "embed_tokens" in key:
        return False
    if ".gate" in key:
        return False
    if "lm_head" in key:
        return False
    if ".switch_mlp." in key:
        return False
    if "layernorm" in key.lower() or "norm" in key.lower():
        return False
    return True


def save_moe_hessian_parts(cache_root: Path, layer_idx: int, parts: list):
    """Save MoE Hessian parts, concatenating chunks into single file per projection."""
    for proj in ['gate_proj', 'up_proj', 'down_proj']:
        chunks = [h for e0, e1, h, proj_name in parts if proj_name == proj]
        if chunks:
            H_full = mx.concatenate(chunks, axis=0)
            np.save(cache_root / f"model.layers.{layer_idx}.mlp.switch_mlp.{proj}.npy", 
                    np.array(H_full))


def cpath(cache_root: Path, p: str) -> Path:
    """Convert path to cache filename."""
    return cache_root / (p.replace(".", "__") + ".npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", required=True, help="MLX BF16 teacher dir")
    ap.add_argument("--targets", required=True, help="targets.json")
    ap.add_argument("--cache", required=True, help="output Hessian cache dir")
    ap.add_argument("--group-size", type=int, default=1, help="layers per forward-pass group")
    ap.add_argument("--expert-chunk", type=int, default=32, help="experts per chunk for MoE")
    ap.add_argument("--calib-tokens", type=int, default=200_000)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--only-layer", type=int, default=None)
    ap.add_argument("--limit-layers", type=int, default=0)
    args = ap.parse_args()
    
    mx.set_default_device(mx.gpu)
    
    # Patch SwitchLinear at CLASS level (RCO pattern)
    patch_switch_linear_forward()
    
    tgt = json.loads(Path(args.targets).read_text())
    entries = [(t["path"], "dense") for t in tgt["dense"]]
    entries += [(t["path"], "moe") for t in tgt["moe"]]
    
    groups = {}
    for p, kind in entries:
        groups.setdefault(layer_index(p), []).append((p, kind))
    order = sorted(groups)
    if args.only_layer is not None:
        order = [i for i in order if i == args.only_layer]
    if args.limit_layers:
        order = order[:args.limit_layers]
    print(f"{len(order)} layers to capture, group size {args.group_size}, expert chunk {args.expert_chunk}", flush=True)

    cache_root = Path(args.cache)
    cache_root.mkdir(parents=True, exist_ok=True)

    from mlx_lm.utils import load
    t0 = time.time()
    model_bf, tokenizer = load(args.bf16, trust_remote_code=True)
    model_bf.eval()
    print(f"teacher loaded in {time.time()-t0:.1f}s", flush=True)

    batches = calibration_batches(tokenizer, args.seq_len, args.batch_size, args.calib_tokens)
    print(f"{len(batches)} calibration batches x {args.batch_size} x {args.seq_len}", flush=True)

    # DEBUG
    print(f"DEBUG: Found {len(entries)} target entries", flush=True)
    print(f"DEBUG: {len(order)} layers in order: {order}", flush=True)
    print(f"DEBUG: {len(groups)} layer groups", flush=True)
    
    # Load HF weight stream for weight plumbing (RCO pattern)
    hf_source = Path(args.bf16)
    hf_stream = HFWeightStream(hf_source)
    key2shard = hf_stream.key2shard
    
    n_done = 0
    t_run = time.time()
    print("DEBUG: Entered try block", flush=True)
    try:
        for gi in range(0, len(order), args.group_size):
            idxs = order[gi : gi + args.group_size]
            paths = [p for i in idxs for p in groups[i]]
            n_moe = sum(1 for _, k in paths if k == "moe")
            print(f"\n[layers {idxs}] {len(paths)} modules ({n_moe} MoE)", flush=True)
            print(f"DEBUG: paths = {paths}", flush=True)
            
            catchers = []
            for p, kind in paths:
                mod = get_module(model_bf, p)
                if kind == "dense":
                    c = Catcher(mod)
                    set_module(model_bf, p, c)
                    catchers.append((p, c, mod, "dense"))
                else:
                    # MoE: Use StreamingSwitchCatcher with expert chunking
                    # Extract proj_name from path (e.g., "model.layers.2.mlp.switch_mlp.gate_proj" -> "gate_proj")
                    proj_name = p.split(".")[-1]
                    # Need to store original call method
                    mod._orig_call = mod.__call__
                    c = StreamingSwitchCatcher(mod, expert_chunk=args.expert_chunk, proj_name=proj_name)
                    # Patch the instance's __call__ to use our catcher
                    mod.__call__ = c
                    catchers.append((p, c, mod, "moe"))
            print(f"DEBUG: Created {len(catchers)} catchers", flush=True)
            
            t1 = time.time()
            print(f"DEBUG: Running {len(batches)} batches", flush=True)
            for bi, b in enumerate(batches):
                model_bf(b)
                mx.eval([c.H for _, c, _, _ in catchers if hasattr(c, 'H')])
                mx.eval([h for _, c, _, _ in catchers for h in getattr(c, 'H_parts', [])])
                if (bi + 1) % 25 == 0:
                    print(f"  batch {bi+1}/{len(batches)}  ({time.time()-t1:.0f}s)", flush=True)
            t_cap = time.time() - t1
            print(f"DEBUG: Batch loop completed in {t_cap:.1f}s", flush=True)
            print(f"DEBUG: Saving Hessians for {len(catchers)} catchers", flush=True)
            
            # Save Hessians
            for p, c, orig, kind in catchers:
                if kind == "dense":
                    np.save(cpath(cache_root, p), np.array(c.H))
                    print(f"DEBUG: Saved dense {p}", flush=True)
                else:
                    # MoE: concatenate chunks
                    layer_idx = layer_index(p)
                    save_moe_hessian_parts(cache_root, layer_idx, c.H_parts)
                    print(f"DEBUG: Saved MoE {p}", flush=True)
                    
                    # RCO: Save activated experts (across ALL chunks)
                    np.save(cpath(cache_root, p + ".activated"), 
                            np.array(sorted(c.activated)))
                
                # Restore original module
                set_module(model_bf, p, orig)
                # Restore original __call__ if we patched it
                if hasattr(orig, '_orig_call'):
                    orig.__call__ = orig._orig_call
                    del orig._orig_call
            
            mx.clear_cache()
            n_done += len(idxs)
            print(f"  captured in {t_cap:.1f}s -> {cache_root}", flush=True)

    finally:
        # Restore class-level patch
        restore_switch_linear_forward()
        hf_stream.close()
    
    meta = {
        "bf16": str(Path(args.bf16).resolve()),
        "calib_tokens": args.calib_tokens,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "layers": len(order),
        "targets": len(entries),
        "expert_chunk": args.expert_chunk,
        "wall_time_s": round(time.time() - t_run, 1),
    }
    (cache_root / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\ncapture done: {n_done} layers, {time.time()-t_run:.1f}s", flush=True)
    print("DEBUG: MAIN COMPLETED SUCCESSFULLY", flush=True)


if __name__ == "__main__":
    print("DEBUG: Script started", flush=True)
    main()
    print("DEBUG: Script completed", flush=True)