#!/usr/bin/env python3
"""MACaQ streamed Pass 2 for Qwen4-35B-A3B (qwen4_exp MXFP4 student).

Companion to macaq_refine_stream.py (LFM/HF-source shaped). Differences here:

- Student is a stock `mlx_lm convert --q-mode mxfp4` checkpoint (text layout,
  PR2140-lineage mlx-lm): experts are `mlp.switch_mlp.{gate,up,down}_proj`
  QuantizedSwitchLinear modules; PLE tables are QuantizedEmbedding (RTN, not
  refined) and there is no MTP/vision in the text checkpoint.
- Teacher is the local MLX-layout BF16 dir: keys are
  `model.language_model.layers.N...`, routed experts are one stacked BF16
  tensor per projection with gate+up fused as
  `mlp.experts.gate_up_proj` [E, 2*out, in] (gate rows first, then up rows).
  Student gate_proj/up_proj therefore map to row slices of that tensor.
- Objectives: `mse` (default; no Hessian cache, plain weight-MSE screen+flip,
  switch experts refined via the dense MSE flip on flattened (E*out, in)
  rows -- rows are independent so this is exact) or `hessian` (cache from
  macaq_capture.py, same cpath convention as macaq_refine_stream.py).

Only the student is resident (~28 GB packed); teacher tensors are read on
demand from the BF16 safetensors index, one module at a time.

Usage (MSE smoke, one layer):
  python macaq_refine_stream_qwen4.py --model <MXFP4-RTN> \
      --bf16-source <BF16-dir> --output <out> --objective mse \
      --only-layer 0 --flips 256 --expert-chunk 8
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
from mlx.utils import tree_flatten
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from macaq_refine import (  # noqa: E402
    flip_refine,
    flip_refine_diag,
    flip_refine_mse,
    hessian_objective,
    layer_index,
    pack_mxfp4,
    refine_switch_linear,
    screen_exponents,
    screen_exponents_mse,
    unpack_mxfp4,
    weight_mse,
    weight_mse_diag,
)

try:
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear
except ImportError:
    from mlx_lm.layers.moe import QuantizedSwitchLinear
from mlx_lm.utils import load, load_config, save


class BF16Source:
    """Read individual tensors from the MLX-layout BF16 dir by key."""

    def __init__(self, bf16_dir: Path):
        self.dir = Path(bf16_dir)
        idx = json.loads((self.dir / "model.safetensors.index.json").read_text())
        self.key2shard = idx["weight_map"]
        self.handles = {}

    def _handle(self, shard: str):
        if shard not in self.handles:
            self.handles[shard] = safe_open(
                str(self.dir / shard), framework="pt", device="cpu")
        return self.handles[shard]

    def get(self, key: str) -> mx.array:
        if key not in self.key2shard:
            raise KeyError(f"teacher key not found: {key}")
        t = self._handle(self.key2shard[key]).get_tensor(key)
        return mx.array(t.to(torch.float32).numpy())

    def close(self):
        for h in list(self.handles.values()):
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        self.handles.clear()


def source_for(path: str):
    """Student module path -> (teacher key, slice) where slice is
    None | 'gate' | 'up' into the fused experts.gate_up_proj tensor."""
    if ".mlp.switch_mlp." in path:
        base, proj = path.split(".mlp.switch_mlp.")
        assert base.startswith("model."), base
        src_base = "model.language_model." + base[len("model."):] + ".mlp.experts"
        if proj == "down_proj":
            return src_base + ".down_proj", None
        if proj == "gate_proj":
            return src_base + ".gate_up_proj", "gate"
        if proj == "up_proj":
            return src_base + ".gate_up_proj", "up"
        raise ValueError(f"unknown switch projection: {path}")
    if path.startswith("model."):
        return "model.language_model." + path[len("model."):] + ".weight", None
    raise ValueError(f"no teacher mapping for module path: {path}")


def fetch_teacher(stream: BF16Source, path: str, out_d: int) -> mx.array:
    # Hyper-connection down-projection: the MLX module fuses
    # input_mix_weight_down [256, in] with block_inject_weight [4, in]
    # into one [260, in] linear (verified numerically vs the RTN student).
    if path.endswith("hyper_connection.input_mix_weight_down"):
        parent = path.rsplit(".", 1)[0]
        assert parent.startswith("model."), parent
        src_parent = "model.language_model." + parent[len("model."):]
        W = mx.concatenate([
            stream.get(src_parent + ".input_mix_weight_down.weight"),
            stream.get(src_parent + ".block_inject_weight.weight"),
        ], axis=0)
        assert W.shape[0] == out_d, (path, W.shape, out_d)
        return W
    key, sl = source_for(path)
    W = stream.get(key)
    if sl == "gate":
        W = W[:, :out_d, :]
    elif sl == "up":
        W = W[:, out_d:, :]
    return W


def refine_switch_linear_mse(q_mod, w_bf, n_flips, screen_offsets, chunk):
    """MSE screen+flip for one QuantizedSwitchLinear.

    Rows are independent under weight MSE, so per-expert greedy sweeps are
    run on the flattened (E*out, in) matrix with the dense MSE flip --
    identical per-row updates to looping flip_refine_mse per expert.
    """
    E, out_d, pw = q_mod.weight.shape
    in_d = pw * 8
    sidx, log2s = unpack_mxfp4(q_mod.weight, q_mod.scales)
    mx.eval(sidx, log2s)
    before = weight_mse(w_bf, sidx, log2s)

    sidx_parts, log2s_parts, sweeps_max = [], [], 0
    for e0 in range(0, E, chunk):
        e1 = min(e0 + chunk, E)
        sidx_c, log2s_c = screen_exponents_mse(
            w_bf[e0:e1], sidx[e0:e1], log2s[e0:e1], offsets=screen_offsets)
        C = e1 - e0
        sidx_f, sweeps = flip_refine_mse(
            sidx_c.reshape(C * out_d, in_d), log2s_c.reshape(C * out_d, -1),
            w_bf[e0:e1].reshape(C * out_d, in_d), n_flips)
        sweeps_max = max(sweeps_max, sweeps)
        sidx_parts.append(sidx_f.reshape(C, out_d, in_d))
        log2s_parts.append(log2s_c)
    sidx = mx.concatenate(sidx_parts, axis=0)
    log2s = mx.concatenate(log2s_parts, axis=0)
    mx.eval(sidx, log2s)

    after = weight_mse(w_bf, sidx, log2s)
    packed, scales = pack_mxfp4(sidx, log2s)
    q_mod.weight = packed
    q_mod.scales = scales
    mx.eval(q_mod.weight, q_mod.scales)
    return before, after, sweeps_max


def refine_switch_linear_diag(q_mod, w_bf, Hd, ridge, n_flips, screen_offsets, chunk):
    """Diagonal-Hessian screen+flip for one QuantizedSwitchLinear.

    Hd is the shared per-input-channel activation diagonal (fused imatrix:
    one diagonal per projection, shared across experts).
    """
    E, out_d, pw = q_mod.weight.shape
    in_d = pw * 8
    Hd_r = Hd + ridge * mx.mean(Hd)
    sidx, log2s = unpack_mxfp4(q_mod.weight, q_mod.scales)
    mx.eval(sidx, log2s)
    before = weight_mse_diag(w_bf, sidx, log2s, Hd_r)

    sidx_parts, log2s_parts, sweeps_max = [], [], 0
    for e0 in range(0, E, chunk):
        e1 = min(e0 + chunk, E)
        C = e1 - e0
        s_c, l_c = screen_exponents(
            w_bf[e0:e1].reshape(C * out_d, in_d), sidx[e0:e1].reshape(C * out_d, in_d),
            log2s[e0:e1].reshape(C * out_d, -1), Hd_r, offsets=screen_offsets)
        s_c, sweeps = flip_refine_diag(
            s_c, l_c, w_bf[e0:e1].reshape(C * out_d, in_d), Hd_r, n_flips)
        sweeps_max = max(sweeps_max, sweeps)
        sidx_parts.append(s_c.reshape(C, out_d, in_d))
        log2s_parts.append(l_c.reshape(C, out_d, -1))
    sidx = mx.concatenate(sidx_parts, axis=0)
    log2s = mx.concatenate(log2s_parts, axis=0)
    mx.eval(sidx, log2s)

    after = weight_mse_diag(w_bf, sidx, log2s, Hd_r)
    packed, scales = pack_mxfp4(sidx, log2s)
    q_mod.weight = packed
    q_mod.scales = scales
    mx.eval(q_mod.weight, q_mod.scales)
    return before, after, sweeps_max


class ImatrixDiag:
    """Per-tensor activation diagonals from an RCO fused imatrix npz.

    Keys are HF names with `.in_sum2` / `.counts` suffixes; the diagonal is
    in_sum2/counts per input channel, mean-normalized.
    """

    def __init__(self, path: Path):
        self.z = np.load(path)
        self.keys = set(self.z.files)
        self.misses = []

    def diag_for(self, hf_base: str, in_d: int) -> mx.array:
        ks, kc = hf_base + ".in_sum2", hf_base + ".counts"
        if ks not in self.keys or kc not in self.keys:
            self.misses.append(hf_base)
            return mx.ones((in_d,))
        s = self.z[ks].astype(np.float64)
        c = self.z[kc].astype(np.float64)
        d = s / np.maximum(c, 1.0)
        d[~np.isfinite(d)] = 0.0
        if d.shape != (in_d,) or float(d.mean()) <= 0:
            self.misses.append(hf_base + " (bad shape/mean)")
            return mx.ones((in_d,))
        d = d / d.mean()
        return mx.array(d.astype(np.float32))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="MLX mxfp4 (qwen4_exp) student")
    ap.add_argument("--bf16-source", required=True, help="MLX-layout BF16 teacher dir")
    ap.add_argument("--output", required=True)
    ap.add_argument("--objective", choices=["mse", "hessian", "imatrix"], default="mse")
    ap.add_argument("--cache", default=None, help="Hessian cache (hessian objective)")
    ap.add_argument("--imatrix", default=None, help="Fused imatrix npz (imatrix objective)")
    ap.add_argument("--group-size", type=int, default=1)
    ap.add_argument("--flips", type=int, default=256)
    ap.add_argument("--ridge", type=float, default=1.0)
    ap.add_argument("--expert-chunk", type=int, default=8)
    ap.add_argument("--screen-offsets", default="-1,0,1")
    ap.add_argument("--limit-layers", type=int, default=0)
    ap.add_argument("--only-layer", type=int, default=None)
    args = ap.parse_args()

    if args.objective == "hessian" and not args.cache:
        ap.error("--cache is required for --objective hessian")
    if args.objective == "imatrix" and not args.imatrix:
        ap.error("--imatrix is required for --objective imatrix")

    screen_offsets = tuple(int(x) for x in args.screen_offsets.split(","))
    mx.set_default_device(mx.gpu)

    stream = BF16Source(Path(args.bf16_source))
    imatrix = ImatrixDiag(Path(args.imatrix)) if args.objective == "imatrix" else None

    def hf_base_for(path: str) -> str:
        key, _sl = source_for(path)
        return key[: -len(".weight")] if key.endswith(".weight") else key

    t0 = time.time()
    model_q, tokenizer = load(
        args.model, trust_remote_code=True,
        tokenizer_config={"trust_remote_code": True})
    print(f"student loaded in {time.time()-t0:.1f}s", flush=True)

    leaves = tree_flatten(model_q.leaf_modules(), is_leaf=nn.Module.is_module)
    seen = set()
    dense_targets, moe_targets = [], []
    for k, m in leaves:
        if id(m) in seen:
            continue
        seen.add(id(m))
        if isinstance(m, nn.QuantizedLinear) and getattr(m, "mode", "") == "mxfp4" \
                and getattr(m, "group_size", 32) == 32:
            # lm_head is tied to embed_tokens (QuantizedEmbedding, RTN):
            # refining it separately would untie the pair on save/load.
            if k == "lm_head":
                continue
            dense_targets.append((k, m))
        elif isinstance(m, QuantizedSwitchLinear):
            moe_targets.append((k, m))
    print(f"{len(dense_targets)} dense targets, {len(moe_targets)} MoE switch targets",
          flush=True)
    if not dense_targets and not moe_targets:
        raise RuntimeError("no quantized layers found in --model")

    groups: dict[int, list[tuple[str, str]]] = {}
    for k, _ in dense_targets:
        groups.setdefault(layer_index(k), []).append((k, "dense"))
    for k, _ in moe_targets:
        groups.setdefault(layer_index(k), []).append((k, "moe"))
    order = sorted(groups)
    if args.only_layer is not None:
        order = [i for i in order if i == args.only_layer]
    if args.limit_layers:
        order = order[: args.limit_layers]
    print(f"{len(order)} transformer layers, group size {args.group_size}, "
          f"objective={args.objective}", flush=True)

    cache_root = Path(args.cache) if args.cache else None

    def cpath(p: str) -> Path:
        return cache_root / (p.replace(".", "__") + ".npy")

    def get_module(p: str):
        cur = model_q
        for part in p.split("."):
            cur = cur[int(part)] if isinstance(cur, (list, tuple)) else getattr(cur, part)
        return cur

    total_before = total_after = 0.0
    n_done = 0
    sweep_stats = []
    t_run = time.time()
    try:
        for gi in range(0, len(order), args.group_size):
            idxs = order[gi: gi + args.group_size]
            paths = [p for i in idxs for p in groups[i]]
            n_moe = sum(1 for _, k in paths if k == "moe")
            print(f"\n[layers {idxs}] {len(paths)} modules ({n_moe} MoE)", flush=True)

            for p, kind in paths:
                q = get_module(p)
                out_d = q.weight.shape[-2] if kind == "moe" else q.weight.shape[0]
                t_w = time.time()
                W = fetch_teacher(stream, p, out_d)
                mx.eval(W)
                exp_shape = (q.weight.shape[0], q.weight.shape[1] * 8) \
                    if kind == "dense" else \
                    (q.weight.shape[0], q.weight.shape[1], q.weight.shape[2] * 8)
                assert W.shape == exp_shape, (p, W.shape, exp_shape)
                print(f"  {p}: W {W.shape} loaded in {time.time()-t_w:.1f}s", flush=True)

                # Mapping sanity (all objectives): correct teacher slice gives
                # MXFP4-RTN-scale relative error (~0.13); wrong slice ~1.4.
                _s0, _l0 = unpack_mxfp4(q.weight, q.scales)
                mx.eval(_s0, _l0)
                rms = float(mx.sqrt(mx.mean(W * W)))
                rel_before = float(mx.sqrt(mx.mean((W - mx.dequantize(q.weight, q.scales, group_size=32, mode="mxfp4")) ** 2))) / rms if rms > 0 else float("nan")
                del _s0, _l0

                if args.objective == "hessian":
                    H = mx.array(np.load(cpath(p)))
                    mx.eval(H)
                    if kind == "dense":
                        sidx, log2s = unpack_mxfp4(q.weight, q.scales)
                        Hr = H + args.ridge * mx.mean(mx.diagonal(H)) * mx.eye(H.shape[0])
                        before = hessian_objective(W, sidx, log2s, Hr)
                        sidx, log2s = screen_exponents(
                            W, sidx, log2s, mx.diagonal(Hr), offsets=screen_offsets)
                        sidx, sweeps = flip_refine(sidx, log2s, W, Hr, args.flips)
                        after = hessian_objective(W, sidx, log2s, Hr)
                        packed, scales = pack_mxfp4(sidx, log2s)
                        q.weight, q.scales = packed, scales
                        mx.eval(q.weight, q.scales)
                    else:
                        before, after, sweeps = refine_switch_linear(
                            q, W, H, args.ridge, args.flips, screen_offsets,
                            args.expert_chunk)
                    del H
                elif args.objective == "imatrix":
                    Hd = imatrix.diag_for(hf_base_for(p), W.shape[-1])
                    Hd_r = Hd + args.ridge * mx.mean(Hd)
                    if kind == "dense":
                        sidx, log2s = unpack_mxfp4(q.weight, q.scales)
                        before = weight_mse_diag(W, sidx, log2s, Hd_r)
                        sidx, log2s = screen_exponents(
                            W, sidx, log2s, Hd_r, offsets=screen_offsets)
                        sidx, sweeps = flip_refine_diag(
                            sidx, log2s, W, Hd_r, args.flips)
                        after = weight_mse_diag(W, sidx, log2s, Hd_r)
                        packed, scales = pack_mxfp4(sidx, log2s)
                        q.weight, q.scales = packed, scales
                        mx.eval(q.weight, q.scales)
                    else:
                        before, after, sweeps = refine_switch_linear_diag(
                            q, W, Hd, args.ridge, args.flips, screen_offsets,
                            args.expert_chunk)
                else:
                    if kind == "dense":
                        sidx, log2s = unpack_mxfp4(q.weight, q.scales)
                        before = weight_mse(W, sidx, log2s)
                        sidx, log2s = screen_exponents_mse(
                            W, sidx, log2s, offsets=screen_offsets)
                        sidx, sweeps = flip_refine_mse(sidx, log2s, W, args.flips)
                        after = weight_mse(W, sidx, log2s)
                        packed, scales = pack_mxfp4(sidx, log2s)
                        q.weight, q.scales = packed, scales
                        mx.eval(q.weight, q.scales)
                    else:
                        before, after, sweeps = refine_switch_linear_mse(
                            q, W, args.flips, screen_offsets, args.expert_chunk)

                total_before += before
                total_after += after
                n_done += 1
                sweep_stats.append(sweeps)
                print(f"  {p:52s} {before:.4e} -> {after:.4e} "
                      f"({100 * (1 - after / before):5.1f}%)  sweeps {sweeps}  "
                      f"relRMSE_before {rel_before:.3f}", flush=True)
                del W
                mx.clear_cache()
    finally:
        stream.close()

    if imatrix is not None:
        print(f"imatrix misses: {len(imatrix.misses)} {imatrix.misses[:10]}", flush=True)
    _obj_name = {"mse": "MSE", "hessian": "Hessian", "imatrix": "DiagHessian"}[args.objective]
    print(f"\ntotal {_obj_name} objective: "
          f"{total_before:.6e} -> {total_after:.6e} "
          f"({100 * (1 - total_after / total_before):.1f}% reduction) over {n_done} layers",
          flush=True)
    print(f"flip sweeps: mean {np.mean(sweep_stats) if sweep_stats else 0:.1f}", flush=True)
    print(f"refine wall time: {time.time() - t_run:.1f}s", flush=True)

    print(f"\nsaving to {args.output}", flush=True)
    save(args.output, args.model, model_q, tokenizer, load_config(Path(args.model)))
    print("done", flush=True)


if __name__ == "__main__":
    main()
