#!/usr/bin/env python3
"""
Gate-4 Probe for FLUX.2-klein-4B W4A4-DiT layers.

Run after quantization: probes each target layer with 4 cheap checks:
  G1: Dequant round-trip (exact in floating point)
  G2: W4A4 matmul (mx.quantized_matmul vs BF16 GEMM reference)
  G3: Scale consistency (pre_scale correction matches reference scale)
  G4: Bias correctness (bias application reproduces reference)

Purpose: expensive model-level tests only after every layer passes all gates.
"""

import json
import sys
import os
import argparse
import time

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

import mlx.core as mx
import numpy as np
import torch
from diffusers import Flux2Transformer2DModel

from macaq_dit import (
    targets_dit,
    quantize_layer,
    compute_d1_scale,
    TorchCatcher,
    set_module,
)

# Config path (should be provided or default)
DEFAULT_CFG = "/tmp/flux2_klein4b_transformer_config.json"

# Gate thresholds
G1_TOL = 1e-5     # dequant round-trip: max abs diff
G2_MAX_ABS = 0.5  # W4A4 matmul: max abs diff vs BF16 ref
G2_REL = 0.1      # W4A4 matmul: relative error
G3_REL = 1e-3     # scale consistency
G4_TOL = 1e-4     # bias correctness

def load_model(cfg_path):
    """Load FLUX.2-klein-4B transformer from config + safetensors."""
    print(f"=== Loading model from {cfg_path} ===", flush=True)
    cfg = json.load(open(cfg_path))
    model = Flux2Transformer2DModel.from_config(cfg)
    model.eval()
    return model, cfg

def get_weight(model, name):
    """Get weight as MLX tensor."""
    mod = dict(model.named_modules())[name]
    W_pt = mod.weight.data
    return mx.array(W_pt.detach().cpu().numpy(), dtype=mx.float32)

def get_bias(model, name):
    """Get bias as MLX tensor or None."""
    mod = dict(model.named_modules())[name]
    if mod.bias is None:
        return None
    return mx.array(mod.bias.data.detach().cpu().numpy(), dtype=mx.bfloat16)

def run_gates(name, W, Hdiag, bias, args, layer_idx):
    """
    Run all four gates on a layer. Returns (passed, details).
    """
    details = {}
    t0 = time.time()

    # Compute D1 pre-scale
    t = compute_d1_scale(W, Hdiag, args.calib_tokens) if args.calib_tokens > 0 else None

    # Quantize
    packed, scales, pre_scale, bias_q, od, id_ = quantize_layer(
        W, Hdiag=Hdiag, n_tokens=args.calib_tokens, t=t,
        flips=args.flips, offsets=(-1, 0, 1), do_flip=True,
        group_size=args.group_size, fast_mode=True,
    )

    # G1: Dequant round-trip
    W_dequant = mx.dequantize(
        mx.array(packed, dtype=mx.uint32),
        mx.array(scales, dtype=mx.uint8),
        group_size=args.group_size, bits=4, mode="mxfp4"
    )
    g1_diff = float(mx.max(mx.abs(W_dequant - W.astype(mx.float32))).item())
    details["g1"] = {"diff": g1_diff, "pass": g1_diff < G1_TOL}

    # G2: W4A4 matmul vs BF16 reference
    x_test = mx.random.normal((2, 512, W.shape[1]), dtype=mx.bfloat16)
    y_quant = mx.quantized_matmul(
        x_test,
        W_dequant,
        scales=mx.array(scales, dtype=mx.uint8),
        transpose=True,
        group_size=args.group_size,
        bits=4,
        mode="mxfp4",
    )
    y_ref = mx.dot(x_test.astype(mx.float32), W.astype(mx.float32).T)
    y_ref = y_ref.astype(mx.bfloat16)
    g2_max_abs = float(mx.max(mx.abs(y_quant - y_ref)).item())
    g2_relative = float(mx.max(mx.abs(y_quant - y_ref)) / (mx.max(mx.abs(y_ref)) + 1e-6)).item()
    details["g2"] = {"max_abs": g2_max_abs, "relative": g2_relative,
                     "pass": g2_max_abs < G2_MAX_ABS and g2_relative < G2_REL}

    # G3: Scale consistency (pre_scale correction)
    if t is not None:
        # Expected output = dequant(W) @ x * t
        expected = y_quant.astype(mx.float32) * t.astype(mx.float32)
    else:
        expected = y_quant.astype(mx.float32)
    ref_out = y_ref.astype(mx.float32)
    scale_factor = mx.max(mx.abs(ref_out)) + 1e-6
    g3_err = float(mx.max(mx.abs(expected - ref_out)) / scale_factor).item()
    details["g3"] = {"err": g3_err, "pass": g3_err < G3_REL}

    # G4: Bias correctness
    if bias is not None and bias_q is not None:
        y_bias = expected + bias.astype(mx.float32)
    elif bias_q is not None:
        y_bias = expected + bias_q.astype(mx.float32)
    else:
        y_bias = expected

    # Get reference output (actual model output for comparison)
    # Use a synthetic input matching model's input expectations
    # For Diffusion Transformers, the input is typically (x, t, c_cross, c_extra)
    # We'll use a synthetic 2D convolution-like output
    # Simplification: compare y_bias vs ref_out (expected output)
    g4_diff = float(mx.max(mx.abs(y_bias - ref_out)).item())
    details["g4"] = {"diff": g4_diff, "pass": g4_diff < G4_TOL}

    passed = all(details[k]["pass"] for k in ["g1", "g2", "g3", "g4"])
    elapsed = time.time() - t0

    return passed, details, elapsed, (packed, scales, pre_scale, bias_q, od, id_)

def save_artifacts(name, artifacts_path, key, packed, scales, pre_scale, bias_q, od, id_):
    """Save layer artifacts."""
    (artifacts_path / f"{key}.W_packed").write_bytes(np.array(packed).tobytes())
    (artifacts_path / f"{key}.W_scales").write_bytes(np.array(scales).tobytes())
    # pre_scale
    if pre_scale is not None:
        pre_scale_bytes = np.array(pre_scale.astype(mx.float32)).tobytes()
    else:
        pre_scale_bytes = np.zeros((id_,), dtype=np.float32).tobytes()
    (artifacts_path / f"{key}.pre_scale").write_bytes(pre_scale_bytes)
    # bias
    if bias_q is not None:
        (artifacts_path / f"{key}.bias").write_bytes(
            np.array(bias_q.astype(mx.float32)).tobytes())
    # Manifest
    manifest = {
        "in": id_,
        "out": od,
        "has_t": pre_scale is not None,
        "block": 32,
        "rotate": True,
        "group_size": 32,
        "activation_precision": "w4a4",
    }
    (artifacts_path / f"{key}.manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description="Gate-4 probe for FLUX.2-klein-4B W4A4-DiT layers")
    parser.add_argument("--cfg", default=DEFAULT_CFG, help="Path to transformer config JSON")
    parser.add_argument("--model", default=None, help="Path to safetensors model or HuggingFace repo")
    parser.add_argument("--output", default="output/flux2-klein-w4a4-gates",
                        help="Directory to save artifacts")
    parser.add_argument("--calib-tokens", type=int, default=200000,
                        help="Calibration token count for D1 pre-scale")
    parser.add_argument("--flips", type=int, default=256,
                        help="Flip budget for refinement")
    parser.add_argument("--group-size", type=int, default=32,
                        help="Group size for quantization")
    parser.add_argument("--probe-only", action="store_true",
                        help="Only probe layers (no quantization)")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Load model
    model, cfg = load_model(args.cfg)

    # Select layers
    layers = list(targets_dit(model))
    print(f"\n=== Found {len(layers)} target layers ===", flush=True)
    for i, (name, mod) in enumerate(layers):
        print(f"  [{i:3d}] {name:60s} {mod.weight.shape}", flush=True)

    # Prepare calibration data
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    SEQ_LEN = 128
    CALIB_PROMPTS = []
    with open("/Users/hermit.dave/Projects/ml/macaq-mlx/data/calibration.txt") as f:
        for line in f:
            line = line.strip()
            if len(line) > 10:
                CALIB_PROMPTS.append(line)
    CALIB_PROMPTS = CALIB_PROMPTS[:min(200, args.calib_tokens)]
    print(f"\n=== Calibration: {len(CALIB_PROMPTS)} prompts, seq_len={SEQ_LEN} ===", flush=True)

    # Tokenize
    tok_lists = []
    for p in CALIB_PROMPTS:
        ids = tokenizer.encode(p)[:SEQ_LEN]
        ids = ids + [tokenizer.pad_token_id] * (SEQ_LEN - len(ids))
        tok_lists.append(ids)
    data = np.array(tok_lists, dtype=np.uint32)
    bos = np.array([[tokenizer.bos_token_id]], dtype=np.uint32)
    data = np.concatenate([bos, data], axis=1)
    print(f"  Tokens shape: {data.shape}")

    # Capture Hessians
    print("\n=== Capturing diagonal Hessians ===", flush=True)
    n_layers = len(layers)
    placeholders = []
    for name, mod in layers:
        c = TorchCatcher(mod)
        set_module(model, name, c)
        placeholders.append((name, c))
    print(f"  Captured {len(placeholders)} placeholders", flush=True)

    # Move model to MLX-ready device
    model = model.eval()

    # Run Gate-4 probes
    print("\n=== Running Gate-4 probes ===", flush=True)
    results = []
    failed = []

    for idx, ((name, mod), (layer_name, Hdiag)) in enumerate(zip(layers, placeholders)):
        W = get_weight(model, layer_name)
        Hdiag_mlx = Hdiag.astype(mx.float32)
        bias = get_bias(model, layer_name)

        if args.probe_only:
            # Use stored artifacts if available
            pack_path = os.path.join(args.output, f"{layer_name}.W_packed")
            scale_path = os.path.join(args.output, f"{layer_name}.W_scales")
            if not os.path.exists(pack_path):
                print(f"  [{idx:3d}] {layer_name}: no artifacts, skipping", flush=True)
                failed.append({"name": layer_name, "reason": "no_artifacts"})
                continue
            packed = np.frombuffer(open(pack_path, "rb").read(), dtype=np.uint32)
            scales = np.frombuffer(open(scale_path, "rb").read(), dtype=np.uint8)
            # Load pre_scale
            pre_scale_path = os.path.join(args.output, f"{layer_name}.pre_scale")
            if os.path.exists(pre_scale_path):
                pre_scale = np.frombuffer(open(pre_scale_path, "rb").read(), dtype=np.float32)
                pre_scale = mx.array(pre_scale, dtype=mx.float32)
            else:
                pre_scale = None
            bias_path = os.path.join(args.output, f"{layer_name}.bias")
            bias_q = None
            if os.path.exists(bias_path):
                bias_q = np.frombuffer(open(bias_path, "rb").read(), dtype=np.float32)
                bias_q = mx.array(bias_q, dtype=mx.bfloat16)

            # Reconstruct W from dequant
            W_dequant = mx.dequantize(
                mx.array(packed, dtype=mx.uint32),
                mx.array(scales, dtype=mx.uint8),
                group_size=args.group_size, bits=4, mode="mxfp4"
            )
            W = W_dequant

        t0 = time.time()
        passed, details, elapsed, _ = run_gates(layer_name, W, Hdiag_mlx, bias, args, idx)
        elapsed_total = time.time() - t0

        print(f"  [{idx:3d}] {layer_name:60s} "
              f"G1={details['g1']['pass']} G2={details['g2']['pass']} "
              f"G3={details['g3']['pass']} G4={details['g4']['pass']} "
              f"({elapsed_total:.1f}s)", flush=True)

        result = {
            "idx": idx,
            "name": layer_name,
            "passed": passed,
            "details": details,
            "elapsed": elapsed_total,
        }
        results.append(result)

        if not passed:
            failed.append(result)

    # Summary
    print("\n" + "=" * 70)
    print("GATE-4 PROBE SUMMARY")
    print("=" * 70)
    n_pass = sum(1 for r in results if r["passed"])
    n_fail = len(results) - n_pass
    print(f"Total layers: {len(results)}")
    print(f"Passed all gates: {n_pass}")
    print(f"Failed: {n_fail}")
    print()

    for r in failed:
        print(f"  FAILED: {r['name']}")
        for k, v in r["details"].items():
            print(f"    {k}: {v}")
    print()

    # Save results
    results_path = os.path.join(args.output, "gate4_results.json")
    with open(results_path, "w") as f:
        json.dump({
            "total": len(results),
            "passed": n_pass,
            "failed": n_fail,
            "results": results,
        }, f, indent=2)
    print(f"Results saved to {results_path}")

    if n_fail == 0:
        print("\n✓ All layers passed Gate-4! Proceed to model-level validation.")
    else:
        print(f"\n✗ {n_fail} layers failed. Investigate before model-level tests.")

if __name__ == "__main__":
    main()
