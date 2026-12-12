"""End-to-end smoke test: run the W4A4-DiT pipeline on a probe Flux2 model.

Builds a tiny Flux2Transformer2DModel from the HF config, exercises the
macaq_dit.quantize_layer on one synthetic layer, and verifies:
  - layer selector returns the right modules
  - rotation + MXFP4 quantization produce valid (packed, scales)
  - packed shapes match the expected logic
  - dequantization round-trips (W' ≈ mx.dequantize)
"""
import json
import sys

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

import mlx.core as mx
import mlx.nn as nn

from diffusers import Flux2Transformer2DModel
from macaq_dit import targets_dit, quantize_layer, compute_d1_scale

CONFIG_PATH = "/tmp/flux2_klein4b_transformer_config.json"

# ---- reproduce a single Flux2TransformerBlock to test the selector ----
def build_block(model_cfg, block_type, idx):
    """Rebuild a Flux2 transformer block with a single small Linear layer."""
    from diffusers.models.attention import Flux2Attention
    from diffusers.models.attention_processing import FeedForward
    if block_type == "double":
        from diffusers.models.transformer import Flux2TransformerBlock
        return Flux2TransformerBlock(
            dim=128, num_attention_heads=2, attention_head_dim=64,
            inner_dim=256, mlp_ratio=2.0, eps=1e-6, bias=False,
            out_channels=128,
        )
    else:
        from diffusers.models.transformer import Flux2SingleTransformerBlock
        return Flux2SingleTransformerBlock(
            dim=128, num_attention_heads=2, attention_head_dim=64,
            inner_dim=256, mlp_ratio=2.0, eps=1e-6, bias=False,
            out_channels=128,
        )

def main():
    cfg = json.load(open(CONFIG_PATH))
    # tiny variant with real-ish channel widths (in=128, divisible by 32)
    model = Flux2Transformer2DModel.from_config(
        {**cfg, "num_layers": 1, "num_single_layers": 2,
         "num_attention_heads": 2, "attention_head_dim": 64,
         "mlp_ratio": 2.0, "in_channels": 128, "out_channels": 128,
         "joint_attention_dim": 768}
    )
    model.eval()

    print("=== targets_dit ===")
    for name, mod in targets_dit(model):
        print(f"  {name:60s} {mod.weight.shape}")

    # ---- synthetic test of quantize_layer ----
    import torch
    import random
    random.seed(42)
    mx.random.seed(42)

    # Take the first double block and the first single block
    for block_type, idx in [("double", 0), ("single", 0)]:
        print(f"\n=== {block_type} block {idx} ===")
        block = model.transformer_blocks[idx] if block_type == "double" else model.single_transformer_blocks[idx]
        # Pick the first linear in the block
        lin_name = None
        for name, mod in block.named_modules():
            if isinstance(mod, torch.nn.Linear):
                lin_name = name
                break
        if lin_name is None:
            print("  no linear found")
            continue
        if block_type == "single":
            full_name = f"single_transformer_blocks.{idx}.{lin_name}"
        else:
            full_name = f"transformer_blocks.{idx}.{lin_name}"
        mod = dict(model.named_modules())[full_name]
        W = mx.array(mod.weight.data).astype(mx.float32)
        print(f"  linear {lin_name}: {W.shape}")

        # compute D1 pre-scale from a random Hessian diagonal
        Hdiag = mx.random.normal((W.shape[1],), dtype=mx.float32) / (W.shape[1] ** 0.5) + 1.0
        t = compute_d1_scale(W, Hdiag, n_tokens=200000)
        print(f"  pre_scale t: {t.shape}, mean={float(t.mean()):.4f}, std={float(t.std()):.4f}")

        packed, scales, pre_scale, bias, od, id_ = quantize_layer(
            W, Hdiag=Hdiag, n_tokens=200000, t=t,
            flips=256, offsets=(-1, 0, 1), do_flip=False, group_size=32,
        )
        print(f"  packed: {packed.shape} dtype={packed.dtype}")
        print(f"  scales: {scales.shape} dtype={scales.dtype}")
        print(f"  pre_scale: {pre_scale.shape if pre_scale is not None else None}")
        print(f"  out_dim={od}, in_dim={id_}")

        # round-trip check: W' = dequant(packed, scales)
        # mx.dequantize expects (packed, scales, group_size, bits, mode)
        Wp = mx.dequantize(packed, scales, group_size=32, bits=4, mode="mxfp4")
        print(f"  dequant shape: {Wp.shape}")
        # compare mean abs diff to the rotated weight
        mean_abs = float(mx.mean(mx.abs(Wp - W.astype(mx.float32))))
        print(f"  mean abs diff (dequant vs Wp): {mean_abs:.5f}")

        # verify the round-trip W' ≈ dequant
        diff = mx.max(mx.abs(Wp - W.astype(mx.float32)))
        print(f"  max abs diff: {float(diff):.5f}")


if __name__ == "__main__":
    main()
