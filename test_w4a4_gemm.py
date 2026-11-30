"""Verify the W4A4 GEMM path: mx.quantized_matmul with on-the-fly activation
quantization, against a BF16 reference, on the probe DiT layer geometry."""
import json
import sys

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

import mlx.core as mx

from diffusers import Flux2Transformer2DModel

CONFIG_PATH = "/tmp/flux2_klein4b_transformer_config.json"

# Build a tiny model with realistic channel widths (in=128, divisible by 32)
cfg = json.load(open(CONFIG_PATH))
model = Flux2Transformer2DModel.from_config(
    {**cfg, "num_layers": 1, "num_single_layers": 1,
     "num_attention_heads": 2, "attention_head_dim": 64,
     "mlp_ratio": 2.0, "in_channels": 128, "out_channels": 128,
     "joint_attention_dim": 768}
)
model.eval()

# Grab two layers of different geometry (dense + the combined QKV/MLP)
mods = dict(model.named_modules())
layer_names = [
    "transformer_blocks.0.attn.to_q",
    "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
]
mods = {n: mods[n] for n in layer_names}

mx.random.seed(7)
for name, mod in mods.items():
    W = mx.array(mod.weight.data).astype(mx.float32)
    x = mx.random.normal((4, W.shape[1]), dtype=mx.bfloat16)

    # W4A4: quantize weight, on-the-fly activation quantization
    Wq, Ws = mx.quantize(W, bits=4, group_size=32, mode="mxfp4")
    # quantized_matmul multiplies x @ W.T (transpose=True)
    y = mx.quantized_matmul(x, Wq, scales=Ws, transpose=True, group_size=32,
                            bits=4, mode="mxfp4")

    # BF16 reference
    ref = mx.matmul(x.astype(mx.bfloat16), W.astype(mx.bfloat16).T)

    mx.eval(y, ref)
    diff = mx.max(mx.abs(y.astype(mx.float32) - ref.astype(mx.float32)))
    rel = diff / (mx.linalg.norm(ref.astype(mx.float32)) + 1e-12)
    print(f"layer {name}:")
    print(f"  W {W.shape}  x {x.shape}")
    print(f"  Wq {Wq.shape} (quantized), Ws {Ws.shape}")
    print(f"  y {y.shape}  ref {ref.shape}")
    print(f"  max abs diff: {float(diff):.5f}, rel: {float(rel):.6f}")

    # Sanity: the dequantized weight should be close to the original
    Wd = mx.dequantize(Wq, Ws, group_size=32, bits=4, mode="mxfp4")
    wd = mx.max(mx.abs(Wd.astype(mx.float32) - W.astype(mx.float32)))
    print(f"  dequant W max abs diff: {float(wd):.5f}")
    print()
