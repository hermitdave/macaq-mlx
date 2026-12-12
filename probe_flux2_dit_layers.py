"""Probe: print all Linear layer names + shapes in FLUX.2-klein-4B transformer.

Builds the diffusers Flux2Transformer2DModel from the HF config, walks all
nn.Linear submodules, and prints grouped by block type so we can finalize the
W4A4-DiT layer selector, shapes, and the skips list.

Run: python /path/to/probe_flux2_dit_layers.py
"""
import json
import sys

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

from diffusers import Flux2Transformer2DModel  # noqa: E402

CONFIG_PATH = "/tmp/flux2_klein4b_transformer_config.json"

MODULES_TO_SKIP = ("norm", "modulation", "embed", "time_", "proj_out")


def collect_linear_layers(model):
    """Return [(name, module), ...] for every nn.Linear in the model, grouped."""
    groups = {}
    for name, module in model.named_modules():
        if isinstance(module, __import__("torch").nn.Linear):
            parts = name.split(".")
            key = parts[0] if len(parts) == 1 else parts[0] + "." + parts[1]
            groups.setdefault(key, []).append((name, module))
    return groups


def main():
    cfg = json.load(open(CONFIG_PATH))
    model = Flux2Transformer2DModel.from_config(cfg)
    print("class:", type(model).__name__)
    print("in_channels:", cfg["in_channels"])
    print("out_channels:", cfg.get("out_channels"))
    print("num_layers:", len(model.transformer_blocks))
    print("num_single_layers:", len(model.single_transformer_blocks))
    print("joint_attention_dim:", cfg["joint_attention_dim"])
    print()

    # Group by block type for readability
    for block_type in ("transformer_blocks", "single_transformer_blocks"):
        print(f"===== {block_type} ({len(getattr(model, block_type))}) =====")
        total_lin = 0
        for idx, block in enumerate(getattr(model, block_type)):
            rows = []
            for name, mod in block.named_modules():
                if isinstance(mod, __import__("torch").nn.Linear):
                    rows.append(f"{name:48s} {mod.in_features:>6} -> {mod.out_features:>6}")
                    total_lin += 1
            print(f"-- block {idx} ({total_lin} linears so far) --")
            for r in rows:
                print("   ", r)
        print()

    print("=== SKIP LIST (per upstream policy) ===")
    print("Skip these keyword prefixes: norm, modulation, embed, time_, proj_out")
    print("Blocks to QUANTIZE: transformer_blocks, single_transformer_blocks")
    print("Final top-level proj_out: SKIP (it is not inside a block)")


if __name__ == "__main__":
    main()
