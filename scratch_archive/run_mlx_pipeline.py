
import sys
sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")
import json
from pathlib import Path

# Load config from the config file
cfg = json.load(open("/Users/hermit.dave/Projects/ml/macaq-mlx/flux2-klein-w4a4-config.json"))

# Patch the load_config function to use the config file directly
from mlx_lm.utils import load, load_config, save
import torch  # noqa: F401

# Replace load_config with one that takes a config dict
def load_config_from_dict(config_dict):
    return config_dict

# Use the config dict directly
config = cfg

# Now we need to modify the main() function from macaq_dit.py
# to use the config dict instead of calling load_config

# Import the macaq_dit module and override its main
import importlib
import macaq_dit

# Read the original main function
original_main = macaq_dit.main

# Create a new main that uses the config dict
def run_pipeline():
    from pathlib import Path
    out = Path("output/flux2-klein-w4a4-mlx")
    out.mkdir(parents=True, exist_ok=True)
    
    # Load model from HF using mlx_lm
    model = load("black-forest-labs/FLUX.2-klein-4B", config=config)
    model.eval()
    print(f"Model loaded: {type(model)}")
    print(f"transformer_blocks: {len(model.transformer_blocks)}")
    print(f"single_transformer_blocks: {len(model.single_transformer_blocks)}")
    
    # Select DiT layers
    layers = macaq_dit.targets_dit(model)
    print(f"selected {len(layers)} DiT linear layers", flush=True)
    
    # Use placeholder diagonals (as documented in the code)
    placeholders = {}
    for name, mod in layers:
        key = name.replace(".", "__")
        W = mod.weight.data.astype(mx.float32)
        in_dim = W.shape[1]
        placeholders[key] = mx.ones((in_dim,), dtype=mx.float32)
        print(f"  {name:70s} W {W.shape} in_dim={in_dim}", flush=True)
    
    # Quantize + save artifacts
    specs = {}
    for key, Hdiag in placeholders.items():
        name = key.replace("__", ".")
        for ln, mod in layers:
            if ln.replace(".", "__") == key:
                W = mod.weight.data.astype(mx.float32)
                t = macaq_dit.compute_d1_scale(W, Hdiag, n_tokens=1000)
                packed, scales, pre_scale, bias, od, id_ = macaq_dit.quantize_layer(
                    W, Hdiag=Hdiag, n_tokens=1000, t=t,
                    flips=0, offsets=(-1, 0, 1), do_flip=True, group_size=32,
                )
                break
        specs[key] = {"in": id_, "out": od, "has_t": True,
                      "block": macaq_dit.BLOCK, "rotate": True,
                      "group_size": 32,
                      "activation_precision": "w4a4"}
        (out / f"{key}.W_packed").write_bytes(packed.tobytes())
        (out / f"{key}.W_scales").write_bytes(scales.tobytes())
        (out / f"{key}.pre_scale").write_bytes(
            (t if t is not None else mx.ones((W.shape[1],), dtype=mx.bfloat16)).tobytes())
        (out / f"{key}.bias").write_bytes(mod.bias.data.to(mx.bfloat16).tobytes())
        print(f"  {key:70s} packed {packed.shape}", flush=True)
    
    # Manifest
    (out / "macaq.json").write_text(json.dumps({
        "format": "macaq-dit-w4a4",
        "format_version": 1,
        "block": macaq_dit.BLOCK,
        "family": "flux2-klein",
        "modules": specs,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"done: {out} in {Path(__file__).stat().st_mtime:.1f}s", flush=True)
    print("PIPELINE COMPLETE")

# Run the pipeline
run_pipeline()
