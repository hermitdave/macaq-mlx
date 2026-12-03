
import sys
sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")
import json
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.utils import load, load_config, save
from pathlib import Path

# Load config from the config file
cfg = json.load(open("/Users/hermit.dave/Projects/ml/macaq-mlx/flux2-klein-w4a4-config.json"))
print("Config loaded:", cfg.get("attention_head_dim"), "heads:", cfg.get("num_attention_heads"))

# Load the model - MLX-LM's load function also expects a local path
# Let's try loading with the config
import mlx.core as mx
print("MLX version:", mx.__version__)
print("Config keys:", list(cfg.keys())[:10])
