"""First-gate smoke test: MACaQ W4A4-DiT on FLUX.2-klein-4B with DiffusionDB calibration.

Option A: DiffusionDB curated slice (option A) (patterns/prompt.txt).
Goal: quick validation that the pipeline runs end-to-end on the real model config,
produces non-trivial Hessians, and yields reasonable round-trip diffs (within the
noise band of the tiny 5-prompt calibration budget).

Then decide whether to expand to the full DiffusionDB curated slice (Option A).
"""
import json
import sys
import os

sys.path.insert(0, "/Users/hermit.dave/Projects/ml/macaq-mlx")

import mlx.core as mx
import numpy as np
import torch
from diffusers import Flux2Transformer2DModel
from transformers import AutoTokenizer

from macaq_dit import (
    targets_dit,
    compute_d1_scale,
    quantize_layer,
    Catcher,          # from macaq_refine
    set_module,
)

# ---------------------------------------------------------------- config
CFG_PATH = "/tmp/flux2_klein4b_transformer_config.json"
# HareSkip original 5 prompts (patterns/prompt.txt), trimmed to ~120 tokens each
CALIB_MODE = "diffusers"  # option A: DiffusionDB curated slice
with open("/Users/hermit.dave/Projects/ml/macaq-mlx/data/calibration.txt") as f:
    CALIB_PROMPTS = [l.strip() for l in f if len(l.strip()) > 10][:100]


SEQ_LEN = 128
CALIB_MODE = "diffusers"  # option A: DiffusionDB curated slice
BATCH_SIZE = 5  # one prompt per batch item

# ---------------------------------------------------------------- build
print("=== Step 0: build model ===")
cfg = json.load(open(CFG_PATH))
model = Flux2Transformer2DModel.from_config(cfg)
model.eval()
print(f"  transformer_blocks={len(model.transformer_blocks)}, "
      f"single_transformer_blocks={len(model.single_transformer_blocks)}")

print("\n=== Step 1: select layers ===")
layers = targets_dit(model)
print(f"  {len(layers)} linear layers selected")
for name, _ in layers:
    print(f"    {name}  {_.weight.shape}")

print("\n=== Step 2: prepare calibration (%s mode: %d prompts) ===" % (CALIB_MODE, len(CALIB_PROMPTS)))

# Load GPT-2 tokenizer (reuse for calibration + text conditioning)
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

if CALIB_MODE == "diffusers":
    # Load DiffusionDB curated slice (option A)
    with open("/Users/hermit.dave/Projects/ml/macaq-mlx/data/calibration.txt") as f:
        CALIB_PROMPTS = [l.strip() for l in f if len(l.strip()) > 10]
    CALIB_PROMPTS = CALIB_PROMPTS[:100]  # subset for smoke test
    print(f"  Loading DiffusionDB {len(CALIB_PROMPTS)} prompts from data/calibration.txt")
else:
    # HareSkip option C defaults
    pass

tok_lists = []
for p in CALIB_PROMPTS:
    ids = tokenizer.encode(p)[:SEQ_LEN]
    # pad to SEQ_LEN (or truncate if longer)
    if len(ids) < SEQ_LEN:
        ids = ids + [tokenizer.pad_token_id] * (SEQ_LEN - len(ids))
    tok_lists.append(ids)
data = np.array(tok_lists, dtype=np.uint32)
print(f"  {len(CALIB_PROMPTS)} prompts -> {data.shape} (seq_len={SEQ_LEN})")

print(f"  {len(CALIB_PROMPTS)} prompts -> {data.shape} (seq_len={SEQ_LEN})")

print("=== Step 3: capture diagonal Hessians ===")
catchers = []
for name, mod in layers:
    c = TorchCatcher(mod)
    set_module(model, name, c)
    catchers.append((name, c))
print(f"  {len(catchers)} layers instrumented", flush=True)

print("\n=== Step 4: prepare text conditioning ===")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")
tok.pad_token = tok.eos_token

def encode_prompt(prompt, seq_len=128):
    ids = tok.encode(prompt)[:seq_len]
    ids = ids + [tok.pad_token_id] * (seq_len - len(ids))
    return torch.tensor([ids], dtype=torch.long)

# Full list of HareSkip prompts (5 original + 2 new)
all_hareskip_prompts = CALIB_PROMPTS

print("=== Step 5: run forward + capture Hessians ===")
with torch.no_grad():
    for b in range(BATCH_SIZE):
        batch = encode_prompt(all_hareskip_prompts[b], SEQ_LEN)
        x_latent = torch.randn(1, SEQ_LEN, 128, dtype=torch.float32)  # in_channels=128
        t = torch.zeros(1, dtype=torch.float32)
        img_ids = torch.randint(0, 3, (1, SEQ_LEN, 4), dtype=torch.long)
        txt_ids = torch.randint(0, 3, (1, 8, 4), dtype=torch.long)
        # encoder_hidden_states must be RAW GPT-2 embeddings [B, L, 7680]
        # flux2 model applies context_embedder internally
        enc_ids_flat = batch.squeeze(0).tolist()
        enc_ids_flat = [i for i in enc_ids_flat if i != tok.pad_token_id][:8]
        enc_ids = torch.tensor([enc_ids_flat], dtype=torch.long)  # [1, 8]
        enc_emb = torch.nn.functional.embedding(
            enc_ids, torch.randn(50257, 7680))  # [1, 8, 7680]
        model(x_latent, encoder_hidden_states=enc_emb, timestep=t,
              img_ids=img_ids, txt_ids=txt_ids)
print("  forward done", flush=True)

diags = {}
for name, c in catchers:
    H = c.H
    diag = H.diagonal().to(torch.float32).numpy()
    diags[name] = diag
    print(f"  {name}: diag shape {diags[name].shape}", flush=True)

print("\n=== Step 4: quantize layers (W4A4-DiT, no flip refinement for speed) ===")
for name, mod in layers:
    W = mod.weight.data.detach().cpu().numpy().astype(np.float32)
    Hdiag = diags[name]
    t = compute_d1_scale(W, Hdiag, n_tokens=BATCH_SIZE)
    packed, scales, pre_scale, bias, od, id_ = quantize_layer(
        W, Hdiag=Hdiag, n_tokens=BATCH_SIZE, t=t,
        flips=0, do_flip=False, group_size=32,
    )
    # round-trip validation
    Wp = mx.dequantize(packed, scales, group_size=32, bits=4, mode="mxfp4")
    Mx = mx.array(W)
    mx.eval(Wp, Mx)
    W_mlx = mx.array(np.array(Mx))
    diff = mx.max(mx.abs(Wp.astype(mx.float32) - W_mlx.astype(mx.float32)))
    print(f"  {name}:")
    print(f"    W {W.shape}, t {t.shape}, t_mean={float(t.mean()):.4f}, "
          f"t_std={float(t.std()):.4f}")
    print(f"    packed {packed.shape}, scales {scales.shape}, "
          f"max diff {float(diff):.4f}")
