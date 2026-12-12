#!/usr/bin/env python3
"""Capture real text-encoder activation Hessians for FLUX.2-klein W4A4 calibration.

The stock macaq_dit.py feeds the DiT a random 50257x7680 embedding matrix indexed
by GPT-2 token ids. This script instead runs the real Qwen3 text encoder, takes
hidden states at layers 9/18/27, concatenates them to 7680 dims (matching
joint_attention_dim), and accumulates the per-Linear input-diagonal Hessians.

The resulting npz has the same keys/shape as the stock hessian_diags.npz, so
macaq_dit.py --hessian-cache <this file> can consume it.

Usage:
  python make_real_hessians.py \
      --bf16-dir <FLUX.2-klein snapshot> \
      --text-encoder <snapshot>/text_encoder \
      --tokenizer <snapshot>/tokenizer \
      --calibration data/calibration.txt \
      --out output/real-calib/hessian_diags.npz \
      --tokens 200000 --text-len 128 --batch-size 4
"""
import argparse
import os
import time

import numpy as np
import torch
from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
from transformers import AutoTokenizer, Qwen3ForCausalLM

from macaq_dit import set_module, targets_dit


class DiagCatcher(torch.nn.Module):
    """Accumulate diag(x^T x) directly (no in_dim x in_dim matrix)."""

    def __init__(self, module):
        super().__init__()
        self.module = module
        self.diag = None

    def forward(self, x, *args, **kwargs):
        xf = x.flatten(0, -2).to(torch.float32)
        d = (xf * xf).sum(0)
        self.diag = d if self.diag is None else self.diag + d
        return self.module(x, *args, **kwargs)


def pos_ids(batch, seq, device):
    """(B, S, 4) ids of the form (0, 0, 0, l) -- the same 4-axis layout the
    pipeline uses for text; used for both text and the synthetic 1-D latent."""
    l = torch.arange(seq, dtype=torch.long)
    coords = torch.stack([torch.zeros_like(l), torch.zeros_like(l),
                          torch.zeros_like(l), l], dim=-1)
    return coords.unsqueeze(0).to(device).expand(batch, -1, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-dir", required=True, help="snapshot root (contains transformer/)")
    ap.add_argument("--text-encoder", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--out", required=True, help="path to hessian_diags.npz")
    ap.add_argument("--tokens", type=int, default=200000)
    ap.add_argument("--text-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--latent-len", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="cap prompts (smoke tests)")
    ap.add_argument("--compare-with", default=None, help="optional placeholder npz to compare")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)

    print("loading DiT ...", flush=True)
    model = Flux2Transformer2DModel.from_pretrained(
        args.bf16_dir, subfolder="transformer").eval()
    dtype = next(model.parameters()).dtype
    print(f"  DiT dtype: {dtype}", flush=True)
    model.to(args.device)

    layers = targets_dit(model)
    print(f"  target layers: {len(layers)}", flush=True)

    print("loading text encoder ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    text_encoder = Qwen3ForCausalLM.from_pretrained(
        args.text_encoder, torch_dtype=torch.bfloat16).eval().to(args.device)
    print(f"  text encoder: {sum(p.numel() for p in text_encoder.parameters())/1e9:.2f}B params",
          flush=True)

    with open(args.calibration) as f:
        prompts = [l.strip() for l in f if l.strip()]
    n = args.tokens // args.text_len
    if args.limit:
        n = min(n, args.limit)
    stride = max(1, len(prompts) // max(1, n))
    selected = prompts[::stride][:n]
    print(f"  prompts: {len(selected)} (of {len(prompts)}), text_len={args.text_len}, "
          f"batch={args.batch_size}", flush=True)

    batches = []
    t0 = time.time()
    for i in range(0, len(selected), args.batch_size):
        chunk = selected[i:i + args.batch_size]
        texts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False) for p in chunk]
        enc = tokenizer(texts, return_tensors="pt", padding="max_length",
                        truncation=True, max_length=args.text_len)
        with torch.no_grad():
            out = text_encoder(
                input_ids=enc["input_ids"].to(args.device),
                attention_mask=enc["attention_mask"].to(args.device),
                output_hidden_states=True, use_cache=False)
        hs = torch.stack([out.hidden_states[k] for k in (9, 18, 27)], dim=1)
        embeds = hs.permute(0, 2, 1, 3).reshape(
            len(chunk), args.text_len, 3 * hs.shape[-1]).to(dtype=dtype)
        bs = len(chunk)
        batches.append({
            "hidden_states": torch.randn(bs, args.latent_len, 128, dtype=dtype),
            "encoder_hidden_states": embeds,
            "timestep": torch.zeros(bs, dtype=dtype, device=args.device),
            "img_ids": pos_ids(bs, args.latent_len, args.device),
            "txt_ids": pos_ids(bs, args.text_len, args.device),
        })
    print(f"  built {len(batches)} batches in {time.time()-t0:.1f}s", flush=True)

    catchers = []
    for name, mod in layers:
        c = DiagCatcher(mod)
        set_module(model, name, c)
        catchers.append((name, c))

    print(f"capturing Hessians on {args.device} ...", flush=True)
    t1 = time.time()
    try:
        with torch.no_grad():
            for i, batch in enumerate(batches):
                batch = {k: v.to(args.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}
                model(**batch)
                if (i + 1) % 10 == 0 or i == len(batches) - 1:
                    print(f"  batch {i+1}/{len(batches)}", flush=True)
    finally:
        for name, mod in layers:
            set_module(model, name, mod)

    diags = {name: c.diag.float().cpu().numpy() for name, c in catchers}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **diags)
    print(f"saved {len(diags)} diagonals -> {args.out} "
          f"({time.time()-t1:.1f}s capture)", flush=True)

    if args.compare_with and os.path.exists(args.compare_with):
        with np.load(args.compare_with) as z:
            keys = [k for k in z.files if k in diags][:5]
            print(f"\ncompare vs {args.compare_with}:")
            for k in keys:
                a, b = diags[k], z[k]
                corr = np.corrcoef(a, b)[0, 1]
                rel = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)
                print(f"  {k:55s} corr={corr:.4f} rel={rel:.3f}")


if __name__ == "__main__":
    main()
