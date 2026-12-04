# PLAN — real text-encoder calibration (next step)

Goal: replace the placeholder-embedding Hessians in the W4A4 FLUX.2-klein-4B
conversion with activations from the real Qwen3 text encoder, re-quantize, and
re-measure. The current build stays valid until the new one is verified.

## Why

`macaq_dit.py` does not run the text encoder during calibration. It tokenizes
prompts and then feeds the DiT random embeddings:

```python
emb_matrix = torch.randn(50257, 7680)
enc_emb = torch.nn.functional.embedding(enc_ids, emb_matrix)
```

So the Hessian diagonals, the D1 pre-scale, and the flip refinement are fit to
random activations, not to the statistics FLUX.2-klein's Qwen3 text encoder
produces. That is the main lever for the 35.43% transformer / 17.21 dB image gap.

## Preconditions / facts

- `data/calibration.txt`: 6,713 real captions (~956 KB).
- Placeholder Hessian cache — do NOT reuse:
  `output/flux2-klein-w4a4-gates/hessian_cache/hessian_diags.npz` (1,989 KB).
- Current valid build: `output/flux2-klein-w4a4-gates` (3.92 GB).
- Broken/superseded: `output/flux2-klein-w4a4-gates-broken-20261203` (13.63 GB).
- MLX variant: `output/flux2-klein-w4a4-mlx` (7.77 GB).
- Conversion entry point:
  `macaq_dit.py --model ... --bf16-dir <snapshot>/transformer/ --calibration data/calibration.txt --quant-dir <new> --output <new> --calib-tokens 200000 --flips 256 --group-size 32`

## Step 0 — inspect the adapter boundary (before writing code)

1. Confirm the intended tokenizer/text encoder for FLUX.2-klein
   (`model_index.json` says `Qwen3ForCausalLM`; the placeholder uses GPT-2's
   50,257 vocab).
2. Determine the DiT's expected context dim (the placeholder uses 7680) versus
   the real text-encoder hidden size. Identify whether a projection is needed.
3. Confirm how `enc_ids` are tokenized today; switch to the real tokenizer.
4. Decide: cache real embeddings once (7680 x tokens) or run the text encoder
   inside the calibration loop. Prefer caching to avoid re-running the encoder.

## Step 1 — pilot (2-3 layers, cheap)

- Pick layers with known issues, e.g.
  `transformer_blocks.0.attn.to_q`, `transformer_blocks.0.ff.linear_in`,
  `single_transformer_blocks.19.attn.to_out`.
- Compute Hessians with real embeddings and with the placeholder.
- Run the same `quantize_layer` (group 32, 256 flips) and compare output
  relative L2 and the selected exponent ranges.
- Pass criterion: real calibration reduces error (or at least does not worsen
  the exponent distribution), and the shapes run end-to-end. If not, stop and
  re-check the adapter before spending the full run.

## Step 2 — full re-run (only if the pilot passes)

- New output dir, e.g. `output/flux2-klein-w4a4-v5`. Do not overwrite `gates`.
- Fresh Hessian cache in the new quant dir; do not reuse the placeholder npz.
- Same 200k tokens / 256 flips / group 32 / 32-block rotation.
- Run sequentially in the terminal (user preference) and monitor the log.

## Step 3 — validation (same checklist as the current build)

- 100/100 modules, format `macaq-dit-w4a4`, `activation_precision: w4a4`.
- 300/300 safetensors tensors match their per-layer `.W_packed` / `.W_scales` /
  `.pre_scale` files.
- E8M0 exponents valid (observed 120-126, 4-7 unique per layer; no all-255).
- No unexpected keys; config/manifest consistent; safetensors ~2 GB.
- Combined model loads in the eval harness.

## Step 4 — re-measure (same seeds/prompts for a fair before/after)

- Transformer e2e: `eval_dit_w4a4_e2e.py <new>` -> record weight-only and true
  W4A4. Baseline: 24.20% / 35.43% rel L2.
- Image: `eval_dit_images.py <new>` with the same prompt / seed 42 / 4 steps /
  512x512. Baseline: PSNR 17.21 dB, SSIM 0.624, MAE 21.8/255.
- A small prompt/seed sweep would firm up the image number if time permits.

## Step 5 — decide

- Improved: promote the new build (move the old to a superseded name, update
  STATUS/README, commit), keeping the old until the new is verified.
- Not improved: keep the current build, document the negative result, and
  re-check the calibration adapter (likely embedding shape/projection).

## Risks / unknowns

- Tokenizer/vocab mismatch: 50,257 placeholder vs Qwen3.
- Context-dim mismatch: 7680 placeholder vs the real hidden size; may need a
  projection.
- Calibration runtime: the conversion itself is ~2 min with cached Hessians; the
  real text-encoder forward passes are the unmeasured cost. Run sequentially and
  monitor. The old ~90-min stall was a per-prompt embedding allocation, fixed by
  hoisting a shared matrix.
- Memory: text encoder + DiT on MPS; reuse the embedding cache and avoid
  per-prompt allocations.
- The Hessian cache is keyed by layer; a real calibration must write a new cache,
  not overwrite the placeholder one.

## Decisions needed from the user

1. Pilot first (recommended) or full re-run directly?
2. Calibration set: `data/calibration.txt` as-is, or a different distribution?
3. New output dir name (suggestion: `flux2-klein-w4a4-v5`).
4. Whether to remove the broken 13.63 GB build later (superseded, but currently
   kept as a working folder per the no-clear rule).
