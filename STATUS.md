# STATUS — MACaQ W4A4 FLUX.2-klein-4B (2026-12-04)

## Checkpoint

- Path: `output/flux2-klein-w4a4-gates/` (valid build)
- Format: `macaq-dit-w4a4`, block 32, 100/100 modules, `activation_precision: w4a4`
- Size: `model.safetensors` 1.958 GB (300 tensors); per-layer files + `macaq.json` + `config.json`
- Provenance: FLUX.2-klein-4B, 200k calibration tokens, 256 flip sweeps, group size 32,
  32-block Hadamard rotation + D1 pre-scale, fixed refine/pack path
- The earlier broken build is kept at `output/flux2-klein-w4a4-gates-broken-20261203/`
  (all layers had constant invalid E8M0 scales 255/130 — do not use)

## Measured (fixed synthetic transformer input, BF16 vs W4A4)

| metric | value |
|---|---|
| Weight rel L2 (storage) | 11.78% mean (median 11.74, p95 12.39, max 13.06) |
| Output rel L2 — weight-only (dequantized weights, fp32 matmul) | 24.20%, cosine 0.9725, SNR 12.32 dB |
| Output rel L2 — true W4A4 (weight + activation quant) | **35.43%, cosine 0.9427, SNR 9.01 dB** (max abs 1.187, mean abs 0.226) |
| Image-level, 1 prompt / seed 42 / 4 steps / 512x512 | **PSNR 17.21 dB, SSIM 0.624 (Gaussian), MAE 21.8/255**; low-frequency corr 0.935 — same scene/composition, fine detail and text degraded |

Note: the 24.20% is *weight-only* error. The true W4A4 runtime also quantizes activations;
that is what `eval_dit_w4a4_e2e.py` measures. It is not an image-quality number —
the input is a synthetic latent/text embedding, not a real prompt.

### Real-text Hessian calibration (full, 2026-12-07)

The placeholder random-embedding Hessians have been replaced by a real-text cache and
a rebuilt build (`v5-real`), keeping the gates build as the measured reference.

- Generated `output/real-calib/hessian_diags.npz` from **1562 real prompts**
  (200,000 tokens, text_len 128, batch 4, 391 batches; 274 s capture) with the Qwen3
  text encoder/tokenizer from the BF16 snapshot. 100/100 DiT layer diagonals, all finite.
- Built `output/v5-real/` with `--hessian-cache output/real-calib/hessian_diags.npz`:
  100/100 layers, 300 tensors, `model.safetensors` 1.958 GB, `config.json` with the
  macaq metadata merged; per-layer `.W_packed`/`.W_scales`/`.pre_scale` + `macaq.json`.
- Same fixed synthetic input as the gates build:

| build | true W4A4 (rel L2 / cosine / SNR) | weight-only (rel L2 / cosine / SNR) |
|---|---|---|
| gates (placeholder Hessians) | **35.43% / 0.9427 / 9.01 dB** | 24.20% / 0.9725 / 12.32 dB |
| v5-real (real-text Hessians) | 37.41% / 0.9309 / 8.54 dB | 24.85% / 0.9692 / 12.09 dB |

- The real-text Hessian D1 pre-scale is ~0.55x the gates' value
  (`transformer_blocks__0__attn__to_q` mean 0.0689 vs 0.1231; `...ff__linear_in`
  0.1063 vs 0.1891). The rotation check is unchanged (0.11-0.13 in both builds),
  so the packing is sound; the regression is a calibration/input mismatch: the
  real Hessians are optimized for real-text activations, while the e2e eval uses a
  fixed synthetic latent/text embedding.
- Real-image eval (same prompt / seed 42 / 4 steps / 512x512; the torch path works,
  no shim needed). The BF16 references are bit-identical (PSNR 168 dB / MAE 0), so
  the comparison is apples-to-apples:

| build | PSNR / SSIM / MAE |
|---|---|
| gates (placeholder Hessians) | **17.2114 / 0.624214 / 21.8179** |
| v5-real (real-text Hessians) | 17.0373 / 0.624334 / 22.2843 |

  The difference is mixed by region: v5-real is better on the distant left-center
  tower (PSNR 19.73 vs 18.64; MAE 16.46 vs 18.35), while gates is better on the
  foreground P-sign region (15.10 vs 14.90; 29.08 vs 29.30). Both lose the blue
  "P" cap. A 4-panel check (`output/e2e_compare_4panel_seed42.png`) shows gates
  preserves the foreground sign's proportions/colors better but amplifies a large
  centered tower; v5-real keeps the horizon low/hazy with a faint right-shifted
  spire (closer to the BF16 skyline). The single-prompt result is mixed and within
  noise; it is not a clear win for the real Hessian.
- Decision: keep `output/flux2-klein-w4a4-gates` as the valid measured build and
  `output/v5-real` as the real-text calibrated alternative. Do not overwrite the
  gates. The real Hessian is not a measured improvement on either the synthetic or
  the single-prompt real-image metric; the gates build stays the reference.
- Remaining: a multi-prompt / multi-seed sweep would firm up the image-level result
  (one prompt/seed is not enough); the real-text build is still a legitimate
  alternative for real prompts, just not a measured improvement.

### True W4A4 measurement (fixed torch quantizer)

- `eval_dit_w4a4_e2e.py` builds `W4A4ActLinear` (dequant W' + MXFP4 activation) and
  runs the full 100-module transformer twice on the same synthetic input.
- Result: 35.43% rel L2 / cosine 0.9427 / SNR 9.01 dB vs BF16; weight-only is
  24.20% / 0.9725 / 12.32 dB. Activation quantization adds ~11.2 points of relative error.
- Harness bug found and fixed: `mxfp4_quantize` computed the E2M1 level index from the
  *signed* value, so every negative activation quantized to 0 (338.9% error). Fixed by
  bucketing `abs(x)/scale` and applying the sign separately; verified bit-exact against
  `mx.quantize`/`mx.dequantize` (max abs diff 0.0 on a (2,7,3072) tensor).
- Runtime caveat: the torch W4A4 forward took 264s vs 5.1s weight-only for one
  100-layer pass — the per-element quantize/dequantize is unfused on MPS
  (~10 elementwise kernels per layer). This is a correctness measurement, not a
  throughput benchmark; the MLX shim is the production path.

## Bugs fixed this session (commit e8096aa)

1. `flip_refine` returns `(sidx, sweeps_used)`; the caller assigned the sweep count to
   `log2s`, packing a constant/invalid E8M0 scale into every layer (the broken build).
2. `screen_exponents` had its `return` inside the offset loop (only offset 0 evaluated)
   and used a 3D `where` for `best_log2s`, corrupting the selected exponents.
3. `flip_refine` rank-1 update scattered the row weight across all columns and indexed
   the per-row Hessian with the column index.
4. `MACaQLinearDit` passed an already pre-scaled activation to `fused_rotate`, applying
   the D1 scale twice (`x*t^2` instead of `x*t`).
5. Calibration allocated a fresh 50257x7680 embedding matrix per prompt (~1.5 GB each),
   which was the ~90-minute pre-quantization stall.

## W4A16 mode (separate feature, not used for the DiT)

- `macaq_model.py` `MACaQLinear(quant_mode="w4a16")`: dequantize once, bf16 matmul.
  Default is `w4a4`; the DiT shim (`macaq_dit_model.py`) has no W4A16 path.
- The change is additive and defaults to the original w4a4 path, so dense configs are
  unaffected. This file contains no MoE code; mlx-lm's `QuantizedSwitchLinear`/expert
  path is untouched.
- Caveats if you opt into w4a16 globally: (a) one config key switches every wrapped
  module — for individually-wrapped MoE experts this adds a bf16 dequant copy per
  expert (memory); (b) `_weight_dequant` is cached and goes stale if weights are swapped
  after first forward; (c) the bf16 matmul assumes bf16/fp16 activations.
- Fixed in commit 1f8efe5: unknown `quant_mode` now raises (no silent fallback), and
  the `fused_mode="gemm"` / fused-rotation fast paths are skipped in w4a16 so it always
  uses the dequant matmul. `test_w4a16_guard.py` passes: default w4a4, invalid mode
  raises, w4a16 fused == non-fused, w4a16 == explicit dequant matmul.
- Note: in the synthetic bf16 guard test, the MLX `quantized_matmul` w4a4 path produced
  bit-identical output to w4a16, which is unexpected for a true W4A4 activation quant.
  The DiT/torch path is validated at 35.43%; the MLX text-model activation path was not
  independently output-verified — worth a follow-up before trusting the text-model w4a4 label.

## Commits

- `e8096aa` fix(dit): packing / screen / fused pre-scale fixes
- `635a18b` feat(dit): BF16 eval, configurable combiner, rerun scripts, data, docs
- `24761b8` test(dit): 20 smoke/comparison scripts
- `1f8efe5` feat(model): opt-in W4A16 mode with guard and fused-path fix
- `56b7b3c` test(dit): true W4A4 end-to-end eval and image comparison
- `09a36d8` feat(hessian): real-text calibration cache and --hessian-cache path

Still uncommitted: `README.md`, `eval_ppl.py`, `build_qwen4_student.py`,
`macaq_refine_stream_qwen4.py`, `poc/`, `scratch_archive/`, the build
directories under `output/` (the 1.94 MB real-calib npz is committed; the
3.92 GB builds are not), and `output/e2e_compare_4panel_seed42.png`.

## Still open

1. Real-text calibration and the single-prompt real-image eval are **done**. The
   synthetic metric regresses (37.41 vs 35.43); the real-image result is mixed
   (gates better on full-frame PSNR/MAE, v5-real better on the distant tower), with
   no clear win. Remaining: a multi-prompt / multi-seed sweep to firm up the image
   result, then decide whether v5-real is worth keeping as the real-text build.
2. End-to-end mlx-lm/oMLX load of the DiT shim (single-layer fix validated only).
3. README still has stale pre-fix numbers; update with the 11.78 / 24.20 / 35.43 figures.
4. Follow-up on the MLX text-model w4a4 activation path (guard test showed w4a4 == w4a16
   on a synthetic bf16 input; the DiT path is validated, the text path is not).
5. Image-level result is one prompt/seed/4 steps; a small sweep would firm it up.

## Session handoff / plan

- Real-text calibration is done: `output/real-calib/hessian_diags.npz` (200k tokens,
  100 layers, 1.94 MB) and `output/v5-real` (100/100 layers, 1.958 GB
  `model.safetensors`). See the section above for the result and the keep/use decision.
- Current valid measured build: `output/flux2-klein-w4a4-gates` (3.92 GB).
  Real-text alternative: `output/v5-real` (3.92 GB).
  Broken superseded build: `...-gates-broken-20261203` (13.63 GB, do not use).
  MLX variant: `...-w4a4-mlx` (7.77 GB).
- The placeholder Hessian cache is
  `output/flux2-klein-w4a4-gates/hessian_cache/hessian_diags.npz` (1,989 KB) and
  was built from the random embedding matrix; v5-real uses the real cache instead.
- The placeholder is in `macaq_dit.py` (~lines 355-363):
  `emb_matrix = torch.randn(50257, 7680)` + `F.embedding(enc_ids, emb_matrix)`.
  The real path needs the Qwen3 text encoder/tokenizer and the DiT's real
  context dim (the 7680 may be the DiT context, not the Qwen3 hidden size).
- Decisions needed: pilot vs full; calibration set (`data/calibration.txt` as-is?);
  new output dir (suggestion `...-v5`); whether to remove the broken 13.63 GB build later.
- Cleanup: 32 experimental/debug scripts moved to `scratch_archive/` (preserved,
  not deleted; none were referenced elsewhere); `__pycache__`, `.pyc`,
  `output/.DS_Store`, and the empty `output/flux2-klein-w4a4/` removed. The
  `-gates-final/-v2/-v3` dirs contain only `macaq.json` manifests and were left
  in place. The broken 13.63 GB build and the 7.77 GB MLX variant are untouched.