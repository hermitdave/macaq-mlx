# STATUS — MACaQ FLUX.2-klein-4B (W4A4 experimental / W4A16 target, 2026-12-07)

## Status / decision

**Experimental.** The W4A4 DiT path is not a production replacement. The measured
target for diffusion support is **W4A16**: MLX affine 4-bit is the strongest
measured W4A16 (**19.1095 / 0.7437 / 17.3392 / 0.2039** PSNR / SSIM / MAE /
LPIPS), the MACaQ W4A16 is **17.8256–18.0058 / 0.7017–0.7118 / 20.1349–21.2010 /
0.2297–0.2403**, and the Hadamard/flip refinement is a wash (clean 0-flip
Hadamard vs no-Hadamard: 17.8256 vs 17.9384, 11/20; 256-flip Hadamard vs
0-flip Hadamard: +0.1802, 11/20, mixed MAE/LPIPS). W4A4 is
**16.6645–16.7973 / 0.6432–0.6504 / 24.4950–26.0236 / 0.2775–0.2866**. W4A4 is
only a fallback if the runtime forces activation quantization. Full findings:
[docs/W4A16_HADAMARD_ABLATION.md](docs/W4A16_HADAMARD_ABLATION.md).

The W4A16 builds are 100 modules / 300 tensors; the clean 0-flip pair has
`pre_scale` bit-identical to the gates build (max abs diff 0.0 on the sampled
keys). The 256-flip no-Hadamard build is still outstanding; the 0-flip clean pair
is the current Hadamard ablation. The MLX W4A16 is cross-scheme (affine group-64
vs MACaQ MXFP4 group-32), so the ~1.1–1.3 PSNR gap includes the weight-quant and
calibration choice.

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
- Decision: keep `output/flux2-klein-w4a4-gates` as the reference for the synthetic
  metric and the composition checks; keep `output/v5-real` as the real-text
  alternative. The multi-prompt global image metrics slightly favor v5-real
  (+0.238 PSNR / +0.0051 SSIM / -1.068 MAE), but the per-prompt spread and the
  visual check do not show a clear perceptual win. Do not overwrite the gates.
### Multi-prompt image eval (5 prompts / seed 42 / 4 steps / 512x512)

`eval_dit_images_multi.py` generated one BF16 reference per prompt, then one true
W4A4 image per build, and wrote `output/multi_prompt/run1/summary.csv` plus
per-prompt comparison sheets. Prompts: cyberpunk, red fox in snow, cozy library,
astronaut riding a horse, Japanese woodblock village.

| prompt | gates PSNR/SSIM/MAE | v5_real PSNR/SSIM/MAE | dPSNR | dSSIM | dMAE |
|---|---|---|---|---|---|
| 01_cyberpunk | 17.211 / 0.6242 / 21.82 | 17.037 / 0.6243 / 22.28 | -0.174 | +0.0001 | +0.466 |
| 02_fox_snow | 14.189 / 0.6239 / 31.83 | 14.882 / 0.6519 / 27.36 | +0.692 | +0.0280 | -4.467 |
| 03_library | 22.034 / 0.7119 / 11.83 | 21.594 / 0.6616 / 12.21 | -0.439 | -0.0503 | +0.382 |
| 04_astronaut_horse | 17.550 / 0.6559 / 19.47 | 18.552 / 0.6908 / 17.06 | +1.002 | +0.0349 | -2.416 |
| 05_ukiyo_village | 14.187 / 0.6021 / 29.97 | 14.296 / 0.6147 / 30.66 | +0.109 | +0.0126 | +0.697 |
| **mean** | **17.034 / 0.6436 / 22.98** | **17.272 / 0.6487 / 21.92** | **+0.238** | **+0.0051** | **-1.068** |

Global metrics: v5-real wins on mean PSNR/SSIM/MAE, but the per-prompt spread is
large (dPSNR -0.44 to +1.00); it wins 3/5 on PSNR, 4/5 on SSIM, 2/5 on MAE. The
single-prompt cyberpunk was a worst case for v5-real, not the average.

Visual check of the comparison sheets (BF16 / gates / v5_real):
- 02_fox_snow and 04_astronaut_horse: v5-real wins the global metrics, but the
  vision check says gates is closer in composition/subject (v5-real shifts the fox
  to profile / shifts the rider and adds a large planet plus a foreground saucer;
  gates keeps the BF16 framing but has local artifacts: a blue tag and striped tail
  on the fox; a missing planet and extra foreground plants on the astronaut image).
- 03_library: metrics and vision agree — gates is closer (composition/bookshelves/
  chair align; v5-real shifts the chair, loses the crest, distorts the cat drape,
  though its cat fur color is closer).
- 01/05: metrics are close/mixed; not independently visually verified.

Conclusion: the multi-prompt global metrics give v5-real a small average win, but
the per-prompt variance is high and the visual check does not corroborate a clear
perceptual win (the two largest global-metric wins are compositionally worse for
v5-real; the one prompt where metrics and vision agree, gates wins). This is a
prompt-dependent, metric-dependent effect, not a clear quality improvement. The
synthetic metric still favors gates (35.43 vs 37.41). Keep both builds: gates as
the reference, v5-real as the real-text alternative; a larger sweep with a
perceptual metric (and more seeds) is needed for a definitive call.

### Popular MLX 4-bit baseline (2026-12-07)

`mlx-community/FLUX.2-Klein-4B-4bit` (29,436 downloads) is the most popular
public MLX quant of FLUX.2-klein-4B: a standard MLX affine 4-bit, weight-only
(W4A16) transformer quant, group size 64, mflux 0.17.5 layout
(transformer 2.18 GB; text encoder/VAE BF16). The 8-bit
`flux2-klein-4b-8bit` is the other popular MLX quant, but 8-bit is not a
comparable bit-width.

`eval_mlx4bit_torch.py` dequantizes the MLX 4-bit safetensors with MLX and
loads the 169 transformer tensors (109 linears + 60 norms) into the same torch
`Flux2KleinPipeline`, then runs the same 5 prompts / seed 42 / 4 steps /
512x512 as the multi-prompt eval. The load is exact (0 missing/unexpected
tensors); the dequantized weights are the MLX 4-bit values, not a re-quant.

| prompt | gates | v5_real | mlx4bit (W4A16) |
|---|---|---|---|
| 01_cyberpunk | 17.211 / 0.6242 / 21.82 | 17.037 / 0.6243 / 22.28 | 18.208 / 0.7026 / 18.82 |
| 02_fox_snow | 14.189 / 0.6239 / 31.83 | 14.882 / 0.6519 / 27.36 | 19.253 / 0.8200 / 14.04 |
| 03_library | 22.034 / 0.7119 / 11.83 | 21.594 / 0.6616 / 12.21 | 22.443 / 0.6886 / 11.26 |
| 04_astronaut_horse | 17.550 / 0.6559 / 19.47 | 18.552 / 0.6908 / 17.06 | 17.851 / 0.7127 / 17.44 |
| 05_ukiyo_village | 14.187 / 0.6021 / 29.97 | 14.296 / 0.6147 / 30.66 | 14.187 / 0.6396 / 29.43 |
| **mean** | **17.034 / 0.6436 / 22.98** | **17.272 / 0.6487 / 21.92** | **18.388 / 0.7127 / 18.20** |

4bit - v5_real per prompt: 01 +1.170 / +0.0783 / -3.465; 02 +4.371 /
+0.1682 / -13.322; 03 +0.848 / +0.0271 / -0.953; 04 -0.701 / +0.0218 /
+0.386; 05 -0.109 / +0.0250 / -1.237. The MLX 4-bit wins 3/5 on PSNR,
5/5 on SSIM, 4/5 on MAE; the mean gain is +1.116 PSNR / +0.0641 SSIM /
-3.718 MAE.

Visual check (sheets in `output/mlx_compare/mlx4bit_torch/compare/`):
- 02_fox_snow: mlx4bit is a near-match to BF16 (same 3/4 pose, background,
  lighting); v5_real is a full side profile and gates is a frontal portrait.
  This is the clearest case: the W4A16 MLX 4-bit preserves the BF16
  composition almost exactly; v5_real does not.
- 05_ukiyo_village: gates is closest to BF16, v5_real second, mlx4bit third
  (extra top-right branch, shifted mountains/houses, missing top-right
  calligraphy). mlx4bit has the highest SSIM on 05 (0.6396) but the metric
  does not capture the composition change. 01/03/04 metrics are strong but
  were not independently visually verified.

Caveat: the MLX repo is W4A16 (weight-only); v5-real is W4A4 (weight +
activation). The comparison is image fidelity against the same BF16
reference, not a same-scheme W4A4-vs-W4A4 comparison. A public W4A4 MLX
quant of FLUX.2-klein-4B was not found; the MLX 4-bit is a strong
W4A16 baseline, and v5-real's W4A4 error is not negligible relative to it.

Artifacts: `eval_mlx4bit_torch.py`,
`output/mlx_compare/mlx4bit_torch/summary.csv`, and the per-prompt
comparison sheets. The script reuses the existing `eval_dit_images.py`
path; it downloads only the `transformer/*` safetensors from the HF repo.

### Measurement v2: 10 prompts x 2 seeds (2026-12-07)

`eval_images_v2.py` generated 20 samples/build (10 prompts x seeds 42/43),
with the same BF16 reference per prompt/seed, and measured PSNR/SSIM/MAE +
LPIPS (VGG) for gates (W4A4), v5_real (W4A4, real-text Hessians), and the
popular MLX 4-bit W4A16 baseline. 5-panel sheets are in
`output/measurement_v2/compare/`; the raw rows are `summary.jsonl`.

| build | n | PSNR | SSIM | MAE | LPIPS |
|---|---|---|---|---|---|
| gates | 20 | 16.6645+-3.4375 | 0.6432+-0.1393 | 26.0236+-11.7265 | 0.2866+-0.0888 |
| v5_real | 20 | 16.7973+-2.6859 | 0.6504+-0.1170 | 24.4950+-10.1981 | 0.2775+-0.0680 |
| mlx4bit_w4a16 | 20 | 19.1095+-2.8725 | 0.7437+-0.0906 | 17.3392+-6.3207 | 0.2039+-0.0616 |

Paired v5_real - gates: PSNR +0.1328+-1.5363 (12/20 wins), SSIM
+0.0072+-0.0579 (11/20), MAE +1.5286+-4.9416 sign-flipped (9/20),
LPIPS +0.0091+-0.0541 (13/20). The W4A4 builds are close and the
per-prompt spread is large; v5_real is a small, noisy mean win over gates.
The MLX W4A16 is the strong upper reference: +2.3122/+0.0933/-7.1558/-0.0736
vs v5_real and +2.4450/+0.1005/-8.6844/-0.0827 vs gates (PSNR/SSIM/MAE/LPIPS).
The W4A16 is a different, easier scheme (weight-only 4-bit), not a same-scheme
W4A4 rival; it shows the W4A4 budget costs real fidelity.

Per-prompt means: `summary_by_prompt.csv`; full per-sample rows:
`paired_diffs.csv` / `summary.jsonl`. The 5-prompt `output/multi_prompt/run1`
numbers are superseded by this 20-sample table for the build comparison.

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

### Real-activation per-block decomposition (2026-12-07)

`layerwise_w4a4_real.py` captures the last diffusion step's block inputs from
the BF16 pipeline for 02_fox_snow / 03_library / 04_astronaut_horse, then for
each of the 25 blocks and each build (gates / v5_real) replaces that block's
quantized linears with true W4A4, weight-only, or activation-only. 450 rows
(3 prompts x 2 builds x 25 blocks x 3 variants); `layerwise_by_block.csv` and
`layerwise_w4a4_real.jsonl`.

The A-only variant must put the BF16 weight into the MACaQ rotated basis
before quantizing the activation; the first version passed the original-basis
W and produced meaningless >90% A-only values. Corrected top blocks:

| build | block | W4A4 | W-only | A-only | dom |
|---|---|---|---|---|---|
| gates | transformer_blocks04 | 9.40% | 6.97% | 3.61% | weight |
| gates | transformer_blocks03 | 7.83 | 5.63 | 5.35 | weight |
| gates | transformer_blocks02 | 3.75 | 2.56 | 2.41 | weight |
| gates | single_transformer_blocks19 | 2.87 | 1.57 | 2.11 | activation |
| gates | single_transformer_blocks18 | 2.86 | 2.04 | 2.03 | weight |
| v5_real | transformer_blocks04 | 13.01 | 7.09 | 7.17 | activation |
| v5_real | transformer_blocks03 | 6.21 | 4.12 | 3.93 | weight |
| v5_real | transformer_blocks02 | 3.49 | 2.40 | 2.15 | weight |
| v5_real | transformer_blocks00 | 3.24 | 2.23 | 1.44 | weight |
| v5_real | single_transformer_blocks18 | 2.88 | 2.06 | 2.04 | weight |

The weight-only term dominates most blocks; activation quant is a secondary
increment. The real-text v5_real Hessians help blocks 03/02/19 but hurt
block04/00; block04 is the most sensitive (9.40% gates vs 13.01% v5_real).
This is consistent with the small/noisy v5_real-vs-gates image difference and
says the next fix should target the weight refinement / sensitive blocks, not
only activation quantization. The per-block script is reusable; the A-only
basis fix is in `make_variant`.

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
- `e494cfa` test(images): add 5-prompt multi-prompt eval and record results
- `7b609a1` test(images): add popular MLX 4-bit baseline
- `b594370` test(images): 10-prompt x 2-seed v2 measurement with LPIPS; add real-activation per-block W4A4 decomposition comparison

Committed in the experimental commit: `README.md`, `STATUS.md`,
`macaq_dit.py`, `macaq_dit_model.py`, `eval_dit_w4a4_e2e.py`,
`eval_dit_images_multi.py`, `eval_images_v2.py`, and
`docs/W4A16_HADAMARD_ABLATION.md`.

Still untracked/local (not committed): `eval_ppl.py`, `build_qwen4_student.py`,
`macaq_refine_stream_qwen4.py`, `poc/`, `scratch_archive/`, the build
directories under `output/` (the 1.94 MB real-calib npz is committed; the
3.92 GB builds are not), `output/e2e_compare_4panel_seed42.png`, and the
per-build/smoke images under `output/multi_prompt/` (the run summary CSV and
compare sheets are committed).

## Still open

1. Real-text calibration, the single-prompt eval, the 5-prompt multi-prompt
   eval, the popular MLX 4-bit baseline, the 10-prompt x 2-seed v2 measurement
   with LPIPS, and the real-activation per-block decomposition are **done**.
   v2 means (PSNR/SSIM/MAE/LPIPS): gates 16.6645/0.6432/26.02/0.2866,
   v5_real 16.7973/0.6504/24.50/0.2775, MLX W4A16 19.1095/0.7437/17.34/0.2039
   (n=20 each). v5_real - gates: +0.1328 PSNR (12/20), +0.0072 SSIM (11/20),
   +1.5286 MAE sign-flipped (9/20), +0.0091 LPIPS (13/20) — small and noisy.
   The MLX W4A16 is the strong upper reference (+2.312/+0.0933/-7.156/-0.0736
   vs v5_real). Per-block: the weight-only term dominates most blocks; v5_real
   is mixed (helps 03/02/19, hurts 04/00); block04 is the most sensitive
   (9.40% gates vs 13.01% v5_real). The synthetic metric still favors gates
   (35.43 vs 37.41). Remaining: a same-scheme W4A4 MLX baseline (or a W4A4
   sweep), a targeted weight-refinement test for blocks 04/00, and a larger
   per-block prompt/seed sweep for a definitive call.
2. End-to-end mlx-lm/oMLX load of the DiT shim (single-layer fix validated only).
3. The W4A4 README section still contains some stale pre-fix details (e.g. 79 GB
   output, "W4A4 GEMM in-progress"); the status is now marked experimental and
   points to the W4A16 findings doc. A full README cleanup remains optional.
4. Follow-up on the MLX text-model w4a4 activation path (guard test showed w4a4 == w4a16
   on a synthetic bf16 input; the DiT path is validated, the text path is not).
5. The v2 image result is 10 prompts x 2 seeds / 4 steps with LPIPS; the
   per-block diagnostic is 3 prompts / 1 seed / 25 blocks. A larger per-block
   prompt/seed sweep would firm up the block rankings.
6. W4A16 target: improve the base MXFP4 weight quant/calibration to close the
   1.10–1.28 PSNR gap to MLX affine 4-bit; keep W4A4 experimental unless the
   runtime forces activation quantization. The 256-flip no-Hadamard build is
   still outstanding.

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