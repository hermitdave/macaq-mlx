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

Still untracked: `README.md` (stale pre-fix numbers), scratch/debug scripts, `output/`.

## Still open

1. Real text-encoder calibration (current Hessians come from the placeholder random
   embedding matrix), then re-quantize and re-measure — this is the main lever for the
   35.43% / 17.2 dB image result.
2. End-to-end mlx-lm/oMLX load of the DiT shim (single-layer fix validated only).
3. README still has stale pre-fix numbers; update with the 11.78 / 24.20 / 35.43 figures.
4. Follow-up on the MLX text-model w4a4 activation path (guard test showed w4a4 == w4a16
   on a synthetic bf16 input; the DiT path is validated, the text path is not).
5. Image-level result is one prompt/seed/4 steps; a small sweep would firm it up.

## Session handoff / plan

- Next step is the real text-encoder calibration; see `PLAN.md` for the full
  pilot -> full re-run -> validation -> re-measure plan.
- Current valid build: `output/flux2-klein-w4a4-gates` (3.92 GB).
  Broken superseded build: `...-gates-broken-20261203` (13.63 GB, do not use).
  MLX variant: `...-w4a4-mlx` (7.77 GB).
- The placeholder Hessian cache is
  `output/flux2-klein-w4a4-gates/hessian_cache/hessian_diags.npz` (1,989 KB) and
  was built from the random embedding matrix — do not reuse it for the real run.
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