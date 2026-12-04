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
  after first forward; (c) the `fused_mode="gemm"` path runs before the mode branch and
  still uses packed weights for small batches; (d) an unknown `quant_mode` silently
  falls back to w4a4 (should probably raise); (e) the bf16 matmul assumes bf16/fp16
  activations.

## Commits

- `e8096aa` fix(dit): packing / screen / fused pre-scale fixes
- `635a18b` feat(dit): BF16 eval, configurable combiner, rerun scripts, data, docs
- `24761b8` test(dit): 20 smoke/comparison scripts

Uncommitted: `README.md` (still has stale pre-fix numbers), `macaq_model.py` (W4A16
feature), `eval_dit_w4a4_e2e.py` (new), scratch scripts, `output/`.

## Still open

1. True end-to-end W4A4 transformer number (running).
2. Image-level comparison (same-seed BF16 vs W4A4 through `FluxPipeline`, SSIM/LPIPS).
3. Real text-encoder calibration (current Hessians come from the placeholder random
   embedding matrix), then re-quantize and re-measure.
4. End-to-end mlx-lm/oMLX load of the DiT shim (single-layer fix validated only).
5. Decide on W4A16 guards/tests and commit `macaq_model.py` + README separately.