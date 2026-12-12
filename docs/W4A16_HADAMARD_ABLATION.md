# W4A16 target and Hadamard/no-Hadamard ablation — FLUX.2-klein-4B

**Status: experimental.** This records the W4A16 target decision and the clean
Hadamard ablation for the MACaQ DiT port. It is not a production claim for the
MACaQ port.

## Decision

- Target for good diffusion support: **W4A16** (4-bit weights, BF16/FP16
  activations). Measured better than W4A4 on this model.
- **W4A4 is not a production replacement** in the current data. It is only a
  fallback if the runtime forces activation quantization (memory/bandwidth/
  hardware), not a quality choice.
- MLX affine 4-bit is the strongest measured W4A16:
  **19.1095 / 0.7437 / 17.3392 / 0.2039** (PSNR / SSIM / MAE / LPIPS).
- MACaQ W4A16: **17.8256–18.0058 / 0.7017–0.7118 / 20.1349–21.2010 /
  0.2297–0.2403**.
- MACaQ W4A4: **16.6645–16.7973 / 0.6432–0.6504 / 24.4950–26.0236 /
  0.2775–0.2866**.
- The Hadamard and the 256-flip refinement are not meaningful levers at W4A16:
  the clean Hadamard pair is a wash (17.8256 vs 17.9384; 11/20), and the
  256-flip Hadamard vs 0-flip Hadamard is +0.1802 (11/20), mixed MAE/LPIPS.
- The MACaQ W4A16 gap to MLX affine 4-bit is ~1.1–1.3 PSNR. The base MXFP4
  weight quant/calibration is the likely bottleneck, not the Hadamard.
- W4A4 text-only support (if that is what exists) is not evidence for diffusion
  W4A4 support: the text path is a different model/runtime, and its actual W4A4
  bit-width is unverified (the synthetic bf16 check was bit-identical to W4A16).

## Protocol

- 10 prompts x seeds 42/43 = **20 samples/build**; 4 steps; 512x512.
- One BF16 reference per prompt/seed, shared by all builds; only the quantized
  weight set differs.
- Metrics: PSNR, SSIM, MAE, LPIPS (VGG). Paired per prompt/seed; MAE/LPIPS
  sign-flipped so positive = first build better.
- Builds:

| build | scheme | rotation | flips | weights |
|---|---|---|---|---|
| `gates` | W4A4 | Hadamard | 256 | gates build |
| `v5_real` | W4A4 | Hadamard | 256 | real-text Hessian build |
| `mlx4bit_w4a16` | MLX affine 4-bit W4A16 | n/a | n/a | MLX 4-bit weights |
| `w4a16_had` | MACaQ W4A16 | Hadamard | 256 | same packed weights as `gates`, weight-only |
| `w4a16_had_noflip` | MACaQ W4A16 | Hadamard | 0 | separate 0-flip build |
| `w4a16_nohad` | MACaQ W4A16 | none | 0 | separate 0-flip build |

- The two clean W4A16 builds (`w4a16_had_noflip`, `w4a16_nohad`) are both 100
  modules / 300 tensors, `--flips 0`, same calibration. Their `pre_scale` is
  bit-identical to the gates build (max abs diff 0.0 on the sampled keys), so the
  D1 `t`/calibration is controlled; the difference is the rotation and the
  resulting MXFP4 codes.
- `w4a16_had` is the existing 256-flip gates build run in weight-only mode; it is
  the Hadamard-with-flip data point, not the clean Hadamard ablation.

## Results

All metrics are mean ± std over 20 samples; lower MAE/LPIPS is better.

| build | n | PSNR | SSIM | MAE | LPIPS |
|---|---:|---:|---:|---:|---:|
| `gates` (W4A4) | 20 | 16.6645 ± 3.4375 | 0.6432 ± 0.1393 | 26.0236 ± 11.7265 | 0.2866 ± 0.0888 |
| `v5_real` (W4A4) | 20 | 16.7973 ± 2.6859 | 0.6504 ± 0.1170 | 24.4950 ± 10.1981 | 0.2775 ± 0.0680 |
| `mlx4bit_w4a16` | 20 | **19.1095 ± 2.8725** | **0.7437 ± 0.0906** | **17.3392 ± 6.3207** | **0.2039 ± 0.0616** |
| `w4a16_had` (256-flip) | 20 | 18.0058 ± 2.9281 | 0.7118 ± 0.1043 | 21.2010 ± 10.2874 | 0.2297 ± 0.0727 |
| `w4a16_had_noflip` | 20 | 17.8256 ± 2.2341 | 0.7093 ± 0.0989 | 20.3578 ± 6.1610 | 0.2386 ± 0.0597 |
| `w4a16_nohad` | 20 | 17.9384 ± 2.6493 | 0.7017 ± 0.1069 | 20.1349 ± 5.8190 | 0.2403 ± 0.0675 |

Generation time (s/image, torch/MPS): `w4a16_had` 7.07, `w4a16_nohad` 6.51,
`w4a16_had_noflip` 7.58; W4A4 `gates` 6.89 and `v5_real` 6.96 (15 samples in
the v2 log), MLX `mlx4bit_w4a16` 4.48. The W4A16 is not faster than W4A4 in the
torch path; the pipeline overhead dominates. The MLX W4A16 is the fastest
measured, but it is a different runtime.

## Paired results

MAE/LPIPS sign-flipped so positive = first build better. "wins" is the number of
prompt/seed pairs where the first build is better.

| comparison | PSNR | SSIM | MAE | LPIPS |
|---|---|---|---|---|
| Clean Hadamard: `w4a16_had_noflip` − `w4a16_nohad` | **−0.1128 ± 2.1442** (11/20) | **+0.0076 ± 0.0658** (11/20) | **−0.2229 ± 5.3700** (10/20) | **+0.0017 ± 0.0599** (12/20) |
| Flip: `w4a16_had` − `w4a16_had_noflip` | **+0.1802 ± 1.6038** (11/20) | **+0.0025 ± 0.0599** (12/20) | **−0.8433 ± 5.5937** (10/20) | **+0.0090 ± 0.0388** (14/20) |
| `w4a16_had_noflip` − `gates` (W4A16 vs W4A4) | **+1.1611 ± 2.3337** (17/20) | **+0.0660 ± 0.0799** (17/20) | **+5.6658 ± 8.2444** (17/20) | **+0.0480 ± 0.0601** (15/20) |
| `w4a16_nohad` − `gates` | **+1.2739 ± 2.7459** (13/20) | **+0.0584 ± 0.1115** (13/20) | **+5.8887 ± 10.7637** (14/20) | **+0.0463 ± 0.0877** (13/20) |
| `w4a16_had_noflip` − `mlx4bit_w4a16` | **−1.2839 ± 2.6023** (7/20) | **−0.0344 ± 0.0770** (9/20) | **−3.0186 ± 6.8223** (7/20) | **−0.0347 ± 0.0673** (7/20) |

The MLX W4A16 is also **+2.3122 / +0.0933 / −7.1558 / −0.0736** vs `v5_real`
and **+2.4450 / +0.1005 / −8.6844 / −0.0827** vs `gates` (PSNR / SSIM / MAE /
LPIPS). It is a W4A16 baseline, not a same-scheme W4A4 comparison. The
`w4a16_nohad` build is 17.9384, i.e. **1.1711** below the MLX W4A16; the clean
Hadamard build is 17.8256, i.e. 1.2839 below.

## What this means

1. **W4A16 is the better diffusion target in this measurement.** The W4A16
   builds are ~1.0–1.34 PSNR better than the W4A4 builds, depending on the W4A4
   build and the Hadamard/flip setting, with better SSIM, MAE and LPIPS. The W4A4
   penalty is the activation quant: the per-block decomposition shows A-only
   dominating most blocks, and the W4A16 weight-only control is the relevant
   weight-only term.
2. **The Hadamard is not the lever.** The clean 0-flip Hadamard vs no-Hadamard
   pair is 17.8256 vs 17.9384, 11/20; the per-sample standard deviation is
   ~2.14 PSNR, so the 0.11 PSNR difference is not detectable. The 256-flip
   Hadamard vs 0-flip Hadamard is +0.1802, 11/20, with mixed MAE/LPIPS. The
   flip refinement is a small, unreliable knob.
3. **The remaining gap to MLX is the base MXFP4 weight quant/calibration.**
   The MACaQ W4A16 is 1.10–1.28 PSNR below MLX affine 4-bit. That is a different
   weight quant (MXFP4 group-32/E8M0 + Hadamard/pre-scale vs MLX affine
   group-64), so the difference includes the MXFP4-vs-affine choice and the
   calibration, not a clean same-scheme comparison. The next MACaQ W4A16 fix is
   the base MXFP4 recipe (group size, clipping, per-channel scales, calibration),
   not more Hadamard/flip.
4. **W4A4 is a runtime constraint, not a quality preference.** W4A16 reduces
   weight memory/bandwidth but leaves activations at 16-bit; W4A4 also reduces
   activation memory/bandwidth and can exploit native 4-bit compute, but it
   requires runtime support and costs ~1.2 PSNR here. Use W4A4 only if the target
   runtime forces it. Text-only W4A4 support is a different model/runtime path;
   it does not establish diffusion W4A4 support.

## Limitations / outstanding

- **The clean Hadamard pair is 0-flip.** The 256-flip no-Hadamard build was not
  completed: the flip refinement timed out at 600 s on the 5-layer debug build,
  and the full `--no-rotate --flips 256` is still outstanding. The
  `w4a16_had` (256-flip Hadamard) vs `w4a16_had_noflip` (0-flip Hadamard)
  comparison is the **flip effect**, not the Hadamard. The clean Hadamard
  ablation is the 0-flip pair.
- N = 20 (10 prompts x 2 seeds). The per-sample standard deviation is ~2.1–2.7
  PSNR, so the Hadamard/flip effects are below the noise. This is a
  “no detectable effect” result, not proof of zero.
- The MLX W4A16 is cross-scheme: MLX affine group-64 vs MACaQ MXFP4 group-32.
  The −1.10 to −1.28 PSNR is the combined weight-quant/calibration/rotation
  difference, not a clean same-scheme comparison.
- The internal W4A16 builds are the torch/MPS path; the MLX W4A16 is a different
  runtime. The generation-time comparison is not a like-for-like runtime benchmark.
- The MLX text-model W4A4 path’s actual bit-width is unverified: the synthetic
  bf16 check was bit-identical to W4A16. Do not use text W4A4 support as evidence
  for diffusion W4A4 support.
- The build artifacts are local/untracked; the results are reproducible from the
  scripts and logs listed below. This commit does not include the multi-GB build
  directories.

## Artifacts and reproduction

Local builds (not committed):

- `output/flux2-klein-w4a4-gates` — W4A4, 256 flips, gates weights (100/100,
  300 tensors).
- `output/flux2-klein-w4a4-had-noflip` — W4A16, Hadamard, 0 flips (100/100,
  300 tensors).
- `output/flux2-klein-w4a4-nohad-noflip` — W4A16, no Hadamard, 0 flips
  (100/100, 300 tensors).

Results:

- `output/measurement_w4a16/summary.jsonl` — `w4a16_had`,
  `w4a16_had_noflip`, `w4a16_nohad` (20 each).
- `output/measurement_v2/summary.jsonl` — `gates`, `v5_real`,
  `mlx4bit_w4a16` (20 each).
- `output/measurement_w4a16/summary_by_build.csv`,
  `summary_by_prompt.csv`, `paired_diffs.csv`, `compare/`.
- Logs: `output/measurement_w4a16/*.log`,
  `output/measurement_v2/run.log`.

Build commands (the full `--no-rotate --flips 256` is still outstanding):

```bash
# Hadamard, 0 flips
python macaq_dit.py \
  --model black-forest-labs/FLUX.2-klein-4B \
  --bf16-dir <snapshot> \
  --calibration output/flux2-klein-w4a4-gates/hessian_cache/hessian_diags.npz \
  --quant-dir output/work-had-noflip \
  --output output/flux2-klein-w4a4-had-noflip \
  --hessian-cache output/flux2-klein-w4a4-gates/hessian_cache/hessian_diags.npz \
  --calib-tokens 200000 --flips 0 --group-size 32

# No Hadamard, 0 flips
python macaq_dit.py \
  --model black-forest-labs/FLUX.2-klein-4B \
  --bf16-dir <snapshot> \
  --calibration output/flux2-klein-w4a4-gates/hessian_cache/hessian_diags.npz \
  --quant-dir output/work-nohad-noflip \
  --output output/flux2-klein-w4a4-nohad-noflip \
  --hessian-cache output/flux2-klein-w4a4-gates/hessian_cache/hessian_diags.npz \
  --calib-tokens 200000 --flips 0 --group-size 32 --no-rotate
```

Measure:

```bash
python eval_images_v2.py \
  --outdir output/measurement_w4a16 \
  --builds w4a16_had,w4a16_had_noflip,w4a16_nohad \
  --no-reuse-existing
```

## Next steps

- Treat **W4A16 as the diffusion target** and MLX affine 4-bit as the strongest
  measured W4A16 baseline. Keep the MACaQ port **experimental**.
- If continuing MACaQ W4A16: improve the base MXFP4 weight quant/calibration
  (group size, clipping, per-channel scales, calibration) to close the
  1.10–1.28 PSNR gap to MLX. Do not invest more in Hadamard/flip at this point.
- If revisiting W4A4: establish a W4A4 runtime baseline and measure native W4A4
  latency/memory/accuracy on the target hardware. Text-only W4A4 support is not
  evidence for diffusion W4A4 support.
- Complete the 256-flip no-Hadamard build only if the full 256-flip
  Hadamard-vs-no-Hadamard pair is required. The 0-flip clean pair supports the
  current “no detectable Hadamard effect” conclusion.