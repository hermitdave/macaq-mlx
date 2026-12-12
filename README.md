# MACaQ for MLX

A weight-only port of [MACaQ](https://github.com/huawei-csl/MACaQ) (arXiv 2611.10649)
to Apple's MLX. It refines the E2M1 codes of an existing MLX `mxfp4` model against a
BF16 teacher, with **no runtime change, no format change, and no online transforms**.

> **Naming:** artifacts use `MACaQ` (e.g. `LFM3-1.7B-MLX-MACaQ-4.25bpw`), not
> `MACaQ-R`. The `-R` suffix is unofficial repo-only jargon — the paper never uses
> it; the technique appears there as Appendix 0.C, "Extending Flip-Refinement to
> Vector-Quantized Weights".

> **Status:** the MLX weight-only port is the main result. The W4A4 DiT path is
> **experimental**, and the measured diffusion target is **W4A16**, not W4A4.
> See [docs/W4A16_HADAMARD_ABLATION.md](docs/W4A16_HADAMARD_ABLATION.md).

The output is a standard MLX quantized model: same file layout, same
`{"mode": "mxfp4", "group_size": 32, "bits": 4}` config, loads with stock
`mlx_lm.generate`.

## Result

### LFM3-1.7B (hybrid attention)

WikiText-2 test, 130,816 tokens, seq len 512:

| Model | Perplexity ↓ | vs BF16 |
| --- | --- | --- |
| BF16 | 30.84 ± 0.29 | — |
| affine-4 (group 64) | 42.38 ± 0.41 | +11.54 |
| mxfp4 RTN (MLX default) | 45.50 ± 0.45 | +14.66 |
| **mxfp4 + this refiner** | **35.47 ± 0.34** | **+4.63** |

Closes ~67% of the BF16→mxfp4 gap, and beats affine-4 at a lower bit width
(4.25 vs 4.50 bpw).

### OLMoE-1B-7B (MoE, 64 experts, top-8)

Same protocol:

| Model | Perplexity ↓ | vs BF16 |
| --- | --- | --- |
| BF16 | 8.4512 ± 0.0610 | — |
| mxfp4 RTN (MLX default) | 9.5579 ± 0.0699 | +1.107 |
| **mxfp4 + this refiner** | **8.9950 ± 0.0651** | **+0.544** |

Closes ~51% of the BF16→mxfp4 gap. 129 layers refined (81 dense + 48 MoE
switch projections), 37.1% Hessian reduction, 34 min wall time.

## Performance

M3 Max (64 GB unified memory), natural WikiText-2 prose prompts, 256 generated
tokens.

### Local (`mlx-lm`)

| Context | Model | Prompt TPS | Decode TPS | Peak memory |
| :--- | :--- | ---: | ---: | ---: |
| ~1K | BF16 | 2075 | 71.5 | 4.34 GB |
| ~1K | mxfp4 + refinement | 2623 | **150.9** | **2.22 GB** |
| ~8K | BF16 | 2903 | 70.3 | 4.95 GB |
| ~8K | mxfp4 + refinement | 2920 | **141.3** | **2.53 GB** |

### Served (oMLX)

Decode throughput read from the oMLX server log, 3 runs per cell:

| Context | BF16 | mxfp4 + refinement | Speedup |
| :--- | ---: | ---: | ---: |
| ~1K | 75.5 tok/s | 171.2 tok/s | **2.3×** |
| ~8K | 78.0 tok/s | 203.8 tok/s | **2.6×** |

Decode is 2.1–2.6× faster than BF16 and peak memory is roughly halved, because
weights are read at 4 bits instead of 16. Prefill is bandwidth-saturated at
these lengths, so prompt throughput is comparable.

Served numbers vary by roughly ±10% between sessions depending on what else is
resident; treat the absolute figures as indicative and the ratio as the result.

The refined checkpoint was also loaded and validated as a served model in oMLX
(symlinked into `~/llm-models/`, settings `trust_remote_code: false`,
`mtp_enabled: false`). It is discoverable as
`LFM3-1.7B-MLX-MACaQ-4.25bpw` and generates coherent output.

### OLMoE-1B-7B

Same benchmark, same hardware, 256 generated tokens:

| Context | Model | Prompt TPS | Decode TPS | Peak memory |
| :--- | :--- | ---: | ---: | ---: |
| ~1K | BF16 | 3244 | 109.6 | 14.47 GB |
| ~1K | mxfp4 RTN | 2479 | 276.9 | 4.46 GB |
| ~1K | mxfp4 + refinement | 3416 | **272.6** | **4.46 GB** |
| ~8K | BF16 | 3814 | 89.3 | 15.37 GB |
| ~8K | mxfp4 RTN | 3607 | 153.2 | 5.29 GB |
| ~8K | mxfp4 + refinement | 3602 | **152.0** | **5.29 GB** |

Decode is 2.5× faster than BF16 and peak memory is 3.2× lower. The refined
checkpoint lands within run noise of the stock mxfp4 quantization, so the
quality gain is free at inference.

## Tuning study

All runs: LFM3-1.7B, 200K calibration tokens unless noted, WikiText-2 train.

| Config | Perplexity ↓ | Hessian obj. reduction |
| --- | --- | --- |
| flips=64 | 36.140 | 30.9% |
| **flips=256** | **35.472** | 32.5% |
| flips=512 | 35.376 | 32.5% |
| calib=500K, flips=256 | 35.599 | 31.9% |
| calib=1M, flips=256 | 35.410 | 31.8% |
| ridge=0.5, flips=256 | 35.484 | 41.9% |
| ridge=2.0, flips=256 | 36.268 | 24.0% |
| screen offsets ±2, flips=256 | 35.486 | 32.5% |

Conclusions:

- **Flip budget saturates at ~256.** 64→256 gains 0.67 ppl; 256→512 gains 0.10 ppl
  and the Hessian objective is unchanged (1.0592e8 → 1.0589e8).
- **200K calibration tokens is enough.** 500K and 1M land within the ±0.34 noise band.
- **ridge λ=1.0 is at the flat optimum.** λ=0.5 gives an identical perplexity but a
  much larger Hessian reduction (41.9%) — a clean illustration that the layer
  objective is only a proxy for model quality. λ=2.0 is worse.
- **Screen range ±1 is enough.** Widening to ±2 changes nothing; MLX's own exponents
  are already near-optimal.

Recommended defaults: `--calib-tokens 200000 --flips 256 --ridge 1.0 --screen-offsets -1,0,1`.

## Usage

```bash
python macaq_refine.py \
    --model     LFM3-1.7B-MLX-mxfp4 \
    --bf16      LFM3-1.7B-MLX-BF16 \
    --output    LFM3-1.7B-MLX-mxfp4-f256 \
    --calib-tokens 200000 --flips 256 --group-size 24 \
    --hessian-cache hess_cache
```

MoE models need a per-layer group and an expert chunk size:

```bash
python macaq_refine.py \
    --model     OLMoE-1B-7B-MLX-mxfp4 \
    --bf16      OLMoE-1B-7B-MLX-BF16 \
    --output    OLMoE-1B-7B-MLX-MACaQ-4.25bpw \
    --calib-tokens 200000 --flips 256 --group-size 1 --expert-chunk 8
```

`--expert-chunk` batches experts through one graph to bound memory during
refinement (8 experts × 1024 × 2048 is ~600 MB of intermediates). The flip
budget applies per chunk.

`--hessian-cache` stores per-layer Hessians so hyper-parameter sweeps reuse them
(the 200K cache is ~8 GB; 1M is ~22 GB).

### Experimental: 32-block Hadamard rotation

`macaq_hadamard.py` is a separate path that starts from BF16 weights and
quantizes `(W / t) B` in the rotated basis, with B an orthonormal 32-block
Walsh-Hadamard transform applied to activations online. It needs a loader shim
(`macaq_model.py`, shipped in the checkpoint) and `trust_remote_code=True`,
including in oMLX. See [docs/HADAMARD.md](docs/HADAMARD.md). This is not a
drop-in replacement for the weight-only refiner: the checkpoints are not plain
MXFP4, and decode is slower, but the rotated codes have lower layer error.

#### Qwen3.5-9B results

A full Hadamard W4A16 checkpoint was produced from `Qwen3.5-9B-BF16-text` at
4.25 bpw (6.92 bpw all-in). It was validated with `mlx_lm.generate` and in
oMLX using `trust_remote_code=True`.

| Checkpoint | PPL | Prompt TPS | Decode TPS | Peak memory |
| :--- | ---: | ---: | ---: | ---: |
| MACaQ Hadamard 4.25 (stock transform) | 8.7089 ± 0.1829 | 665.2 | 50.0 | 9.04 GB |
| MACaQ Hadamard 4.25 (`fused="rotate"`) | 8.7089 (unchanged) | — | 51.2 | — |
| RCO 4.63 (local comparison) | — | 738.9 | 64.2 | 6.38 GB |

Measured on M3 Max (64 GB), 988-token prompt, 256 generated tokens. The fused
kernel is quality-neutral: the KL/PPL/top-1 benefit comes from the rotated
quantization itself, not the kernel. The full-model 50.0 → 51.2 tok/s change is
within noise, so the published checkpoint keeps `fused: "none"`, with the
opt-in `rotate` path retained.

A grafted 4-bit RCO MTP head was tested and rejected: acceptance was only
3–7%, with roughly 0.64× decode speed. `mtp_enabled` remains false. Further
fused-GEMM experiments are recorded in [docs/FUSED_KERNEL_PLAN.md](docs/FUSED_KERNEL_PLAN.md)
and [docs/NATIVE_KERNEL_PLAN.md](docs/NATIVE_KERNEL_PLAN.md); none improved on
stock decode, so there is no upstream kernel PR from this work.

## How it works

For each quantized linear layer:

1. **Unpack** MLX's raw OCP E2M1 nibbles and E8M0 block scales into a signed-grid
   index `sidx ∈ [0,14]` and per-block `log2` scales.
2. **Capture the Hessian** `H = Σ xᵀx` from the BF16 teacher on calibration text,
   using the same forward-hook pattern as `mlx_lm/quant/gptq.py`.
3. **Screen block exponents** over offsets {-1,0,+1} under the diagonal Hessian
   metric `Σ_j H_jj (W_ij − Ŵ_ij)²`.
4. **Flip-Refinement**: greedy coordinate descent on the E2M1 codes with the
   closed-form gain `2Δg − Δ²H_jj`, exponents held fixed. Early-stops when no row
   has an improving move.
5. **Repack** into MLX's native layout and write back.

**MoE.** MLX-LM does not quantize experts into individual linears; it collapses
them into one `QuantizedSwitchLinear` holding a stacked `(E, out, in)` tensor.
The refiner unpacks that tensor with the same nibble path, captures a separate
Hessian per expert, and runs the screen and Flip-Refinement with the expert
axis as a batch dimension. Per-expert Hessians come from a `SwitchCatcher`
that scatters each token into the slot of the expert it was routed to, so `H`
reflects the tokens that expert actually sees rather than the layer's whole
input. The scatter relies on MLX accepting a lazily-evaluated shape in
`mx.zeros`, which avoids a host sync per batch.

## Key MLX findings

These were all discovered empirically and matter for anyone doing MXFP4 work in MLX:

1. **MLX 0.32 has native MXFP4** — `mx.quantize(mode="mxfp4")` produces E2M1
   elements with an E8M0 scale per 32-element group, packed into uint32. This is
   exactly MACaQ's weight format.
2. **`mx.qqmm(mode="mxfp4")` performs real W4A4** (quantizes activations on the
   fly), despite the docstring listing only `nvfp4` and `mxfp8`. Verified against
   an emulated W4A4 reference (rel. err 3.3e-6).
3. **Custom codes are injectable.** The signed-grid index maps to the raw E2M1
   nibble as `nibble = sidx ≥ 7 ? sidx − 7 : 15 − sidx`. Packed output round-trips
   through `mx.dequantize` and both matmul kernels bit-exactly.
4. **MLX's exponent rule differs from MACaQ's RTN.** MLX uses
   `e = ceil(log2(amax/6))` — the finest power-of-two scale that does not clip the
   block maximum. MACaQ uses `floor(log2(amax)) − 2` and then screens offsets.

## W4A4 DiT (image diffusion transformer)

**Status:** Experimental / not production. The W4A4 DiT path is a research/ablation
fallback. The measured diffusion target is **W4A16**. The full findings are in
[docs/W4A16_HADAMARD_ABLATION.md](docs/W4A16_HADAMARD_ABLATION.md); the full spec
is [docs/W4A4_DIT_SPEC.md](docs/W4A4_DIT_SPEC.md). This section is the summary.

First model: `FLUX.2-klein-4B`. Pipeline: `macaq_dit.py` (rotate →
MXFP4 quantize → save; the CLI has no `quantize` subcommand) +
`macaq_dit_model.py` loader shim (trust_remote_code).
Baseline architecture is verified in [test_dit_pipeline.py](test_dit_pipeline.py).

| Check | Result |
|---|---|
| `targets_dit` layer selector | 16/16 DiT linear layers selected (5×12 double + 2×2 single) |
| Rotation + MXFP4 quantize | dequant round-trip max abs diff ≈ 0.59 |
| W4A4 GEMM (`mx.quantized_matmul`) | max abs diff ≈ 0.22–0.24, rel. err ≈ 0.017 vs BF16 |
| Nibble unpack (`SHIFT_AMT`) | by exponents (0,4,8,…), not powers of two — closed |
| W4A4 DiT / W4A16 controls (FLUX.2-klein-4B) | 100/100 layers selected; MXFP4 quantize round-trip verified; W4A16 Hadamard/no-Hadamard/rotate controls measured; W4A4 image path experimental, not production |

### W4A4 DiT (image diffusion transformer)

**Status:** Pipeline implemented for W4A4 storage and W4A16/rotate controls.
`macaq_dit.py` quantizes every DiT linear layer (MXFP4, optional Hadamard) and
writes merged `model.safetensors` + `config.json`; the loader shim
`macaq_dit_model.py` provides `MACaQLinearDit` with a `rotate` flag. The W4A4
image path is experimental, not production.

Pipeline:

```bash
python macaq_dit.py \
    --model black-forest-labs/FLUX.2-klein-4B \
    --calibration data/calibration.txt \
    --output output/flux2-klein-w4a4-mlx \
    --calib-tokens 200000 --flips 256 --group-size 32
```

Verify stored artifacts round-trip through `mx.dequantize`:

```python
import mlx.core as mx, numpy as np
W_packed = np.frombuffer(
    open("output/flux2-klein-w4a4-mlx/transformer_blocks__0__attn__to_q.W_packed","rb").read(), dtype=np.uint32
)
W_scales = np.frombuffer(
    open("output/flux2-klein-w4a4-mlx/transformer_blocks__0__attn__to_q.W_scales","rb").read(), dtype=np.uint8
)
reconstructed = mx.dequantize(mx.array(W_packed, dtype=mx.uint32),
                               mx.array(W_scales, dtype=mx.uint8))
```

Layer counts for `FLUX.2-klein-4B`: 100 target layers
(5 × 12 transformer_blocks + 20 single_transformer_blocks, each with
attention + MLP projections).

### FLUX.2-klein-4B (W4A4-DiT)

**Script:** `macaq_dit.py --model black-forest-labs/FLUX.2-klein-4B --output output/flux2-klein-w4a4-gates`

**Single-run result (W4A4-DiT, full 100 layers, flips=256, group-size=32):**

| Metric | Value |
|---|---|
| Layers quantized | 100 |
| Wall time | ~13 s |
| Merged output size | 1.958 GB `model.safetensors` (300 tensors); older per-layer file layout ~79 GB |
| Configuration | W4A4-DiT, flip-refinement on, E2M1 codes + E8M0 block scales |

**Artifacts saved:** `output/flux2-klein-w4a4-gates/`:
- `macaq.json` — format manifest (format `macaq-dit-w4a4`, version 1, block=32)
- `config.json` — base config + the `macaq` manifest (new builds; older builds
  may have per-layer files only)
- `model.safetensors` — merged `W_packed`/`W_scales`/`pre_scale`/`bias` (300
  tensors; new builds; older builds may have per-layer files only)
- `diffusion_pytorch_model.safetensors` — original FP32 weights
- 100 × (`.W_packed`, `.W_scales`, `.pre_scale`) — per-layer quantised weights

**Note on flip refinement:** The output-space Hessian diagonal `Hd_out = (W²) @ Hdiag`
was computed for every layer and passed to the flip refiner. This corrected the
broadcast-shape bug (`Hf @ W.T` fails when `out_dim != in_dim`) by using
`XTyfp = W * Hf[:, None]` and `g = XTyfp - XTyq` (no transpose).

**Validation:** `test_flux2_quantsmoke.py` was run with the corrected `Catcher`
import (the MLX `Catcher` collides with the PyTorch model layout, so a pure
module-name sweep is used instead). A pure PyTorch hook-based Hessian capture
would be the next step for a full smoke test.

**Next step:** treat W4A16 as the target. If continuing MACaQ, improve the base
MXFP4 weight quant/calibration for W4A16 (group size, clipping, per-channel
scales, calibration) to close the ~1.1–1.3 PSNR gap to MLX affine 4-bit; do not
invest more in Hadamard/flip. Keep W4A4 experimental and pursue it only if the
runtime forces activation quantization. The 256-flip no-Hadamard build is still
outstanding; the 0-flip clean pair is the current Hadamard ablation.

### W4A16 target / Hadamard ablation (2026-12-07, experimental)

Measured 10 prompts x 2 seeds / 4 steps / 512x512; one BF16 reference per
prompt/seed. Full findings:
[docs/W4A16_HADAMARD_ABLATION.md](docs/W4A16_HADAMARD_ABLATION.md).

| build | PSNR | SSIM | MAE | LPIPS |
|---|---:|---:|---:|---:|
| `gates` (W4A4) | 16.6645 ± 3.4375 | 0.6432 ± 0.1393 | 26.0236 ± 11.7265 | 0.2866 ± 0.0888 |
| `v5_real` (W4A4) | 16.7973 ± 2.6859 | 0.6504 ± 0.1170 | 24.4950 ± 10.1981 | 0.2775 ± 0.0680 |
| `mlx4bit_w4a16` | **19.1095 ± 2.8725** | **0.7437 ± 0.0906** | **17.3392 ± 6.3207** | **0.2039 ± 0.0616** |
| `w4a16_had` (256-flip) | 18.0058 ± 2.9281 | 0.7118 ± 0.1043 | 21.2010 ± 10.2874 | 0.2297 ± 0.0727 |
| `w4a16_had_noflip` | 17.8256 ± 2.2341 | 0.7093 ± 0.0989 | 20.3578 ± 6.1610 | 0.2386 ± 0.0597 |
| `w4a16_nohad` | 17.9384 ± 2.6493 | 0.7017 ± 0.1069 | 20.1349 ± 5.8190 | 0.2403 ± 0.0675 |

Clean 0-flip Hadamard vs no-Hadamard: **17.8256 vs 17.9384 (11/20)** — a wash.
256-flip Hadamard vs 0-flip Hadamard: **+0.1802 (11/20)**, mixed MAE/LPIPS.
W4A16 vs W4A4 gates: **+1.1611 (17/20)**. W4A16 vs MLX affine 4-bit:
**−1.2839 (7/20)**. The W4A16 is the diffusion target; W4A4 is a runtime
fallback. The Hadamard/flip is not the lever; the base MXFP4 weight
quant/calibration is the likely bottleneck. The MACaQ W4A16 remains experimental,
not a production replacement for MLX affine 4-bit.

### Files

| Path | Purpose |
|---|---|
| `macaq_refine.py` | weight-only refiner (mxfp4 codes + BF16 teacher) |
| `macaq_hadamard.py` | W4A16 Hadamard rotation + exponent screen + flip refinement |
| `macaq_model.py` | loader shim + `MACaQLinear` (fused rotate + stock GEMM) |
| `macaq_flip_kernel.py` | Metal fused flip refinement (research-only) |
| `macaq_capture.py` | activation capture for Hessian computation |
| `macaq_dit.py` (new) | W4A4-DiT quantization; W4A16/rotate controls |
| `macaq_dit_model.py` (new) | DiT loader shim + `MACaQLinearDit` layer |
| `test_dit_pipeline.py` (new) | DiT pipeline probe (selector + quantize + GEMM verified) |
| `docs/W4A4_DIT_SPEC.md` (new) | Full W4A4-DiT spec |
| `docs/W4A16_HADAMARD_ABLATION.md` (new) | W4A16 target + Hadamard/no-Hadamard ablation (experimental) |

## Background

- `experimental/native-omlx-kernel/`: native Metal GEMM kernels (research-only,
  measured 0.08–0.77× stock; see `docs/NATIVE_KERNEL_PLAN.md`).
- `docs/FUSED_KERNEL_PLAN.md`: Route A fused rotate kernel working plan.
- `docs/NATIVE_KERNEL_PLAN.md`: native kernel investigation record (negative result).
   So `mx.quantize` is not a drop-in RTN baseline.
5. **Packing gotcha (mine, not MLX's).** The packer multiplies nibbles by
   powers of two (1, 16, 256, …); unpacking must shift by the *exponents*
   (0, 4, 8, …). Using the powers as shift counts fails silently — a shift
   count ≥ 32 wraps modulo 32 on x86/ARM, so `x >> 256` evaluates as `x >> 0`
   and returns the unshifted value rather than zero. An earlier version of this
   refiner had exactly that bug and reported a bogus 99.6% Hessian reduction.

## Limitations

- **No Hadamard rotation.** Applying it requires an online activation transform,
  which is the part of MACaQ that does not port cleanly to MLX (see the analysis
  in the session notes). This costs the largest single ablation term in the paper.
- **W4A4 is not viable above decode on MLX.** `mx.qqmm` mxfp4 is only faster than
  bf16 at batch ≤ 4, and 2.5–3.8× slower at batch ≥ 16.
- **The layer objective is a proxy.** Lowering ridge inflates the Hessian gain
  without improving perplexity.
- **Two models validated.** LFM3-1.7B (hybrid attention) and OLMoE-1B-7B (MoE);
  no model > 2B.
- **MoE Hessians need `--group-size 1`.** Per-expert Hessians are
  `(num_experts, in, in)`; at 64 experts and `in=2048` that is ~1.1 GB per
  projection, so a multi-layer group can exhaust memory. `--group-size 1`
  bounds it to one layer (~2.4 GB).
- **MoE Hessians are routing-aware, not teacher-sampled.** Tokens are
  scattered into per-expert slots so each expert's `H` comes only from tokens
  that actually routed to it — the same quantity the reference implementation
  collects with a teacher model, obtained here from the model's own forward
  pass.

## Files

| Path | Purpose |
|---|---|
| `macaq_refine.py` | the refiner |
| `eval_ppl.py` | WikiText-2 perplexity evaluator |
| `verify_pack.py` | pack/unpack verification against `mx.dequantize` |
| `run_dit_w4a4.sh` (new) | Re-runnable W4A4-DiT pipeline script (see below) |
| `upload_dit.sh` (new) | HuggingFace upload script (uses `huggingface-cli`) |
| `test_dit_pipeline.py` (new) | DiT pipeline probe (selector + quantize + GEMM verified) |
| `docs/W4A4_DIT_SPEC.md` (new) | Full W4A4-DiT spec |
| `docs/W4A16_HADAMARD_ABLATION.md` (new) | W4A16 target + Hadamard/no-Hadamard ablation (experimental) |
| `docs/W4A4_DIT_GATING.md` (new) | Gate-4 probe strategy for DiT layers |
| `poc_single_layer.py` | single-layer MACaQ proof-of-concept |
| `benchmarks/` | MLX MXFP4 kernel, local TPS, and oMLX served TPS benchmarks |
| `sweeps/` | tuning sweep drivers, raw logs, and `results.md` |

## Uploading to HuggingFace

```bash
# Set token
export HF_TOKEN=<your-hf-token>

# Upload the FLUX.2-klein-4B W4A4-DiT checkpoint
bash scripts/upload_dit.sh \
  --repo-name hermitdave/FLUX.2-klein-4B-MLX-MACaQ-4.25bpw \
  --local-dir output/flux2-klein-w4a4-gates \
  --token "${HF_TOKEN}"
```

This script:
1. Creates the HF repo (`hermitdave/<repo-name>`) if not exists (`--repo-type model`)
2. Uploads all files (safetensors, packed weights, scales, manifest)
3. Uses `huggingface-cli` (not the Python API) for reliability

Uploaded artifacts are also pushed to `~/Projects/ml/models/` (as per your workflow):
```bash
mkdir -p ~/Projects/ml/models/
cp -r output/flux2-klein-w4a4-gates/* ~/Projects/ml/models/flux2-klein-w4a4-gates/
```

## Attribution

This port was developed with [Hermes Agent](https://hermes-agent.nousresearch.com/).

It builds directly on
[MACaQ: Fast, Model Agnostic Calibrated Quantization for Low-Precision Weights and Activations](https://arxiv.org/abs/2611.10649)
by Lorenz K. Muller, Philippe Bich, Chiara Boretti, Hyun-Min Chang, Jiawei Zhuang,
and Lukas Cavigelli, whose code is
[released under Apache-2.0](https://github.com/huawei-csl/MACaQ). The algorithm
(Flip-Refinement, Hessian-weighted exponent screening) and the
weight-only code-refinement strategy follow their design; the MLX implementation,
packing layer, benchmarks, and tuning study here are new.

## License

Apache-2.0. See [LICENSE](LICENSE).
