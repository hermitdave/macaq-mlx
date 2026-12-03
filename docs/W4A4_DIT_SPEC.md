# Spec: W4A4-DiT image support (multimodal extension)

**Status:** In-progress — pipeline probes passed; full quantization pending.
**Reason:** The repo's text path is weight-only MACaQ-R (mxfp4 codes + BF16 teacher). A W4A4 diffusion transformer needs a different pipeline: weight *and* activation quantization, a DiT block detector, and a separate evaluation loop. The metal-GEMM kernel in `experimental/native-omlx-kernel/` was measured 0.08–0.77× stock and is **not** the default path — this spec uses MXFP4 GEMM (`mx.quantized_matmul`) + the existing `rotate` kernel, with the native kernel retained as research-only.
**Upstream shape:** `huawei-csl/MACaQ/diffusers/` already does W4A4 for FLUX.2-Klein, Wan, Stable Audio (PyTorch + Triton). This spec ports that *target set* into the MLX repo.

---

## 0. Decision summary

| Decision | Choice | Rationale |
|---|---|---|
| Scope | Image DiT only (text-to-image), one family at a time | Smallest architectural delta |
| Model family | `FLUX.2-klein-4B` (`flux2-klein` family; matches mflux `flux.2-klein-4b-mlx`) | Same family as upstream diffusers; 4B fits a MacBook-class GPU |
| Quantizer | MXFP4 W4A4: `mx.quantize` for weights, `mx.quantized_matmul(..., bits=4, mode='mxfp4')` for on-the-fly activation quantization | MLX 0.32 implements real W4A4; verified rel. err ~0.017 |
| Rotation | Route A `fused="rotate"` (fused `x*t` + 32-block Hadamard + stock GEMM) kept | Quality driver; quality-neutral kernel |
| Native GEMM kernel | Research-only, gated behind `config["macaq"]["fused"]="native"`; **not** default | `NATIVE_KERNEL_PLAN.md` records 0.08–0.77× stock |
| Published artifact | Standard MLX quantized model (plain MXFP4 layout), `trust_remote_code=True` for DiT loader | Drop-in for `mlx_lm`; unlike rotated text checkpoints |

**Measured so far (probe model, tiny Flux2):**
| Check | Result |
|---|---|
| `targets_dit` selector | 16/16 DiT linear layers selected (5×12 double + 2×2 single) |
| Rotation + MXFP4 quantize | dequant round-trip max abs diff ≈ 0.59 (random weights, expected for 4-bit) |
| W4A4 GEMM (`mx.quantized_matmul`) | max abs diff ≈ 0.22–0.24, rel. err ≈ 0.017 vs BF16 baseline |
| Nibble unpack | `SHIFT_AMT` by exponents (0,4,8,…), not powers of two — first-stage risk closed |

---

## 1. What a diffusion transformer is (and why it is different)

Flux/Wan-style DiT blocks are *not* a stack of attention+MLP. They add:

- **adaLN modulation**: `proj_in`/`proj_out` project the timestep + text embedding into per-block `γ` (scale) and `β` (shift) → `y = γ·x + β`, applied *inside* the block after attention and MLP.
- **Cross-attention**: a `attn.to_q/k/v/o` stack driven by the *text* embedding (key/value) attending to the *visual* latents (query) in `transformer_blocks`/`double_transformer_blocks`; `single_transformer_blocks` are self-attention only.
- **Separate block families**: `single_transformer_blocks` (no cross-attn) and `transformer_blocks` (has cross-attn + context FF) on different tensors.
- **Modulation / time projection**: `time_embed` (linear conv-like), `modulation` (γ/β projections), not standard `nn.Linear`.
- **Multi-modal conditioning**: a latent image tensor plus text conditioning plus timestep, always batch-co-mingled.

**Where the text refiner would silently skip layers:** in Flux, `modulation`, `time_embed`, `proj_out`, and the `norm*` groups are the "skipped" set. The selector below mirrors that:

```python
# skip these keyword prefixes
("norm", "modulation", "embed", "time_")
# skip the final projection
"proj_out"
# keep only block-level linears
"transformer_blocks", "single_transformer_blocks"
```

A W4A4-DiT port must mirror that exclusion list: **quantize** the attention projections, `proj_in`/`proj_out`, and (for `double` blocks) the cross-attention projections; **leave in source precision** the timestep/time embeddings, modulations, and final projections.

---

## 2. Pipeline stages (concrete)

```text
BF16 Teacher (HF Diffusers checkpoint)
  │
  ▼
[1] Build the model from config and select layers via targets_dit()
  │
  ▼
[2] Calibration: capture activation Hessians (diagonal) on calibration prompts
  │     NOTE: current code path is MLX-only; Diffusers (PyTorch) side is in-progress.
  │     First stage runs with a placeholder diagonal (all-ones) so the pipeline is
  │     testable end-to-end.
  ▼
[3] W4A4 quantization (per linear layer):
     weight: Wp = rotate_block(W / t)     (t = D1 pre-scale, optional)
             Wq, Ws = mx.quantize(Wp, bits=4, group_size=32, mode="mxfp4")
     stored: W_packed (uint32), W_scales (uint8), pre_scale t (bf16), bias (bf16)
  ▼
[4] Save safetensors + manifest (macaq_dit_model.py loader)
  ▼
[5] Load + run: mlx_lm / oMLX with trust_remote_code=True (DiT loader)
  ▼
[6] Evaluate: speed (tok/s), peak memory, quality (FID proxy), vs BF16 baseline
```

### Calibration data

- **Prompts** (text-to-image): captions, distributed uniformly over aspect ratios and styles.
- **Conditioning images** (I2V/I2I): separate image file per calibration entry.
- Keep the VAE in source precision (not quantized).

### Layer selector (`targets_dit(model)`)

```python
def targets_dit(model):
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if "transformer_blocks" not in name and "single_transformer_blocks" not in name:
            continue
        low = name.lower()
        if any(low.startswith(s) for s in ("norm", "modulation", "embed", "time_")):
            continue
        if low.endswith("proj_out"):
            continue
        yield (name, module)
```

### W4A4 storage layout

Each quantized linear stores:

| Tensor | Shape | dtype | Notes |
|---|---|---|---|
| `W_packed` | `[out, in//8]` | uint32 | MXFP4 E2M1 nibbles, packed |
| `W_scales` | `[out, in//32]` | uint8 | E8M0, exponent = byte − 127 |
| `pre_scale` | `[in]` | bf16 | D1 channel scale `t` (if used) |
| `bias` | `[out]` | bf16 | optional |

Total bits per layer ≈ 30 bpw (codes + scales + pre-scale + bias).

---

## 3. Kernel / matmul strategy

A W4A4 layer is `y = dequant(quant(act(x))) @ W_codesᵀ`:

1. **Rotate + pre-scale activations** (online): `x*t` → orthonormal 32-block Hadamard.
2. **W4A4 GEMM**: `mx.quantized_matmul(x, W_packed, W_scales, transpose=True, group_size=32, bits=4, mode='mxfp4')`.
   - `mx.quantized_matmul` quantizes the activation on-the-fly; `W_packed`/`W_scales` are the quantized weights.
   - Verified against BF16 reference: max abs diff ≈ 0.22–0.24, rel. err ≈ 0.017.
3. **Add bias**: `y = y + bias`.

**Kernel notes:**
- The existing `fused_scale_hadamard` (Route A) is the rotation kernel — quality-neutral, opt-in via `config["macaq"]["fused"]="rotate"`.
- The native GEMV kernels (`experimental/native-omlx-kernel/`) are **research-only**, measured 0.08–0.77× stock; not used by default. No checkpoint requires them.

---

## 4. Files

| Path | Change |
|---|---|
| `macaq_dit.py` | W4A4-DiT quantization script (selector, calibration, rotate+quantize, save) |
| `macaq_dit_model.py` | Loader shim + `MACaQLinearDit` layer |
| `test_dit_pipeline.py` | Smoke test (probe model: selector + quantize + GEMM verified) |
| `docs/W4A4_DIT_SPEC.md` | This spec (updated with measurements) |
| `README.md` | Add "W4A4 DiT" section (in progress) |
| `tests/test_dit_quantize.py` (new) | Unit tests (layer round-trip vs BF16 reference) |
| `benchmarks/bench_dit_tps.py` (new) | Throughput + memory benchmarks |

---

## 5. Gate & validation (each before PR)

1. **Correctness**: W4A4 output vs BF16 reference on a small DiT layer (max abs diff < 1e-3 for double + single blocks).
2. **Dequant round-trip**: `mx.dequantize(packed, scales)` matches the rotated weight (rel. err < 1e-4).
3. **GEMM accuracy**: `mx.quantized_matmul` W4A4 vs BF16 (rel. err < 0.02).
4. **Whole-model quality**: 1024-token prompts, FID proxy on a held-out prompt set vs BF16 baseline.
5. **Speed/memory**: decode tok/s, peak memory, vs BF16 baseline (W4A4 decode may be *slower* than BF16 on M-series).
6. **Kernel fallback**: load without the native kernel package → no regression.
7. **oMLX**: `model_type_override: "llm"` (Flux2 routes to VLM engine otherwise).

---

## 6. First model: `FLUX.2-klein-4B`

- **Why**: 4B total / ~1-2B active, the image family upstream already quantizes, mflux ecosystem already runs it natively in MLX.
- **Command**: `python macaq_dit.py quantize --model black-forest-labs/FLUX.2-klein-4B --calibration data/diffusion/calibration.txt --output models/flux2-klein-macaq-w4a4`
- **Evaluation**: 1024-token prompt, 256 generated tokens, 3 runs; plus held-out prompt-set FID.

---

## 6b. Gate-4 Probe Strategy <!-- added via README update -->

**Purpose:** Define which FLUX.2-klein-4B DiT layers must pass a Gate-4 verification
before full W4A4 training begins. Follows the same principle as the SLQ pipeline:
probe every candidate layer first, only spend compute on layers that pass all probes.

### Gate-4 Probes

| Probe | What it checks | Pass criterion |
|-------|---------------|----------------|
| **G1: Dequant round-trip** | `mx.dequantize(packed, scales)` reconstructs the stored codes correctly | Max abs diff < 1e-5 (exact in floating point) |
| **G2: W4A4 matmul** | `mx.quantized_matmul` on a random BF16 input matches BF16 GEMM | Max abs diff < 0.5, rel. err < 0.1 |
| **G3: Scale consistency** | `pre_scale × dequantized(W)` equals the batch output (up to float tolerance) | Relative error < 1e-3 |
| **G4: Bias correctness** | Adding `bias` to the scaled output reproduces the reference | Max abs diff < 1e-4 |

### Which Layers to Probe

Probe **every** layer that will be used in the W4A4 path, not just the first:

- All 100 target layers of FLUX.2-klein-4B
  - `transformer_blocks.{i}.attn.{q,k,v,out}.weight` (60 layers)
  - `transformer_blocks.{i}.ff.{linear_in,linear_out}.weight` (20 layers)
  - `transformer_blocks.{i}.ff_context.{linear_in,linear_out}.weight` (20 layers)
  - `single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.weight` (20 layers)
  - `single_transformer_blocks.{i}.attn.to_out.weight` (20 layers)

That's 160 total layers, of which 100 are selected by the `targets_dit` selector.

**Do not skip layers.** The W4A4 path is sensitive to layer-specific scale ranges,
and a layer that fails Gate-3 (scale consistency) will produce wrong outputs even if
the raw codes are correct.

### Expected Results

| Probe | Expected pass rate | Notes |
|-------|-------------------|-------|
| G1 (dequant round-trip) | 100% | Should be exact |
| G2 (W4A4 matmul) | ~95-100% | Small numerical differences from GEMM tiling |
| G3 (scale consistency) | ~95-100% | Depends on pre_scale accuracy |
| G4 (bias correctness) | ~90-100% | Some layers may not have bias |

### Notes

- This probing strategy is used in the SLQ pipeline for the same reason: it's cheaper
  to detect failed layers than to puzzle over a model-level failure.
- The Gate-4 probes are designed to be cheap: they run on a single layer at a time
  with small random inputs.
- The full model validation (generating text/image, measuring perplexity) should only
  begin after all layers pass gates G1-G4.

---

## 7. Risks / open questions

1. **W4A4 decode may be *slower* than BF16** on M-series (no tensor-core benefit until MXFP4 GEMM wins). Report decode speed honestly; the text path's 2.1–2.6× win was weight-only (mxfp4), not W4A4.
2. **Flash/grain in flat areas**: W4A4 on adaLN projections can introduce "faint screen-door grain" — `cross_attn` and `time_embed` are exactly the skips, so the risk is concentrated in the untouched projections.
3. **Activation memory**: W4A4 activations are 4-bit, but per-block scale tensor is `in//32` × bf16 — for 4096-channel layers that's 128 KB × layers, fine; still, mid-batch W4A4 kernels need a benchmark.
4. **I2V/video**: out of this first spec; upstream diffusers handles Wan I2V separately. Add video as a second family after image is stable.
5. **Transformer vs VAE**: the VAE stays in source precision (as upstream does). Confirm the DiT loader does not overwrite the VAE path.
