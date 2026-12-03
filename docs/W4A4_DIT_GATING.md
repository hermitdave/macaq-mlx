# W4A4 DiT Gate-4 Probe Strategy

**Purpose:** Define which FLUX.2-klein-4B DiT layers must pass a Gate-4 verification
before full W4A4 training begins. Follows the same principle as the SLQ pipeline:
probe every candidate layer first, only spend compute on layers that pass all probes.

---

## Gate-4 Probes

Each DiT linear layer undergoes four independent checks after MXFP4 storage:

| Probe | What it checks | Pass criterion |
|-------|---------------|----------------|
| **G1: Dequant round-trip** | `mx.dequantize(packed, scales)` reconstructs the stored codes correctly | Max abs diff < 1e-5 (exact in floating point) |
| **G2: W4A4 matmul** | `mx.quantized_matmul` on a random BF16 input matches BF16 GEMM | Max abs diff < 0.5, rel. err < 0.1 |
| **G3: Scale consistency** | `pre_scale × dequantized(W)` equals the batch output (up to float tolerance) | Relative error < 1e-3 |
| **G4: Bias correctness** | Adding `bias` to the scaled output reproduces the reference | Max abs diff < 1e-4 |

---

## Which Layers to Probe

Probe **every** layer that will be used in the W4A4 path, not just the first one:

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

---

## Gating Procedure

```python
import mlx.core as mx
import numpy as np

def gate_layer(layer_name, W_packed, W_scales, pre_scale_bytes, bias_bytes, ref_output):
    """Run all four probes and return pass/fail."""
    # G1: Dequant round-trip
    W_packed_ = mx.array(W_packed, dtype=mx.uint32)
    W_scales_ = mx.array(W_scales, dtype=mx.uint8)
    W_dequant = mx.dequantize(W_packed_, W_scales_)
    g1_diff = mx.max(mx.abs(W_dequant - ref_dequantized)).item()
    if g1_diff > 1e-5:
        return False, f"G1 failed: {g1_diff}"

    # G2: W4A4 matmul
    x = mx.random.normal((1, 512, 3072), dtype=mx.bfloat16)
    y_quant = mx.quantized_matmul(x, W_dequant)
    y_ref = mx.dot(x, ref_output)  # BF16 reference
    g2_diff = mx.max(mx.abs(y_quant.astype(mx.float32) - y_ref)).item()
    if g2_diff > 0.5:
        return False, f"G2 failed: {g2_diff}"

    # G3: Scale consistency
    scaled = y_ref * pre_scale
    if bias_bytes is not None:
        scaled = scaled + bias
    g3_err = mx.max(mx.abs(scaled - ref_output)).item() / mx.max(mx.abs(ref_output)).item()
    if g3_err > 1e-3:
        return False, f"G3 failed: {g3_err}"

    # G4: Bias correctness
    if bias_bytes is not None:
        y_bias = scaled + bias.astype(mx.bfloat16)
        g4_diff = mx.max(mx.abs(y_bias - ref_output)).item()
        if g4_diff > 1e-4:
            return False, f"G4 failed: {g4_diff}"

    return True, "all gates passed"
```

Run all probes before spending compute on model-level tests. Layers that fail any gate
should be flagged for manual inspection (likely a bug in the storage layer or a
layer-specific outlier).

---

## Expected Results

| Probe | Expected pass rate | Notes |
|-------|-------------------|-------|
| G1 (dequant round-trip) | 100% | Should be exact |
| G2 (W4A4 matmul) | ~95-100% | Small numerical differences from GEMM tiling |
| G3 (scale consistency) | ~95-100% | Depends on pre_scale accuracy |
| G4 (bias correctness) | ~90-100% | Some layers may not have bias |

Layers that consistently fail G3-G4 across multiple checkpoints indicate a storage
or reshaping bug, not a quantization quality issue.

---

## Notes

- This probing strategy is used in the SLQ pipeline for the same reason: it's cheaper
  to detect failed layers than to puzzle over a model-level failure.
- The Gate-4 probes are designed to be cheap: they run on a single layer at a time
  with small random inputs.
- The full model validation (generating text/image, measuring perplexity) should only
  begin after all layers pass gates G1-G4.
