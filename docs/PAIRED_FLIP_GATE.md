# Real-Hessian + PPL gate: paired vs single E2M1 flips

Date: 2026-11-30. Model: LFM3-1.7B (24 hybrid layers, 153 mxfp4 linears,
group_size 32, 4.253 bpw). M3 Max 64 GB, MLX 0.32.3.

## Question

Does upstream-style paired E2M1 flipping improve real model quality over our
production single-flip refiner? Earlier synthetic-Hessian probes showed no
gain, so this gate uses the real 200K-token calibration Hessian and full
WikiText-2 PPL.

## Protocol (identical for both arms)

- Base: locally rebuilt mxfp4/g32 from `LFM3-1.7B-MLX-BF16` via
  `~/Projects/ml/scripts/build_lfm3_mxfp4_base.py` (153 modules, 4.253 bpw).
- Calibration: 200,000 WikiText-2 train tokens, seq_len 512, batch 4,
  ridge 1.0, exponent offsets (-1,0,1), 256 flips, group size 24.
- One shared Hessian cache for both arms:
  `~/Projects/ml/models/LFM3-1.7B-MLX-BF16/work/hess/tok200000_seq512`
  (153 layer files + meta.json). Cache reuse verified by the refiner log.
- Evaluation: `eval_ppl.py`, WikiText-2 test, 256 rows x 512 tokens =
  130,816 scored tokens, batch 8, no chat template, no BOS.
- Both arms refined and scored sequentially, never concurrently.

## Control checks

| Check | Result |
| :-- | :-- |
| Rebuilt base PPL | 45.5005 +/- 0.4455 — matches recorded 45.50 exactly |
| Single-arm PPL | 35.4715 +/- 0.3360 — matches published 35.472 exactly |
| Unpack self-check vs `mx.dequantize` | max diff 0.000e+00 on both arms |
| Hessian objective start | identical for both arms (1.569317e+08) |

The harness and the rebuilt base therefore reproduce the historical protocol;
this is not a comparison against a differently measured baseline.

## Measured results

| Arm | Hessian reduction | Mean sweeps | Refine wall time | PPL |
| :-- | --: | --: | --: | --: |
| Single flip (production) | 32.5% | 252.9 / 256 | 481 s | **35.4715 +/- 0.3360** |
| Paired flip, topk=8 | 32.6% | 197.0 / 256 | 508 s | 35.8143 +/- 0.3402 |

BF16 reference from the same published harness: 30.839 +/- 0.289 (not re-run;
the two controls above validate comparability).

### Paired token-level test (per-token NLL retained)

Mean NLL single 3.56873008, paired 3.57834746.
Difference (paired - single) = +0.00961738 nats/token,
paired SE = 0.00105513 over 130,816 tokens, z = +9.115,
two-sided p = 7.9e-20. Delta PPL = +0.3428 (paired is ~0.97% worse).

Per-token losses archived:
`~/Projects/ml/scripts/lfm3_paired_gate_{single,paired}.npy`.

## Interpretation

- Paired moves converge in ~22% fewer sweeps but cost more per sweep: total
  refinement wall time was 508 s vs 481 s, i.e. slower, not faster.
- The training Hessian objective is effectively identical (32.6% vs 32.5%),
  and real PPL is significantly worse. This reproduces the synthetic-Hessian
  finding with a proper calibration Hessian.
- Mechanism explanation: E2M1 has no parity constraint linking code flips, so
  ±1 single moves already span the space. Paired moves add no new optimum and
  make greedy descent take a slightly different, slightly worse path.

## Verdict

**Reject the paired-flip change. Do not port it.** The gate is decisive:
no quality gain, slower refinement, and a statistically significant PPL
regression under the exact production protocol.

Caveats: one base model and one calibration seed; WikiText-2 is likely in
pretraining data so absolute PPL is optimistic (comparison is within-family
only); KL/top-1 and zero-shot accuracy were not measured because PPL already
separates the arms decisively.

## Artifacts

- Base builder: `~/Projects/ml/scripts/build_lfm3_mxfp4_base.py`
- Paired refiner variant: `~/Projects/ml/scripts/macaq_refine_paired.py`
- Per-token NLL evaluator: `~/Projects/ml/scripts/paired_ppl_nll.py`
- Logs: `~/Projects/ml/scripts/macaq_{single,paired}_real_hessian.log`
- Checkpoints: `~/Projects/ml/models/LFM3-1.7B-MLX-mxfp4{,-single}`.
  The rejected `-paired` checkpoint (894 MB) was removed after this gate;
  the retained per-token NLL arrays are sufficient to reproduce the test.
