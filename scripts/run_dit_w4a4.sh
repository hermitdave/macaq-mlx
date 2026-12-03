#!/usr/bin/env bash
# ==============================================================================
# run_dit_w4a4.sh — Reusable W4A4-DiT quantization for diffusion transformers
#
# Re-runs the MACaQ W4A4-DiT pipeline on ANY diffusion transformer checkpoint.
# Pipeline (from macaq_dit.py):
#   1. Load base model (HF Diffusers, BF16/FP16)
#   2. Select DiT linear layers (transformer_blocks / single_transformer_blocks)
#   3. Capture activation Hessians on calibration prompts (PyTorch-based)
#   4. Compute D1 pre-scale t = w_std^alpha / act_rms^(1-alpha)
#   5. Rotate weights into 32-block Walsh-Hadamard basis
#   6. Quantize to MXFP4 (packed E2M1 codes + E8M0 block scales)
#   7. Flip-Refinement (greedy coordinate descent on E2M1 codes) — optional
#   8. Save safetensors + macaqr.json manifest
#
# Output layout:
#   models/<model>/transformer/     # BF16 model (reference)
#   models/<model>/quants/          # Working dir: W_packed, W_scales, pre_scale
#   output/flux2-klein-w4a4/        # Final: safetensors + macaq.json manifest
#
# Usage
#   bash run_dit_w4a4.sh \\
#       --model black-forest-labs/FLUX.2-klein-4B \\
#       --calibration data/calibration.txt \\
#       --bf16-dir models/FLUX.2-klein-4B-BF16/transformer \\
#       --quant-dir models/FLUX.2-klein-4B-BF16/quants \\
#       --output output/flux2-klein-w4a4 \\
#       --calib-tokens 50000 --flips 256 --group-size 32
#
# Requirements
#   mlx 0.32.x       (pip install "mlx>=0.32.0,<0.33.0")
#   mlx-lm 0.31.x    (pip install "mlx-lm>=0.31.0,<0.32.0")
#   diffusers 0.37   (pip install "diffusers>=0.37.0,<0.38.0")
#   torch            (any recent)
#   transformers     (git+https://github.com/huggingface/transformers)
#
# Author: hermitdave (HF: hermitdave)
# ==============================================================================
set -euo pipefail

# ---------------------------------------------------------------- defaults
MODEL="black-forest-labs/FLUX.2-klein-4B"
CALIBRATION="data/calibration.txt"
BF16_DIR="models/FLUX.2-klein-4B-BF16/transformer"
QUANT_DIR="models/FLUX.2-klein-4B-BF16/quants"
OUTPUT="output/flux2-klein-w4a4"
CALIB_TOKENS=50000
FLIPS=256
GROUP_SIZE=32
PYTHONPATH=${PYTHONPATH:-"${PWD}"}

# ------------------------------------------------------ parse args
usage() {
  echo "Usage: $0 [options]"
  echo "Options:"
  echo "  --model MODEL        HF model ID (e.g. 'black-forest-labs/FLUX.2-klein-4B')"
  echo "  --calibration FILE   Calibration prompts file"
  echo "  --bf16-dir DIR       Local BF16 model directory (e.g. models/<model>/transformer/)"
  echo "  --quant-dir DIR      Quantization working directory (default: models/<model>/quants/)"
  echo "  --output DIR         Final output directory (default: output/<model-name>)"
  echo "  --calib-tokens N     Number of calibration tokens (default: 50000)"
  echo "  --flips N            Flip-refinement sweeps (default: 256)"
  echo "  --group-size N       Quantization group size (default: 32)"
  echo "  -h, --help           Show this help"
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)           MODEL="$2"; shift 2;;
    --calibration)     CALIBRATION="$2"; shift 2;;
    --bf16-dir)        BF16_DIR="$2"; shift 2;;
    --quant-dir)       QUANT_DIR="$2"; shift 2;;
    --output)          OUTPUT="$2"; shift 2;;
    --calib-tokens)    CALIB_TOKENS="$2"; shift 2;;
    --flips)           FLIPS="$2"; shift 2;;
    --group-size)      GROUP_SIZE="$2"; shift 2;;
    -h|--help)         usage;;
    *) echo "Unknown arg: $1"; usage >&2;;
  esac
done

# ------------------------------------------------------ sanity checks
echo "=== Checking dependencies ==="
for bin in python3 pip3; do
  if ! command -v "$bin" &>/dev/null; then
    echo "ERROR: $bin not found"; exit 1
  fi
done

PYTHON="${PYTHON:-$(command -v python3)}"
echo "  python3: $PYTHON"

# Vendor venv if available (prefer the puzzle venv)
VENV="${VENV:-${HOME}/Projects/ml/venvs/puzzle}"
if [[ -x "${VENV}/bin/python" ]]; then
  echo "  Using venv: $VENV"
  PYTHON="${VENV}/bin/python"
else
  echo "  WARNING: Using system python (venv not found at ${VENV})"
fi

# Check key imports
"${PYTHON}" -c "import mlx.core, mlx.nn, diffusers, torch, transformers" \
  || { echo "ERROR: Missing required packages"; exit 1; }

# Check BF16 model exists
if [[ ! -d "${BF16_DIR}" ]]; then
  echo "ERROR: BF16 model dir not found: ${BF16_DIR}"
  echo "  Run: git lfs pull from models/<your-model>-BF16/ or download from HF"
  exit 1
fi
echo "  BF16 model: ${BF16_DIR}"

# Check calibration file
if [[ -f "${CALIBRATION}" ]]; then
  echo "  Calibration file: ${CALIBRATION}"
else
  echo "ERROR: Calibration file not found: ${CALIBRATION}"
  exit 1
fi

# ------------------------------------------------------ run pipeline
echo ""
echo "=== Running W4A4-DiT quantization ==="
echo "  Model:        ${MODEL}"
echo "  BF16 model:   ${BF16_DIR}"
echo "  Quantization: ${QUANT_DIR}"
echo "  Output:       ${OUTPUT} (calib=${CALIB_TOKENS} tokens, flips=${FLIPS}, group_size=${GROUP_SIZE})"
echo ""

mkdir -p "${OUTPUT}"

"${PYTHON}" -u macaq_dit.py \\
  --model "${MODEL}" \\
  --bf16-dir "${BF16_DIR}" \\
  --calibration "${CALIBRATION}" \\
  --quant-dir "${QUANT_DIR}" \\
  --output "${OUTPUT}" \\
  --calib-tokens "${CALIB_TOKENS}" \\
  --flips "${FLIPS}" \\
  --group-size "${GROUP_SIZE}" \\
  2>&1 | tee "${OUTPUT}/quantization.log"

echo ""
echo "=== Pipeline complete ==="
echo "  Working dir: ${QUANT_DIR}"
echo "  Final out:   ${OUTPUT}"
echo "  Artifacts:"
echo "    ${QUANT_DIR}/*.W_packed     (100 files, MXFP4 E2M1 codes)"
echo "    ${QUANT_DIR}/*.W_scales     (100 files, E8M0 block scales)"
echo "    ${QUANT_DIR}/*.pre_scale    (100 files, D1 channel scale)"
echo "    ${OUTPUT}/macaq.json        (manifest)"
echo ""
echo "  To finalize: cp -r ${QUANT_DIR}/* ${OUTPUT}/"
echo ""

exit 0
