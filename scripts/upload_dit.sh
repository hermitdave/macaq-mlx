#!/usr/bin/env bash
# ==============================================================================
# upload_dit.sh — Upload a quantized DiT checkpoint to HuggingFace
#
# Usage
#   bash upload_dit.sh \\
#       --repo-name hermitdave/FLUX.2-klein-4B-MLX-MACaQ-4.25bpw \\
#       --local-dir output/flux2-klein-w4a4-gates \\
#       --token <HF_TOKEN>
#
# Requirements
#   huggingface_hub (pip install huggingface_hub)
#   HF_TOKEN (HuggingFace access token — required)
#
# This script:
#   1. Validates the local directory
#   2. Creates the HF repo if not exists
#   3. Uploads all files (safetensors, packed weights, scales, manifest)
# ==============================================================================
set -euo pipefail

REPO_NAME=""
LOCAL_DIR=""
HF_TOKEN=""

usage() {
  echo "Usage: $0 [options]"
  echo "Options:"
  echo "  --repo-name REPO      HF repo name (e.g. hermitdave/FLUX.2-klein-4B-MLX-MACaQ-4.25bpw)"
  echo "  --local-dir DIR       Local directory with the quantized checkpoint"
  echo "  --token TOKEN         HuggingFace access token (or set HF_TOKEN env var)"
  echo "  -h, --help            Show this help"
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-name) REPO_NAME="$2"; shift 2;;
    --local-dir) LOCAL_DIR="$2"; shift 2;;
    --token) HF_TOKEN="$2"; shift 2;;
    -h|--help) usage;;
    *) echo "Unknown arg: $1"; usage >&2;;
  esac
done

# Validate args
if [[ -z "$REPO_NAME" ]]; then echo "ERROR: --repo-name required"; exit 1; fi
if [[ -z "$LOCAL_DIR" ]]; then echo "ERROR: --local-dir required"; exit 1; fi
if [[ -z "$HF_TOKEN" ]]; then
  echo "ERROR: --token required or set HF_TOKEN env var"
  exit 1
fi

# Validate local dir
if [[ ! -d "$LOCAL_DIR" ]]; then
  echo "ERROR: Local dir not found: ${LOCAL_DIR}"; exit 1
fi

# Count files to upload
TOTAL_FILES=$(find "$LOCAL_DIR" -type f | wc -l)
TOTAL_SIZE=$(du -sh "$LOCAL_DIR" | cut -f1)
echo "=== Uploading to HF ==="
echo "  Repo:     ${REPO_NAME}"
echo "  Local dir: ${LOCAL_DIR} ($(du -sh "$LOCAL_DIR" | cut -f1))"
echo "  Files:     ${TOTAL_FILES}"
echo ""

# Create repo if not exists
echo "--- Creating repo (if needed) ---"
huggingface-cli repo create --repo-type model "${REPO_NAME}" \
  --token "${HF_TOKEN}"

# Upload all files
echo "--- Uploading files ---"
huggingface-cli upload --repo-type model \
  --token "${HF_TOKEN}" \
  "${REPO_NAME}" \
  "${LOCAL_DIR}"

echo ""
echo "=== Upload complete ==="
