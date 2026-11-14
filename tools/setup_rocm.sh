#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-aiparsing-rocm}"
PYTORCH_ROCM_INDEX_URL="${PYTORCH_ROCM_INDEX_URL:-https://download.pytorch.org/whl/rocm7.1}"

if ! conda env create -f AIParsing_rocm.yaml -n "$ENV_NAME"; then
    conda env update -f AIParsing_rocm.yaml -n "$ENV_NAME"
fi
conda run -n "$ENV_NAME" python -m pip install \
    --index-url "$PYTORCH_ROCM_INDEX_URL" \
    torch torchvision torchaudio
conda run -n "$ENV_NAME" python -m pip install -e .

echo "ROCm environment '$ENV_NAME' is ready."
echo "If the wheel index does not match your installed ROCm runtime, set"
echo "PYTORCH_ROCM_INDEX_URL before rerunning this script."
