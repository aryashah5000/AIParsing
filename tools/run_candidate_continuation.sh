#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
export PYTORCH_NO_CUDA_MEMORY_CACHING=1
export PYTORCH_NO_HIP_MEMORY_CACHING=1
exec /home/arya/miniconda3/envs/aiparsing-rocm/bin/python -u tools/continue_candidate.py "$@"
