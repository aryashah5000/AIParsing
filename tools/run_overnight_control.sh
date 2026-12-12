#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
export PYTORCH_NO_CUDA_MEMORY_CACHING=1
export PYTORCH_NO_HIP_MEMORY_CACHING=1
exec /home/arya/miniconda3/envs/aiparsing-rocm/bin/python -u tools/run_fresh_study.py \
  --mode train --variant baseline \
  --plan configs/studies/ih10k_fresh_seed103.no_cache.overnight.json \
  --output checkpoints/fresh_study_seed103/no_cache_baseline "$@"
