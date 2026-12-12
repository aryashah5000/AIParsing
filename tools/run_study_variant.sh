#!/usr/bin/env bash
# Preserve the original runner/source hashes and use a separate directory per arm.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -lt 3 ]]; then
  echo "Usage: bash tools/run_study_variant.sh {baseline|weighting_only|balance_only} --plan PLAN.json [--resume]" >&2
  exit 2
fi
variant="$1"
shift
case "$variant" in
  baseline|weighting_only|balance_only) ;;
  *) echo "Expected baseline, weighting_only, or balance_only" >&2; exit 2 ;;
esac
if [[ "$1" != --plan || ! -f "$2" ]]; then
  echo "Supply an existing explicit --plan JSON file" >&2
  exit 2
fi
study_plan="$2"
shift 2
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --resume ) ]]; then
  echo "Only --resume may follow the plan; variant/output are fixed" >&2
  exit 2
fi
export PYTHONPATH=.
export PYTORCH_NO_CUDA_MEMORY_CACHING=1
export PYTORCH_NO_HIP_MEMORY_CACHING=1
exec /home/arya/miniconda3/envs/aiparsing-rocm/bin/python -u tools/run_fresh_study.py \
  --mode train --variant "$variant" --plan "$study_plan" \
  --output "checkpoints/fresh_study_seed103/no_cache_${variant}" "$@"
