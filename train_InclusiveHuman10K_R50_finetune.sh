#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx1201}"
export AMD_SERIALIZE_KERNEL="${AMD_SERIALIZE_KERNEL:-3}"
export HIP_LAUNCH_BLOCKING="${HIP_LAUNCH_BLOCKING:-1}"
GPUS="${GPUS:-1}"

if [[ -z "${CONDA_PREFIX:-}" || "${CONDA_DEFAULT_ENV:-}" != "aiparsing-rocm" ]]; then
  echo "Activate the aiparsing-rocm environment before training." >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python -m torch.distributed.launch \
  --nproc_per_node="$GPUS" \
  tools/train_net.py \
  --config-file configs/InclusiveHuman10K/IH10K_AIParsing_R50_finetune.yaml \
  "$@"
