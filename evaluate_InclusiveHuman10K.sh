#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
CHECKPOINT="${1:?Usage: $0 /path/to/checkpoint.pth [split]}"
SPLIT="${2:-val}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/InclusiveHuman10K_eval}"

rm -rf "$OUTPUT_DIR/test" "$OUTPUT_DIR/inference"
total_images="$(conda run --no-capture-output -n aiparsing-rocm python - "$SPLIT" <<'PY'
import json
import sys
print(len(json.load(open(f"InclusiveHuman-10K/annotations/{sys.argv[1]}.json"))["images"]))
PY
)"
for ((start=0; start<total_images; start+=100)); do
  end=$((start + 100))
  conda run -n aiparsing-rocm bash -lc \
    "cd '$PWD' && export PYTHONPATH='$PWD' PYTORCH_ROCM_ARCH=gfx1201 AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1 && \
     python tools/test_net_parsing.py --range '$start' '$end' \
       --config-file configs/InclusiveHuman10K/IH10K_AIParsing_R50_finetune.yaml \
       MODEL.WEIGHT '$CHECKPOINT' DATALOADER.NUM_WORKERS 0 \
       TEST.IMS_PER_BATCH 1 DATASETS.TEST '(\"InclusiveHuman10K_${SPLIT}\",)' OUTPUT_DIR '$OUTPUT_DIR'"
done

conda run -n aiparsing-rocm python tools/evaluate_inclusivehuman_miou.py \
  --predictions "$OUTPUT_DIR/inference/InclusiveHuman10K_${SPLIT}/parsing_predict" \
  --annotations "InclusiveHuman-10K/annotations/${SPLIT}.json"
