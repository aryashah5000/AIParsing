#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${AIPARSING_INCLUSIVE_ROOT:-}" ]]; then
  echo "Set AIPARSING_INCLUSIVE_ROOT to the InclusiveHuman-10k root." >&2
  exit 2
fi

python tools/test_net_parsing.py \
  --config-file configs/InclusiveHuman10k/InclusiveHuman10k_AIParsing_R101_75epoch.yaml \
  "$@"
