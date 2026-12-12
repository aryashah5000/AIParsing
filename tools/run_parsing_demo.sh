#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
exec /home/arya/miniconda3/envs/aiparsing-rocm/bin/python -u tools/serve_parsing_demo.py "$@"
