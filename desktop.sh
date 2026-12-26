#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  gpu=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/RTX 5090/ {print $2;exit}')
  if [[ -z "$gpu" ]]; then echo 'No 5090 found. Set CUDA_VISIBLE_DEVICES explicitly.' >&2; exit 1; fi
  export CUDA_VISIBLE_DEVICES="$gpu"
fi
case "${1:-studio}" in
  studio) exec .venv/bin/python studio.py ;;
  mcp) exec .venv/bin/python pipeline.py --mcp ;;
  setup) bash setup.sh && bash setup-text.sh ;;
  *) echo 'Use setup, studio or mcp'; exit 2 ;;
esac
