#!/usr/bin/env bash
set -euo pipefail
cd /app
export U1_ROOT="${U1_ROOT:-/app}"
export U1_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export U1_PYTHON="${U1_PYTHON:-python}"

if [[ "${U1_ROLE:-studio}" == model ]]; then
  model="${U1_MODEL_GGUF:-}"
  if [[ -z "$model" || ! -f "$model" ]]; then
    echo "Mount a local GGUF and set U1_MODEL_GGUF" >&2
    exit 2
  fi
  exec llama-server --model "$model" --host 127.0.0.1 --port "${U1_MODEL_PORT:-8080}" --jinja
fi

python pod/discover.py --save >/tmp/u1-discover.json || true
exec python pod/app.py
