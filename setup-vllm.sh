#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
export PIP_RETRIES="${PIP_RETRIES:-10}"
PYTHON="$(bash python311.sh)"
"$PYTHON" -m venv .vllm
source .vllm/bin/activate
python -m pip install -U pip wheel
python -m pip install vllm vllm-omni vllm-gguf-plugin
python - <<'PY'
import shutil
print("vllm", shutil.which("vllm"))
PY
echo "vLLM environment is ready. Start the image endpoint with make image."
