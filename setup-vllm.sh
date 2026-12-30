#!/usr/bin/env bash
# vLLM environment for the load/unload image endpoint and optional Qwen serving.
# Role: create .vllm, install vllm, vllm-omni, and vllm-gguf-plugin.
# Invoked by `make setup-vllm`, by pod/install.sh when the wizard selects vLLM,
# and by pod/model_boot.py start_vllm() if .vllm/bin/vllm is missing at pod start.
# python311.sh supplies the interpreter. image_service.py prefers this env when
# it exists. model_boot.py looks for .vllm/bin/vllm to serve Qwen3-32B GGUF.
# PIP_DEFAULT_TIMEOUT and PIP_RETRIES default high for large wheels.
set -euo pipefail
cd "$(dirname "$0")"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
export PIP_RETRIES="${PIP_RETRIES:-10}"

PYTHON="$(bash python311.sh)"
"$PYTHON" -m venv .vllm
source .vllm/bin/activate

# Upgrade packaging tools first; vLLM pulls a large CUDA dependency set.
python -m pip install -U pip wheel
python -m pip install vllm vllm-omni vllm-gguf-plugin

# Print the vllm console script path from the activated venv (may be empty if
# the install layout differs). Does not start a server.
python - <<'PY'
import shutil
print("vllm", shutil.which("vllm"))
PY
echo "vLLM environment is ready. Start the image endpoint with make image."
