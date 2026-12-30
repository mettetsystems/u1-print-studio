#!/usr/bin/env bash
# Container entrypoint for localhost/u1-design-local:offline.
# Role: either serve a mounted GGUF with llama-server, or start the pod studio.
# Invoked as ENTRYPOINT in pod/Containerfile. pod/run.sh starts the image via
# `podman play kube` or `kubectl apply` of pod/pod.generated.yaml, which
# pod/install.sh writes. The studio container uses the default U1_ROLE=studio.
# When install.sh finds a GGUF and no live endpoint, it adds a second container
# with U1_ROLE=model and U1_MODEL_GGUF=/models/model.gguf.
# Offline flags keep Hugging Face and Transformers from fetching at runtime.
# U1_PYTHON defaults to python; pod/agent.py uses it when launching MCP servers.
set -euo pipefail
cd /app
export U1_ROOT="${U1_ROOT:-/app}"
export U1_OFFLINE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export U1_PYTHON="${U1_PYTHON:-python}"

# Model sidecar: require a real GGUF path, then replace this process with
# llama-server on loopback. --jinja enables the chat template from the GGUF.
# Default port 8080 matches discover.py's llama.cpp probe, not the host vLLM
# port 8081 used by model_boot.py.
if [[ "${U1_ROLE:-studio}" == model ]]; then
  model="${U1_MODEL_GGUF:-}"
  if [[ -z "$model" || ! -f "$model" ]]; then
    echo "Mount a local GGUF and set U1_MODEL_GGUF" >&2
    exit 2
  fi
  exec llama-server --model "$model" --host 127.0.0.1 --port "${U1_MODEL_PORT:-8080}" --jinja
fi

# Studio role: refresh pod/runtime.json from inside the container. Failure is
# ignored so a missing endpoint does not block the UI. Then exec pod/app.py,
# which serves the studio on U1_POD_PORT (Containerfile default 47832).
python pod/discover.py --save >/tmp/u1-discover.json || true
exec python pod/app.py
