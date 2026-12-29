#!/usr/bin/env bash
set -euo pipefail
POD="${U1_POD_NAME:-u1-design-local}"
if command -v podman >/dev/null; then
  podman pod rm -f "$POD" >/dev/null 2>&1 || true
fi
if command -v kubectl >/dev/null; then
  kubectl delete pod "$POD" --ignore-not-found >/dev/null 2>&1 || true
fi
if [[ -f /tmp/u1-vllm.pid ]]; then
  kill "$(cat /tmp/u1-vllm.pid)" >/dev/null 2>&1 || true
  rm -f /tmp/u1-vllm.pid
fi
if [[ -f /tmp/u1-gpu-coord.pid ]]; then
  kill "$(cat /tmp/u1-gpu-coord.pid)" >/dev/null 2>&1 || true
  rm -f /tmp/u1-gpu-coord.pid
fi
echo "Stopped $POD"
