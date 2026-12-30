#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
POD="${U1_POD_NAME:-u1-design-local}"
YAML="$ROOT/pod/pod.generated.yaml"

if [[ ! -f "$YAML" ]]; then
  echo "Run make install first." >&2
  exit 1
fi

if [[ "${U1_DEV:-}" == "1" ]]; then
  export U1_DEV=1
  export U1_IMAGE_SIZE="${U1_IMAGE_SIZE:-512}"
  export U1_DRAFT_COUNT="${U1_DRAFT_COUNT:-3}"
  export U1_LLAMA_CTX="${U1_LLAMA_CTX:-8192}"
  echo "Developer mode: Qwen2.5-7B-Instruct, 512 px Flux drafts, 3 images per draft"
fi

echo "Stopping leftover studio services before start"
bash "$ROOT/pod/stop.sh"

echo "Preparing the pod sandbox for a local model or a frontier model"
python3 "$ROOT/pod/model_boot.py"
python3 - "$ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
yaml_path = root / "pod/pod.generated.yaml"
text = yaml_path.read_text()
frontier = root / ".u1-frontier.json"
sandbox = root / "pod/sandbox.json"
extra_mounts = []
extra_vols = []
if frontier.is_file() and "mountPath: /app/.u1-frontier.json" not in text:
    extra_vols.append(f"        - name: frontier\n          hostPath:\n            path: {frontier}\n            type: File")
    extra_mounts.append("        - name: frontier\n          mountPath: /app/.u1-frontier.json")
if sandbox.is_file() and "mountPath: /app/pod/sandbox.json" not in text:
    extra_vols.append(f"        - name: sandbox\n          hostPath:\n            path: {sandbox}\n            type: File")
    extra_mounts.append("        - name: sandbox\n          mountPath: /app/pod/sandbox.json")
data = root / "data"
data.mkdir(parents=True, exist_ok=True)
if "mountPath: /app/data" not in text:
    extra_vols.append(f"        - name: data\n          hostPath:\n            path: {data}\n            type: DirectoryOrCreate")
    extra_mounts.append("        - name: data\n          mountPath: /app/data")
if extra_mounts:
    text = text.replace("    volumeMounts:\n", "    volumeMounts:\n" + "\n".join(extra_mounts) + "\n", 1)
    text = text.replace("  volumes:\n", "  volumes:\n" + "\n".join(extra_vols) + "\n", 1)
    yaml_path.write_text(text)
sandbox_data = json.loads(sandbox.read_text()) if sandbox.is_file() else {}
endpoint = sandbox_data.get("endpoint") or ""
if endpoint:
    text = yaml_path.read_text()
    text = text.replace('value: "http://127.0.0.1:8081"', f'value: "{endpoint}"', 1)
    if f'value: "{endpoint}"' not in text:
        import re
        text = re.sub(r'(name: U1_MODEL_URL\n\s+value: )".*?"', rf'\1"{endpoint}"', text, count=1)
    yaml_path.write_text(text)
print(sandbox_data.get("mode") or "unknown")
PY

start_service() {
  local url="$1" pidfile="$2" logfile="$3" script="$4"
  if curl -sf "$url" >/dev/null; then
    return 0
  fi
  if [[ -f "$pidfile" ]]; then
    kill "$(tr -d '[:space:]' < "$pidfile")" >/dev/null 2>&1 || true
    rm -f "$pidfile"
  fi
  setsid python3 "$ROOT/$script" >"$logfile" 2>&1 < /dev/null &
  echo $! > "$pidfile"
  for _ in $(seq 1 50); do
    if curl -sf "$url" >/dev/null; then
      return 0
    fi
    sleep 0.2
  done
  echo "Service $script did not become ready. See $logfile" >&2
  return 1
}

start_service "http://127.0.0.1:${U1_PIPELINE_PORT:-47833}/status" /tmp/u1-pipeline.pid /tmp/u1-pipeline.log pipeline_service.py
start_service "http://127.0.0.1:${U1_IMAGE_PORT:-47834}/status" /tmp/u1-image.pid /tmp/u1-image.log image_service.py
start_service "http://127.0.0.1:${U1_GPU_PORT:-47835}/status" /tmp/u1-gpu-coord.pid /tmp/u1-gpu-coord.log gpu_coord.py

if command -v podman >/dev/null; then
  podman pod rm -f "$POD" >/dev/null 2>&1 || true
  podman play kube "$YAML"
  echo "U1 local skill pod: http://127.0.0.1:47832"
  exit 0
fi

if command -v kubectl >/dev/null; then
  kubectl delete pod "$POD" --ignore-not-found >/dev/null
  kubectl apply -f "$YAML"
  echo "Applied $POD. Open http://127.0.0.1:47832 after the studio container is ready."
  exit 0
fi

echo "Need Podman or kubectl to start the pod." >&2
exit 1
