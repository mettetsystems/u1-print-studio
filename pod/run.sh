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
print(json.loads(sandbox.read_text())["mode"] if sandbox.is_file() else "unknown")
PY

if ! curl -sf "http://127.0.0.1:${U1_PIPELINE_PORT:-47833}/status" >/dev/null; then
  python3 "$ROOT/pipeline_service.py" >/tmp/u1-pipeline.log 2>&1 &
  echo $! > /tmp/u1-pipeline.pid
fi
if ! curl -sf "http://127.0.0.1:${U1_IMAGE_PORT:-47834}/status" >/dev/null; then
  python3 "$ROOT/image_service.py" >/tmp/u1-image.log 2>&1 &
  echo $! > /tmp/u1-image.pid
fi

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
