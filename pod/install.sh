#!/usr/bin/env bash
# make install wizard: image, local models, and optional GPU components.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

IMAGE="${U1_POD_IMAGE:-localhost/u1-design-local:offline}"
RUNTIME=""
if command -v podman >/dev/null; then
  RUNTIME=podman
elif command -v docker >/dev/null; then
  RUNTIME=docker
else
  echo "Install Podman or Docker to build the local pod image." >&2
  exit 1
fi

ask() {
  local prompt="$1" default="$2" reply=""
  if [[ ! -t 0 || "${U1_INSTALL_YES:-}" == 1 ]]; then
    echo "$default"
    return
  fi
  read -r -p "$prompt [$default] " reply || true
  echo "${reply:-$default}"
}

yesno() {
  local answer
  answer="$(ask "$1" "$2")"
  [[ "$answer" =~ ^[Yy] ]]
}

echo "U1 Print Studio install wizard"
echo "This builds the local skill image, seeks model endpoints, and can install GPU components."
echo

echo "Seeking local model endpoints"
python3 pod/discover.py --save || true

GPU_REPORT="$(python3 - <<'PY'
from gpu_assign import assign, sufficient
info = assign()
gpus = info.get("gpus") or []
print("sufficient" if sufficient(gpus) else "insufficient")
if not gpus:
    print("No NVIDIA GPU detected")
else:
    for gpu in gpus:
        print(f"{gpu['name']} ({gpu['memory_mb']} MB)")
PY
)"
GPU_OK="$(printf '%s\n' "$GPU_REPORT" | head -n 1)"
echo "Detected GPUs:"
printf '%s\n' "$GPU_REPORT" | tail -n +2
echo

INSTALL_GPU=0
INSTALL_TEXT=0
INSTALL_IMAGE=0
INSTALL_PARTS=0
INSTALL_VLLM=0

if [[ "${U1_INSTALL_GPU:-}" == 0 ]]; then
  echo "GPU component install skipped by U1_INSTALL_GPU=0"
elif [[ "$GPU_OK" == sufficient ]]; then
  if yesno "Install GPU components for text-to-image, 3D reconstruction, PartCrafter and vLLM?" "Y"; then
    INSTALL_GPU=1
    yesno "  Install text-to-image environment?" "Y" && INSTALL_TEXT=1
    yesno "  Install image-to-3D environment and TripoSR weights?" "Y" && INSTALL_IMAGE=1
    yesno "  Install PartCrafter and its weights?" "Y" && INSTALL_PARTS=1
    yesno "  Install vLLM-Omni for the load/unload image endpoint?" "Y" && INSTALL_VLLM=1
  fi
else
  echo "Local VRAM is not sufficient for the GPU pipeline. The skill will use code-to-3D."
fi

ORCA_HOST=""
if [[ -n "${ORCA_BIN:-}" && -x "${ORCA_BIN}" ]]; then
  ORCA_HOST="$ORCA_BIN"
else
  ORCA_HOST="$(find "$HOME/.local" "$HOME/Applications" /opt /usr/local -type f \( -iname 'orca-slicer' -o -iname 'Snapmaker_Orca*' -o -iname '*OrcaSlicer*.AppImage' \) 2>/dev/null | head -n 1 || true)"
fi

GGUF="${U1_MODEL_GGUF:-}"
if [[ -z "$GGUF" ]]; then
  GGUF="$(python3 - <<'PY'
import json
from pathlib import Path
report = json.loads(Path("pod/runtime.json").read_text()) if Path("pod/runtime.json").exists() else {}
if report.get("selected"):
    raise SystemExit
files = report.get("gguf") or []
files = [item for item in files if item.get("bytes", 0) <= 20_000_000_000]
print(files[0]["path"] if files else "")
PY
)"
fi

if yesno "Build the local skill image $IMAGE?" "Y"; then
  echo "Building $IMAGE with $RUNTIME"
  "$RUNTIME" build -t "$IMAGE" -f pod/Containerfile .
else
  echo "Skipping image build"
fi

if [[ "$INSTALL_GPU" == 1 ]]; then
  echo "Installing selected GPU components"
  bash setup-python.sh
  [[ "$INSTALL_TEXT" == 1 ]] && bash setup-text.sh
  [[ "$INSTALL_IMAGE" == 1 ]] && bash setup.sh
  [[ "$INSTALL_PARTS" == 1 ]] && bash setup-partcrafter.sh
  [[ "$INSTALL_VLLM" == 1 ]] && bash setup-vllm.sh
fi

python3 - "$ROOT" "$IMAGE" "$GGUF" "$ORCA_HOST" <<'PY'
import json, os, sys
from pathlib import Path
root, image, gguf, orca = sys.argv[1:]
runtime_path = Path(root) / "pod/runtime.json"
report = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
report.update({
    "image": image,
    "gguf_sidecar": gguf or None,
    "orca_host": orca or None,
})
runtime_path.write_text(json.dumps(report, indent=2) + "\n")

volumes = [
    f"        - name: inputs\n          hostPath:\n            path: {root}/inputs\n            type: DirectoryOrCreate",
    f"        - name: outputs\n          hostPath:\n            path: {root}/outputs\n            type: DirectoryOrCreate",
    f"        - name: data\n          hostPath:\n            path: {root}/data\n            type: DirectoryOrCreate",
]
mounts = [
    "        - name: inputs\n          mountPath: /app/inputs",
    "        - name: outputs\n          mountPath: /app/outputs",
    "        - name: data\n          mountPath: /app/data",
]
if gguf:
    volumes.append(
        f"        - name: gguf\n          hostPath:\n            path: {gguf}\n            type: File"
    )
    mounts.append("        - name: gguf\n          mountPath: /models/model.gguf")
if orca:
    volumes.append(
        f"        - name: orca\n          hostPath:\n            path: {orca}\n            type: File"
    )
    mounts.append("        - name: orca\n          mountPath: /opt/orca/orca-slicer")

model = ""
if gguf and not report.get("selected"):
    model = f"""
  - name: model
    image: {image}
    env:
    - name: U1_ROLE
      value: model
    - name: U1_MODEL_GGUF
      value: /models/model.gguf
    volumeMounts:
    - name: gguf
      mountPath: /models/model.gguf
"""

orca_env = ""
if orca:
    orca_env = """
    - name: ORCA_BIN
      value: /opt/orca/orca-slicer
"""

pod = f"""apiVersion: v1
kind: Pod
metadata:
  name: u1-design-local
  labels:
    app: u1-design-local
spec:
  hostNetwork: true
  restartPolicy: Never
  containers:
  - name: studio
    image: {image}
    imagePullPolicy: Never
    env:
    - name: U1_OFFLINE
      value: "1"
    - name: U1_POD_HOST
      value: "127.0.0.1"
    - name: U1_POD_PORT
      value: "47832"
    - name: U1_MODEL_URL
      value: "{(report.get('selected') or {}).get('base_url', '')}"
{orca_env}    volumeMounts:
{chr(10).join(mounts)}
{model}  volumes:
{chr(10).join(volumes)}
"""
Path(root, "pod/pod.generated.yaml").write_text(pod)
print("Wrote pod/runtime.json and pod/pod.generated.yaml")
PY

echo
echo "Install wizard finished"
echo "Local skill image: $IMAGE"
python3 - <<'PY'
import json
from pathlib import Path
report = json.loads(Path("pod/runtime.json").read_text())
selected = report.get("selected")
if selected:
    print(f"Model endpoint: {selected['base_url']} ({selected.get('model')})")
elif report.get("gguf_sidecar"):
    print(f"No live endpoint. Pod can host {report['gguf_sidecar']}")
else:
    print("No local model endpoint found. Start Ollama, llama-server or another local OpenAI-compatible server, then rerun make discover.")
if report.get("orca_host"):
    print(f"Orca binary: {report['orca_host']}")
else:
    print("No local Orca binary found. The pod stays files-only for slicing.")
print("Start the disconnected pod with: make pod")
PY
