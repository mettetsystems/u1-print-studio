#!/usr/bin/env bash
# make install wizard: image, local models, and optional GPU components.
# Role: choose Podman or Docker, discover local model endpoints, decide whether
# VRAM is sufficient for GPU installs, optionally locate an Orca binary and a
# GGUF sidecar, build localhost/u1-design-local:offline, run selected GPU setup
# scripts, then write pod/runtime.json and pod/pod.generated.yaml.
# Invoked by `make install` and by setup-gpu-stack.sh (which sets U1_INSTALL_YES=1).
# U1_POD_IMAGE overrides the image tag. U1_INSTALL_GPU=0 skips GPU questions.
# U1_INSTALL_YES=1 or a non-TTY stdin makes ask() return the default.
# ORCA_BIN, if executable, is preferred over a filesystem search.
# U1_MODEL_GGUF skips the runtime.json GGUF picker.
# Does not install TRELLIS.2; that remains `make setup-trellis`.
# Does not start the pod; the user runs `make pod` afterwards.
set -euo pipefail
# -e exits on the first failing command. -u treats unset variables as errors.
# pipefail makes a pipeline fail if any stage fails, not only the last command.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Resolve the repository root from this script's directory so make can invoke
# the wizard from any working directory, then stay there for relative paths.
cd "$ROOT"

# Default tag matches make pod-build. U1_POD_IMAGE lets a caller rebuild under
# a different local name without editing this script.
IMAGE="${U1_POD_IMAGE:-localhost/u1-design-local:offline}"
RUNTIME=""
# Podman is preferred because make pod-build and pod/run.sh also prefer it.
# Docker is the fallback builder. Neither runtime is started here.
if command -v podman >/dev/null; then
  RUNTIME=podman
elif command -v docker >/dev/null; then
  RUNTIME=docker
else
  echo "Install Podman or Docker to build the local pod image." >&2
  exit 1
fi

# Prompt helper. Inputs: prompt text, default answer. Output: the chosen string
# on stdout. Side effect: may read a line from the terminal. Non-interactive
# runs echo the default and return.
ask() {
  # prompt is shown only on a TTY. default is returned for empty replies and
  # for non-interactive runs (setup-gpu-stack.sh sets U1_INSTALL_YES=1).
  local prompt="$1" default="$2" reply=""
  # stdin not a terminal, or U1_INSTALL_YES=1: skip read and keep the default.
  # That keeps CI and setup-gpu-stack.sh from blocking on prompts.
  if [[ ! -t 0 || "${U1_INSTALL_YES:-}" == 1 ]]; then
    echo "$default"
    return
  fi
  # -r keeps backslashes. A failed read (EOF) is ignored so the default still
  # prints. The chosen string is echoed for command substitution in yesno().
  read -r -p "$prompt [$default] " reply || true
  echo "${reply:-$default}"
}

# True when ask() returns a string starting with Y or y.
yesno() {
  local answer
  # yesno treats any answer whose first letter is Y or y as true. Other text,
  # including an empty reply that became the default, follows that default.
  answer="$(ask "$1" "$2")"
  [[ "$answer" =~ ^[Yy] ]]
}

echo "U1 Print Studio install wizard"
echo "This builds the local skill image, seeks model endpoints, and can install GPU components."
echo

echo "Seeking local model endpoints"
# Writes pod/runtime.json. Failure is ignored so the wizard can still build.
# --save writes pod/runtime.json. || true lets the wizard continue if probing
# fails, because the image can still be built without a live model endpoint.
python3 pod/discover.py --save || true

# gpu_assign.assign() lists GPUs; sufficient() is true when the largest card
# has >= 16000 MB, or the largest has >= 8000 MB and the total is >= 20000 MB.
# First printed line is "sufficient" or "insufficient"; remaining lines name GPUs.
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
# The Python helper prints sufficient or insufficient as the first line.
# Remaining lines are GPU names and VRAM, printed next for the operator.
GPU_OK="$(printf '%s\n' "$GPU_REPORT" | head -n 1)"
echo "Detected GPUs:"
printf '%s\n' "$GPU_REPORT" | tail -n +2
echo

# These flags stay 0 unless the operator accepts the matching yes/no prompt.
# INSTALL_GPU is the parent switch; the four component flags are independent.
INSTALL_GPU=0
INSTALL_TEXT=0
INSTALL_IMAGE=0
INSTALL_PARTS=0
INSTALL_VLLM=0

# GPU questions only when VRAM is sufficient and U1_INSTALL_GPU is not 0.
# Each component defaults to yes. Declining the first question skips all four.
# U1_INSTALL_GPU=0 is an explicit skip used when the caller already installed
# GPU pieces or wants a CPU-only skill image.
if [[ "${U1_INSTALL_GPU:-}" == 0 ]]; then
  echo "GPU component install skipped by U1_INSTALL_GPU=0"
elif [[ "$GPU_OK" == sufficient ]]; then
  # Declining this parent question leaves INSTALL_GPU=0 and skips all four scripts.
  # Accepting it still asks each component separately, each defaulting to yes.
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

# Prefer ORCA_BIN, then vendor/orca from make setup-orca, then a host search.
# The pod requires a native slicer. A missing binary stops the wizard.
ORCA_HOST=""
# An executable ORCA_BIN wins over the filesystem search so a known binary
# can be staged without depending on find order.
if [[ -n "${ORCA_BIN:-}" && -x "${ORCA_BIN}" ]]; then
  ORCA_HOST="$ORCA_BIN"
elif ORCA_HOST="$(python3 - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "pod")
from orca_runtime import orca_bin
print(orca_bin(Path.cwd()) or "")
PY
)" && [[ -n "$ORCA_HOST" && "$ORCA_HOST" != com.orcaslicer.OrcaSlicer ]]; then
  :
else
  ORCA_HOST=""
  # Search user and system prefixes for Orca or Snapmaker Orca names and AppImages.
  # head -n 1 keeps the first match. find errors are discarded; || true keeps set -e
  # from aborting when find itself returns non-zero.
  ORCA_HOST="$(find "$HOME/.local" "$HOME/Applications" /opt /usr/local -type f ! -path '*/flatpak/*' \( -iname 'orca-slicer' -o -iname 'Snapmaker_Orca*' -o -iname '*OrcaSlicer*.AppImage' \) 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "$ORCA_HOST" ]]; then
  echo "Snapmaker Orca is required for the pod."
  echo "Source: official Snapmaker Orca Linux AppImage"
  echo "Target: $ROOT/vendor/orca"
  if yesno "Install Snapmaker Orca into vendor/orca now?" "Y"; then
    bash setup-orca.sh
    ORCA_HOST="$(python3 - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "pod")
from orca_runtime import orca_bin
print(orca_bin(Path.cwd()) or "")
PY
)"
  fi
fi
if [[ -z "$ORCA_HOST" || "$ORCA_HOST" == com.orcaslicer.OrcaSlicer ]]; then
  echo "Install Snapmaker Orca with make setup-orca, or set ORCA_BIN to a native slicer." >&2
  exit 1
fi
if [[ -d "$ROOT/vendor/orca" && "$ORCA_HOST" == "$ROOT/vendor/orca/"* ]]; then
  ORCA_HOST="$ROOT/vendor/orca"
fi

# Sidecar GGUF: use U1_MODEL_GGUF if set. Otherwise, if discover.py did not
# select a live endpoint, pick the first runtime.json GGUF that is at most
# 20e9 bytes. If an endpoint was selected, the Python helper exits without
# printing and GGUF stays empty.
GGUF="${U1_MODEL_GGUF:-}"
# Only consult runtime.json when U1_MODEL_GGUF was empty. The helper exits
# without printing when discover.py already selected a live endpoint.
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

# Default is to build. Declining leaves any existing local tag unchanged.
if yesno "Build the local skill image $IMAGE?" "Y"; then
  echo "Building $IMAGE with $RUNTIME"
  "$RUNTIME" build -t "$IMAGE" -f pod/Containerfile .
else
  echo "Skipping image build"
fi

# GPU installs run on the host, not inside the image. setup-python.sh first,
# then the selected component scripts. INSTALL_IMAGE uses setup.sh (TripoSR).
if [[ "$INSTALL_GPU" == 1 ]]; then
  echo "Installing selected GPU components"
  bash setup-python.sh
  [[ "$INSTALL_TEXT" == 1 ]] && bash setup-text.sh
  [[ "$INSTALL_IMAGE" == 1 ]] && bash setup.sh
  [[ "$INSTALL_PARTS" == 1 ]] && bash setup-partcrafter.sh
  [[ "$INSTALL_VLLM" == 1 ]] && bash setup-vllm.sh
fi

# Merge image tag, GGUF sidecar path, and Orca host path into runtime.json,
# then write a hostNetwork Pod YAML. The Python body is a quoted heredoc.
# Studio always mounts inputs, outputs, and data. Optional gguf and orca
# hostPath volumes are files. If a GGUF exists and discover.py selected no
# endpoint, a second container with U1_ROLE=model is added. U1_MODEL_URL is
# the selected endpoint base_url, or empty. run.sh later rewrites that URL
# from sandbox.json after model_boot.py.
# Pass root, image tag, GGUF path and Orca path as argv. The quoted heredoc
# body is Python and cannot receive comments; notes stay above this call.
# That helper merges runtime.json and writes pod/pod.generated.yaml.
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
    orca_path = Path(orca)
    if orca_path.is_dir():
        volumes.append(
            f"        - name: orca\n          hostPath:\n            path: {orca}\n            type: Directory"
        )
        mounts.append("        - name: orca\n          mountPath: /opt/orca")
    else:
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
    orca_bin_value = "/opt/orca/AppRun" if Path(orca).is_dir() else "/opt/orca/orca-slicer"
    orca_env = f"""
    - name: ORCA_BIN
      value: {orca_bin_value}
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
# Summarize the selected endpoint, sidecar GGUF, and Orca path for the user.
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
    raise SystemExit("No local Orca binary found. Run make setup-orca.")
print("Start the disconnected pod with: make pod")
PY
