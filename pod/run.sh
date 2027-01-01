#!/usr/bin/env bash
# Start the disconnected skill pod and the host studio services it talks to.
# Role: require pod/pod.generated.yaml from make install, optionally enable
# developer defaults, stop leftovers, boot a local or frontier model, patch
# extra volume mounts and U1_MODEL_URL into the YAML, start pipeline/image/GPU
# coordinator if they are not already healthy, then play the pod with Podman
# or apply it with kubectl.
# Invoked by `make pod` and `make pod-dev` (U1_DEV=1). pod/stop.sh is the
# matching shutdown path. model_boot.py writes pod/sandbox.json and may write
# .u1-frontier.json. Host services: pipeline_service.py :47833, image_service.py
# :47834, gpu_coord.py :47835. Studio UI is advertised as :47832.
set -euo pipefail
# -e/-u/pipefail: fail fast, reject unset variables, and surface pipeline errors.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Stay at the repository root so relative paths such as pod/sandbox.json resolve.
cd "$ROOT"
# U1_POD_NAME overrides the Podman/kubectl object name. stop.sh uses the same default.
POD="${U1_POD_NAME:-u1-design-local}"
# Absolute path so later Python and podman play kube do not depend on cwd.
YAML="$ROOT/pod/pod.generated.yaml"

# install.sh writes this file. Without it there is no image tag or mount list.
# make install writes this YAML. Starting without it would play an empty spec.
if [[ ! -f "$YAML" ]]; then
  echo "Run make install first." >&2
  exit 1
fi
if ! grep -q 'name: orca' "$YAML"; then
  echo "Snapmaker Orca is required. Run make setup-orca and make install." >&2
  exit 1
fi

# Developer mode: Qwen2.5-7B via model_boot.py, 512 px Flux drafts, 3 images,
# 8192 llama context unless the caller already exported those variables.
# make pod-dev exports U1_DEV=1. This script treats only the string 1 as on.
# u1_dev.enabled() also accepts true/yes/dev; model_boot.py uses that helper.
if [[ "${U1_DEV:-}" == "1" ]]; then
  # Re-export so child processes (model_boot.py, image_service.py) see developer mode.
  export U1_DEV=1
  # 512 px Flux drafts unless the caller already exported a size.
  export U1_IMAGE_SIZE="${U1_IMAGE_SIZE:-512}"
  export U1_DRAFT_COUNT="${U1_DRAFT_COUNT:-3}"
  export U1_LLAMA_CTX="${U1_LLAMA_CTX:-8192}"
  echo "Developer mode: Qwen2.5-7B-Instruct, 512 px Flux drafts, 3 images per draft"
fi

# Always stop first so a previous Qwen, Flux, or pipeline process does not
# hold VRAM or ports 47832-47835 / 8081 / 8099.
# stop.sh is always run first so a previous Qwen, Flux, pipeline, or GPU
# coordinator process cannot keep VRAM or ports 47832-47835 / 8081 / 8099.
echo "Stopping leftover studio services before start"
bash "$ROOT/pod/stop.sh"

echo "Preparing the pod sandbox for a local model or a frontier model"
# Starts vLLM or llama.cpp on a 5090, or prompts for a frontier API key.
# Writes pod/sandbox.json (no API key) and may write .u1-frontier.json.
# model_boot.py starts local vLLM/llama.cpp on a 5090, or prompts for a frontier
# key. It writes pod/sandbox.json (no API key) and may write .u1-frontier.json.
python3 "$ROOT/pod/model_boot.py"

# Patch the generated Pod YAML in place. The Python block is a quoted heredoc;
# comments cannot go inside it.
# - Mount .u1-frontier.json, pod/sandbox.json, and data/ if those mounts are
#   not already present.
# - Replace the placeholder U1_MODEL_URL http://127.0.0.1:8081 with the
#   endpoint from sandbox.json, or regex-replace the current value.
# Prints sandbox mode (vllm, frontier, or unknown) to the terminal.
# Quoted heredoc: patch YAML mounts and U1_MODEL_URL. Comments cannot go inside.
# The helper adds frontier, sandbox, and data mounts when those paths exist and
# the YAML does not already contain the matching mountPath.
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

# Start a host Python service if its /status URL is not already healthy.
# Inputs: status URL, pid file, log file, script path relative to ROOT.
# Side effects: may kill a stale pid from the pid file, then setsid the script
# with stdin closed, write the new pid, and poll up to 50 times at 0.2 s.
# Returns 1 if the URL never becomes healthy. Does not stop the process on
# timeout; stop.sh is responsible for cleanup.
# url is a /status endpoint. pidfile and logfile live under /tmp. script is
# relative to ROOT. A healthy URL returns immediately without restarting.
start_service() {
  local url="$1" pidfile="$2" logfile="$3" script="$4"
  # curl -s is silent; -f treats HTTP errors as failure. Success means the
  # service is already listening, so this start is a no-op.
  if curl -sf "$url" >/dev/null; then
    return 0
  fi
  # A leftover pid file with a dead or hung process is killed before relaunch.
  # kill failures are ignored so a stale pid does not abort the start.
  if [[ -f "$pidfile" ]]; then
    kill "$(tr -d '[:space:]' < "$pidfile")" >/dev/null 2>&1 || true
    rm -f "$pidfile"
  fi
  # setsid starts a new session so stop.sh can signal the whole process group.
  # stdin is closed; stdout and stderr go to the log file.
  local interpreter=python3
  if [[ "$script" == image_service.py && -x "$ROOT/.text/bin/python" ]]; then
    interpreter="$ROOT/.text/bin/python"
  elif [[ "$script" == pipeline_service.py && -x "$ROOT/.cad/bin/python" ]]; then
    interpreter="$ROOT/.cad/bin/python"
  fi
  setsid "$interpreter" "$ROOT/$script" >"$logfile" 2>&1 < /dev/null &
  echo $! > "$pidfile"
  # Poll up to 50 times at 0.2 s (~10 s). Timeout returns 1 but leaves the
  # process running; stop.sh is responsible for later cleanup.
  for _ in $(seq 1 50); do
    if curl -sf "$url" >/dev/null; then
      return 0
    fi
    sleep 0.2
  done
  echo "Service $script did not become ready. See $logfile" >&2
  return 1
}

# Ports can be overridden; defaults match README and stop.sh.
# Pipeline, image, and GPU coordinator ports default to 47833/47834/47835.
# U1_PIPELINE_PORT, U1_IMAGE_PORT, and U1_GPU_PORT override those defaults.
start_service "http://127.0.0.1:${U1_PIPELINE_PORT:-47833}/status" /tmp/u1-pipeline.pid /tmp/u1-pipeline.log pipeline_service.py
start_service "http://127.0.0.1:${U1_IMAGE_PORT:-47834}/status" /tmp/u1-image.pid /tmp/u1-image.log image_service.py
start_service "http://127.0.0.1:${U1_GPU_PORT:-47835}/status" /tmp/u1-gpu-coord.pid /tmp/u1-gpu-coord.log gpu_coord.py

# Prefer Podman. play kube uses hostNetwork from the YAML so the studio is on
# host loopback 47832. Existing pod of the same name is force-removed first.
# Podman is preferred. play kube honors hostNetwork in the YAML so the studio
# binds host loopback 47832. An existing pod of the same name is force-removed.
if command -v podman >/dev/null; then
  podman pod rm -f "$POD" >/dev/null 2>&1 || true
  podman play kube "$YAML"
  echo "U1 local skill pod: http://127.0.0.1:47832"
  exit 0
fi

# kubectl fallback. The message does not wait for readiness.
# kubectl is the fallback when Podman is absent. delete --ignore-not-found
# clears a leftover object; apply does not wait for container readiness.
if command -v kubectl >/dev/null; then
  kubectl delete pod "$POD" --ignore-not-found >/dev/null
  kubectl apply -f "$YAML"
  echo "Applied $POD. Open http://127.0.0.1:47832 after the studio container is ready."
  exit 0
fi

# Neither runtime is available, so the host services may already be up but
# the studio container cannot be created.
echo "Need Podman or kubectl to start the pod." >&2
exit 1
