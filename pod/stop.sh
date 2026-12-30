#!/usr/bin/env bash
# Stop the skill pod and every host service or child workload started for it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
POD="${U1_POD_NAME:-u1-design-local}"

pid_alive() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" >/dev/null 2>&1
}

pgid_of() {
  ps -o pgid= -p "$1" 2>/dev/null | tr -d '[:space:]'
}

children_of() {
  ps -o pid= --ppid "$1" 2>/dev/null | tr -d '[:space:]'
}

stop_pid() {
  local pid="$1"
  local child pgid
  pid_alive "$pid" || return 0
  for child in $(children_of "$pid"); do
    stop_pid "$child"
  done
  pgid="$(pgid_of "$pid")"
  kill -TERM "$pid" >/dev/null 2>&1 || true
  if [[ "$pgid" == "$pid" ]]; then
    kill -TERM -- "-$pid" >/dev/null 2>&1 || true
  fi
  for _ in $(seq 1 25); do
    pid_alive "$pid" || return 0
    sleep 0.2
  done
  kill -KILL "$pid" >/dev/null 2>&1 || true
  if [[ "$pgid" == "$pid" ]]; then
    kill -KILL -- "-$pid" >/dev/null 2>&1 || true
  fi
}

stop_pidfile() {
  local file="$1"
  [[ -f "$file" ]] || return 0
  stop_pid "$(tr -d '[:space:]' < "$file")"
  rm -f "$file"
}

stop_matching() {
  local pattern="$1"
  local pid
  while read -r pid; do
    [[ -n "$pid" ]] || continue
    stop_pid "$pid"
  done < <(pgrep -f "$pattern" || true)
}

port_busy() {
  local port="$1"
  ss -ltn "sport = :$port" 2>/dev/null | grep -q ":$port"
}

repair_pipeline_jobs() {
  python3 - "$ROOT" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1]) / "data" / "u1-pipeline-jobs.json"
if not path.is_file():
    raise SystemExit(0)
try:
    jobs = json.loads(path.read_text(encoding="utf-8"))
except json.JSONDecodeError:
    raise SystemExit(0)
changed = False
for job in jobs.values():
    if job.get("state") in {"queued", "drafting", "running"}:
        job["state"] = "failed"
        job["error"] = "Interrupted by service shutdown"
        changed = True
if changed:
    path.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")
PY
}

if command -v podman >/dev/null; then
  podman pod rm -f "$POD" >/dev/null 2>&1 || true
fi
if command -v kubectl >/dev/null; then
  kubectl delete pod "$POD" --ignore-not-found >/dev/null 2>&1 || true
fi

stop_pidfile /tmp/u1-pipeline.pid
stop_pidfile /tmp/u1-image.pid
stop_pidfile /tmp/u1-gpu-coord.pid
stop_pidfile /tmp/u1-vllm.pid
stop_pidfile /tmp/u1-llama.pid
stop_pidfile /tmp/u1-qwen3-32b.pid

stop_matching "$ROOT/pipeline_service.py"
stop_matching "$ROOT/image_service.py"
stop_matching "$ROOT/gpu_coord.py"
stop_matching "python3 pipeline_service.py"
stop_matching "python3 image_service.py"
stop_matching "python3 gpu_coord.py"
stop_matching "llama serve .*--port 8081"
stop_matching "llama-server .*--port 8081"
stop_matching "vllm serve .*8081"
stop_matching "vllm serve .*8099"
stop_matching "$ROOT/reference.py"
stop_matching "$ROOT/vendor/TripoSR"
stop_matching "$ROOT/trellis_recon.py"

for _ in $(seq 1 25); do
  busy=0
  for port in 47832 47833 47834 47835 8081 8099; do
    if port_busy "$port"; then
      busy=1
    fi
  done
  [[ "$busy" == 0 ]] && break
  sleep 0.2
done

repair_pipeline_jobs
rm -f /tmp/u1-gpu-coord.lock /tmp/u1-gpu-coord.json /tmp/u1-llama.json

left=()
for port in 47832 47833 47834 47835 8081 8099; do
  if port_busy "$port"; then
    left+=("$port")
  fi
done
if ((${#left[@]})); then
  echo "Stopped $POD, but these ports are still busy: ${left[*]}" >&2
  exit 1
fi
echo "Stopped $POD and local studio services"
