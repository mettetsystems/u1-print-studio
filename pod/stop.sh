#!/usr/bin/env bash
# Stop the skill pod and every host service or child workload started for it.
# Role: tear down Podman/kubectl pod U1_POD_NAME (default u1-design-local),
# kill pid-file and pattern-matched host processes, wait for studio ports to
# go idle, mark interrupted pipeline jobs failed, and remove GPU coordinator
# lock files.
# Invoked by `make pod-stop`, by `make pod-build` before the image rebuild,
# and by pod/run.sh before every start. Ports watched: 47832 studio, 47833
# pipeline, 47834 image, 47835 GPU coordinator, 8081 local chat model, 8099
# extra vLLM port used by some image-endpoint layouts.
set -euo pipefail
# -e/-u/pipefail keep a failed helper from being ignored, except where || true
# is written on teardown commands that may find nothing to stop.
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Same default name as run.sh so stop tears down the pod that start created.
POD="${U1_POD_NAME:-u1-design-local}"

# True when pid is numeric and kill -0 succeeds. Input: pid string. No output.
# Input pid must be all digits. kill -0 checks existence without sending a signal.
pid_alive() {
  local pid="$1"
  # A non-numeric pid is treated as dead so a corrupt pid file cannot kill PID 1.
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" >/dev/null 2>&1
}

# Process group id of pid, whitespace stripped. Empty if the process is gone.
# ps -o pgid= prints the process group id. Whitespace is stripped for comparison
# with the pid, which is how stop_pid detects a setsid session leader.
pgid_of() {
  ps -o pgid= -p "$1" 2>/dev/null | tr -d '[:space:]'
}

# Direct children of pid. ps prints one pid per line; tr -d '[:space:]' then
# removes newlines as well as spaces, so multiple children become one token.
# --ppid lists direct children. tr -d '[:space:]' also removes newlines, so
# several child pids collapse into one token; the for-loop then walks characters
# unless a single child was returned. Callers still recurse through stop_pid.
children_of() {
  ps -o pid= --ppid "$1" 2>/dev/null | tr -d '[:space:]'
}

# Recursively stop pid and descendants. TERM first, then KILL after ~5 s.
# If pid is the process-group leader, also signal the whole group (setsid
# children from run.sh and model_boot.py). Missing processes are a no-op.
# Recurse into children first so descendants are not reparented and lost.
# TERM is sent to the pid, and to the whole group when pid is the group leader.
stop_pid() {
  local pid="$1"
  local child pgid
  # Missing processes are a successful no-op so teardown can continue.
  pid_alive "$pid" || return 0
  # Depth-first stop of descendants before signaling this pid.
  for child in $(children_of "$pid"); do
    stop_pid "$child"
  done
  # Capture the group id before TERM, because a dying process may disappear from ps.
  pgid="$(pgid_of "$pid")"
  # SIGTERM first so servers can flush and exit. Failure is ignored.
  kill -TERM "$pid" >/dev/null 2>&1 || true
  # A setsid child from run.sh or model_boot.py is its own group leader.
  # kill -- -pid signals every process in that group.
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

# Read a pid file, stop that process tree, then delete the file.
# Missing pid files are ignored. After stop_pid, the file is removed so a
# later start does not try to kill a reused pid.
stop_pidfile() {
  local file="$1"
  [[ -f "$file" ]] || return 0
  stop_pid "$(tr -d '[:space:]' < "$file")"
  rm -f "$file"
}

# pgrep -f pattern, then stop each matching pid. Used for processes started
# without a pid file or after a pid file was lost.
# pgrep -f matches the full command line. Used when a pid file was lost or
# a process was started outside run.sh.
stop_matching() {
  local pattern="$1"
  local pid
  while read -r pid; do
    [[ -n "$pid" ]] || continue
    stop_pid "$pid"
  done < <(pgrep -f "$pattern" || true)
}

# True when ss shows a listening TCP socket on port.
port_busy() {
  local port="$1"
  ss -ltn "sport = :$port" 2>/dev/null | grep -q ":$port"
}

# After services die, rewrite data/u1-pipeline-jobs.json so queued, drafting,
# or running jobs become failed with "Interrupted by service shutdown".
# Invalid JSON or a missing file is left unchanged. The Python body is a
# quoted heredoc.
# After processes die, rewrite in-flight pipeline jobs so the UI does not
# keep showing queued/drafting/running. The Python body is a quoted heredoc.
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

# Remove the pod from whichever runtime is installed. Failures are ignored so
# a missing pod does not abort host-service cleanup.
# Remove the pod from every installed runtime. Failures are ignored so a
# missing pod does not skip host-service cleanup.
if command -v podman >/dev/null; then
  podman pod rm -f "$POD" >/dev/null 2>&1 || true
fi
if command -v kubectl >/dev/null; then
  kubectl delete pod "$POD" --ignore-not-found >/dev/null 2>&1 || true
fi

# Pid files written by run.sh (pipeline, image, gpu-coord) and model_boot.py
# (vLLM, llama, qwen3-32b).
# Pid files written by run.sh (pipeline, image, gpu-coord) and by model_boot.py
# (vLLM, llama, qwen3-32b). Order is independent; each tree is stopped fully.
stop_pidfile /tmp/u1-pipeline.pid
stop_pidfile /tmp/u1-image.pid
stop_pidfile /tmp/u1-gpu-coord.pid
stop_pidfile /tmp/u1-vllm.pid
stop_pidfile /tmp/u1-llama.pid
stop_pidfile /tmp/u1-qwen3-32b.pid

# Absolute-path and bare-python matches, then llama/vLLM servers on 8081/8099,
# then reconstruction workers (reference.py, TripoSR, trellis_recon.py).
stop_matching "$ROOT/pipeline_service.py"
stop_matching "$ROOT/image_service.py"
stop_matching "$ROOT/gpu_coord.py"
stop_matching "python3 pipeline_service.py"
stop_matching "python3 image_service.py"
stop_matching "python3 gpu_coord.py"
# Host chat models from model_boot.py listen on 8081. 8099 is an extra vLLM
# port used by some image-endpoint layouts.
stop_matching "llama serve .*--port 8081"
stop_matching "llama-server .*--port 8081"
stop_matching "vllm serve .*8081"
stop_matching "vllm serve .*8099"
stop_matching "$ROOT/reference.py"
stop_matching "$ROOT/vendor/TripoSR"
stop_matching "$ROOT/trellis_recon.py"

# Wait up to ~5 s for the watched ports to stop listening.
for _ in $(seq 1 25); do
  busy=0
  # 47832 studio, 47833 pipeline, 47834 image, 47835 GPU coordinator, 8081 chat,
  # 8099 extra vLLM. Any busy port keeps the wait loop going.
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

# If any watched port is still busy, report them and exit 1 so Make fails.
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
