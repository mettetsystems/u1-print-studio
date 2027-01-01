"""Hand the primary GPU between Qwen, Flux and PartCrafter.

Role
----
Loopback coordinator that gives the primary GPU to one tenant at a time:
Qwen for chat, Flux for drafts, PartCrafter ("parts") or TRELLIS/high
detail recon ("recon"). Qwen is slept or stopped while another tenant
runs, then woken. A flock on U1_GPU_LOCK serializes claims across
processes; an in-process RLock and depth counter allow nested claims of
the same role.

How it is started
-----------------
`make gpu-coord` runs `python3 gpu_coord.py` on U1_GPU_PORT (default
47835). The pod starts the same script. On startup it records the
running llama/vLLM pid so Qwen can be restarted after a stop.

How it connects
---------------
image_service.generate() calls claim("flux") / release().
mini_pipeline occupies "recon" and "parts". pod/agent.py uses
remote_occupy() to talk to this HTTP API. Image endpoint URL is
U1_IMAGE_URL. Chat model URL is U1_MODEL_URL, else U1_VLLM_PORT, 8081,
or 8000. Pid files: /tmp/u1-llama.pid, /tmp/u1-vllm.pid. Launch
metadata: /tmp/u1-llama.json.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import secrets
import logging
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = int(os.environ.get("U1_GPU_PORT", "47835"))
IMAGE = os.environ.get("U1_IMAGE_URL", "http://127.0.0.1:47834")
LOCK_PATH = Path(os.environ.get("U1_GPU_LOCK", "/tmp/u1-gpu-coord.lock"))
STATE_PATH = Path(os.environ.get("U1_GPU_STATE", "/tmp/u1-gpu-coord.json"))
LLAMA_PID = Path("/tmp/u1-llama.pid")
LLAMA_META = Path("/tmp/u1-llama.json")
VLLM_PID = Path("/tmp/u1-vllm.pid")
# Seconds to wait for llama.cpp idle-sleep, and for Qwen to become ready
# after a restart. WAKE_WAIT is long because a 32B load can take minutes.
SLEEP_WAIT = float(os.environ.get("U1_GPU_SLEEP_WAIT", "25"))
WAKE_WAIT = float(os.environ.get("U1_GPU_WAKE_WAIT", "180"))

_THREAD = threading.RLock()
_DEPTH = 0
_ROLE = ""
_LOCK_FD = None


# ---------------------------------------------------------------------------
# Discovery and HTTP helpers
# ---------------------------------------------------------------------------

def model_url():
    """Base URL of the local chat runtime.

    Inputs: none; U1_MODEL_URL wins if set.
    Outputs: URL without trailing slash. Falls back to
    http://127.0.0.1:8081 after probing U1_VLLM_PORT, 8081 and 8000.
    Side effects: HTTP probes of /health and /v1/models.
    """
    raw = os.environ.get("U1_MODEL_URL", "").strip()
    if raw:
        return raw.rstrip("/")
    for port in (
        os.environ.get("U1_VLLM_PORT", "").strip(),
        "8081",
        "8000",
    ):
        if not port:
            continue
        base = f"http://127.0.0.1:{port}"
        if _reachable(base + "/health") or _reachable(base + "/v1/models"):
            return base
    return "http://127.0.0.1:8081"


def http_json(url, payload=None, timeout=8):
    """GET or POST JSON. Non-JSON bodies become {"raw": text}.

    Inputs: url; optional payload; timeout seconds.
    Outputs: dict.
    Side effects: HTTP request.
    """
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(
        url,
        data=data,
        method="GET" if payload is None else "POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urlopen(req, timeout=timeout) as response:
        raw = response.read().decode("utf-8", "replace") or "{}"
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw}


def _reachable(url, timeout=1.2):
    """True when GET url returns HTTP 200.

    Inputs: url; timeout seconds.
    Outputs: bool. Any error is False.
    Side effects: HTTP GET.
    """
    try:
        with urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def _read_state():
    """Read the coordinator state file.

    Inputs: none.
    Outputs: dict, or {} if missing/invalid.
    Side effects: reads STATE_PATH.
    """
    if STATE_PATH.is_file():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _write_state(**fields):
    """Merge fields into the state file and stamp updated.

    Inputs: keyword fields, typically owner=.
    Outputs: the written state dict.
    Side effects: overwrites STATE_PATH. updated is unix time.
    """
    state = _read_state()
    state.update(fields)
    state["updated"] = time.time()
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def served_chat_model(base=None):
    """First model id advertised by /v1/models.

    Inputs: optional base URL.
    Outputs: model id string, or "local".
    Side effects: HTTP GET.
    """
    try:
        data = http_json((base or model_url()) + "/v1/models", timeout=2)
        items = data.get("data") or []
        if items:
            return items[0].get("id") or items[0].get("name") or "local"
    except Exception:
        pass
    return "local"


def llama_props(base=None):
    """llama.cpp /props document, or {} if the endpoint is not llama.cpp.

    Inputs: optional base URL.
    Outputs: dict.
    Side effects: HTTP GET.
    """
    try:
        return http_json((base or model_url()) + "/props", timeout=5)
    except Exception:
        return {}


def qwen_runtime(base=None):
    """Detect llama.cpp vs vLLM for the chat server.

    Inputs: optional base URL.
    Outputs: "llama.cpp", "vllm", or "".
    Side effects: several /props probes, /proc cmdline read, health checks.
    llama.cpp is recognized by is_sleeping or model_path in /props.
    """
    base = base or model_url()
    for _ in range(4):
        props = llama_props(base)
        if "is_sleeping" in props or props.get("model_path"):
            return "llama.cpp"
        time.sleep(0.2)
    pid = _find_llama_pid()
    if pid:
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            cmd = ""
        if "llama" in cmd:
            return "llama.cpp"
        if "vllm" in cmd:
            return "vllm"
    if _reachable(base + "/health") or _reachable(base + "/v1/models"):
        return "vllm"
    return ""


def qwen_sleeping(base=None):
    """True when the chat runtime is asleep or unreachable.

    Inputs: optional base URL.
    Outputs: bool.
    Side effects: runtime detection and HTTP.
    """
    base = base or model_url()
    runtime = qwen_runtime(base)
    if runtime == "llama.cpp":
        return bool(llama_props(base).get("is_sleeping"))
    if runtime == "vllm":
        try:
            info = http_json(base + "/is_sleeping", timeout=1.5)
            return bool(info.get("is_sleeping", info.get("sleeping")))
        except Exception:
            return False
    return not (_reachable(base + "/health") or _reachable(base + "/v1/models"))


def image_status():
    """GET the image endpoint /status, or a service:false error dict.

    Inputs: none.
    Outputs: dict.
    Side effects: HTTP GET, 2 s timeout.
    """
    try:
        return http_json(IMAGE + "/status", timeout=2)
    except Exception as exc:
        return {"service": False, "error": str(exc)[:200]}


def status():
    """Coordinator status for GET /status and claim/release replies.

    Inputs: none.
    Outputs: dict with owner, qwen, flux, endpoint.
    Side effects: probes chat and image services. If Flux reports loaded,
    owner is forced to "flux" even if the state file says otherwise.
    """
    base = model_url()
    image = image_status()
    sleeping = qwen_sleeping(base)
    owner = _read_state().get("owner") or ("qwen" if not sleeping else "idle")
    if image.get("loaded"):
        owner = "flux"
    return {
        "service": True,
        "owner": owner,
        "qwen": {
            "url": base,
            "runtime": qwen_runtime(base),
            "sleeping": sleeping,
            "ready": _reachable(base + "/health") or _reachable(base + "/v1/models"),
        },
        "flux": {
            "loaded": bool(image.get("loaded")),
            "sleeping": bool(image.get("sleeping", True)),
            "backend": image.get("backend") or "",
        },
        "endpoint": f"http://{HOST}:{PORT}",
    }


# ---------------------------------------------------------------------------
# llama.cpp / vLLM process control
# ---------------------------------------------------------------------------

def _llama_busy(base):
    """True when any llama.cpp slot reports is_processing.

    Inputs: base URL.
    Outputs: bool. Probe failure is treated as not busy.
    Side effects: HTTP GET /slots.
    """
    try:
        slots = http_json(base + "/slots", timeout=1.5)
    except Exception:
        return False
    if isinstance(slots, list):
        return any(item.get("is_processing") for item in slots if isinstance(item, dict))
    return False


def _wait_llama_sleep(base, timeout=SLEEP_WAIT):
    """Poll /props until is_sleeping or timeout.

    Inputs: base URL; timeout seconds.
    Outputs: bool, last observed is_sleeping.
    Side effects: HTTP polls every 0.3 s.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if llama_props(base).get("is_sleeping"):
            return True
        time.sleep(0.3)
    return bool(llama_props(base).get("is_sleeping"))


def _pid_from(path):
    """Read an integer pid from a file, or 0.

    Inputs: Path.
    Outputs: int.
    Side effects: reads the file.
    """
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return 0


def _find_llama_pid():
    """Find the chat server pid from pid files or ss.

    Inputs: none.
    Outputs: int pid, or 0.
    Side effects: reads pid files and /proc; may run `ss -ltnp`.
    """
    for path in (LLAMA_PID, VLLM_PID):
        pid = _pid_from(path)
        if pid and Path(f"/proc/{pid}").exists():
            return pid
    port = urlparse(model_url()).port or 8081
    try:
        raw = subprocess.check_output(["ss", "-ltnp"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return 0
    needle = f"127.0.0.1:{port}"
    for line in raw.splitlines():
        if needle not in line:
            continue
        if "pid=" not in line:
            continue
        try:
            return int(line.split("pid=")[1].split(",")[0].split(")")[0])
        except (IndexError, ValueError):
            continue
    return 0


def _save_llama_meta(pid):
    """Snapshot cmdline and a few env vars so Qwen can be restarted.

    Inputs: pid.
    Outputs: none.
    Side effects: writes LLAMA_META and LLAMA_PID. Saves
    CUDA_VISIBLE_DEVICES, PATH and LD_LIBRARY_PATH from /proc/pid/environ.
    """
    proc = Path(f"/proc/{pid}")
    if not proc.exists():
        return
    cmd = (proc / "cmdline").read_bytes().split(b"\0")
    args = [item.decode("utf-8", "replace") for item in cmd if item]
    env = {}
    try:
        for item in (proc / "environ").read_bytes().split(b"\0"):
            if b"=" not in item:
                continue
            key, value = item.split(b"=", 1)
            name = key.decode("utf-8", "replace")
            if name in {"CUDA_VISIBLE_DEVICES", "PATH", "LD_LIBRARY_PATH"}:
                env[name] = value.decode("utf-8", "replace")
    except OSError:
        pass
    LLAMA_META.write_text(json.dumps({"pid": pid, "cmd": args, "env": env}, indent=2) + "\n", encoding="utf-8")
    LLAMA_PID.write_text(str(pid), encoding="utf-8")


def _stop_qwen():
    """SIGTERM the chat server, then SIGKILL after about 10 seconds.

    Inputs: none.
    Outputs: none.
    Side effects: saves launch meta; kills the pid. 40 * 0.25 s wait.
    """
    pid = _find_llama_pid()
    if not pid:
        return
    _save_llama_meta(pid)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    for _ in range(40):
        if not Path(f"/proc/{pid}").exists():
            return
        time.sleep(0.25)
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def _start_qwen():
    """Restart Qwen from saved launch metadata if it is offline.

    Inputs: none.
    Outputs: none. Raises if there is no saved command, the child exits,
    or WAKE_WAIT elapses.
    Side effects: Popen; writes both pid files; logs to /tmp/u1-vllm.log.
    """
    if _reachable(model_url() + "/health") or _reachable(model_url() + "/v1/models"):
        return
    meta = {}
    if LLAMA_META.is_file():
        try:
            meta = json.loads(LLAMA_META.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
    cmd = meta.get("cmd") or []
    if not cmd:
        raise RuntimeError("Qwen is offline and the coordinator has no saved launch command.")
    env = os.environ.copy()
    env.update(meta.get("env") or {})
    log = Path("/tmp/u1-vllm.log")
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log.open("a"), stderr=subprocess.STDOUT, start_new_session=True)
    LLAMA_PID.write_text(str(proc.pid), encoding="utf-8")
    VLLM_PID.write_text(str(proc.pid), encoding="utf-8")
    deadline = time.time() + WAKE_WAIT
    while time.time() < deadline:
        if _reachable(model_url() + "/health") or _reachable(model_url() + "/v1/models"):
            return
        if proc.poll() is not None:
            raise RuntimeError("Qwen failed to restart. See /tmp/u1-vllm.log")
        time.sleep(0.5)
    raise RuntimeError("Qwen did not become ready after the GPU handoff.")


def sleep_qwen():
    """Park Qwen so another tenant can use the GPU.

    Inputs: none.
    Outputs: dict {runtime, sleeping, method?}. method is idle-sleep,
    stop, or vllm-sleep.
    Side effects: waits for llama.cpp idle; may stop the process; tries
    vLLM sleep URLs then falls back to stop.
    """
    base = model_url()
    runtime = qwen_runtime(base)
    if not runtime:
        return {"runtime": "", "sleeping": True}
    if runtime == "llama.cpp":
        deadline = time.time() + SLEEP_WAIT
        while time.time() < deadline and _llama_busy(base):
            time.sleep(0.3)
        if _wait_llama_sleep(base, timeout=max(2.0, SLEEP_WAIT / 2)):
            return {"runtime": runtime, "sleeping": True, "method": "idle-sleep"}
        _stop_qwen()
        return {"runtime": runtime, "sleeping": True, "method": "stop"}
    for path, payload in (("/sleep?level=1", None), ("/sleep", {}), ("/v1/sleep", {})):
        try:
            http_json(base + path, payload if payload is not None else {}, timeout=30)
            return {"runtime": runtime, "sleeping": True, "method": "vllm-sleep"}
        except Exception:
            continue
    _stop_qwen()
    return {"runtime": runtime, "sleeping": True, "method": "stop"}


def wake_qwen():
    """Bring Qwen back after another tenant releases the GPU.

    Inputs: none.
    Outputs: dict {runtime, sleeping: False}. Raises if WAKE_WAIT expires.
    Side effects: may restart the process; vLLM wake URLs; llama.cpp is
    woken with a 1-token chat completion "ready".
    """
    base = model_url()
    if not (_reachable(base + "/health") or _reachable(base + "/v1/models")):
        _start_qwen()
        base = model_url()
    runtime = qwen_runtime(base)
    if runtime == "vllm" and qwen_sleeping(base):
        for path, payload in (("/wake_up", None), ("/wake", {}), ("/v1/wake", {})):
            try:
                http_json(base + path, payload if payload is not None else {}, timeout=60)
                break
            except Exception:
                continue
    sleeping = bool(llama_props(base).get("is_sleeping")) if runtime == "llama.cpp" else qwen_sleeping(base)
    if runtime == "llama.cpp" and sleeping:
        http_json(
            base + "/v1/chat/completions",
            {
                "model": served_chat_model(base),
                "messages": [{"role": "user", "content": "ready"}],
                "max_tokens": 1,
                "temperature": 0,
            },
            timeout=WAKE_WAIT,
        )
    deadline = time.time() + WAKE_WAIT
    while time.time() < deadline:
        if not qwen_sleeping(base) and (_reachable(base + "/health") or _reachable(base + "/v1/models")):
            return {"runtime": runtime or qwen_runtime(base), "sleeping": False}
        time.sleep(0.3)
    raise RuntimeError("Qwen did not wake for the GPU handoff.")


def unload_flux():
    """Offload resident weights once. Refuse a handoff if offload fails."""
    image = image_status()
    if not image.get("loaded"):
        return image
    result = http_json(IMAGE + "/offload", {}, timeout=60)
    if result.get("loaded"):
        raise RuntimeError("Flux still owns GPU memory")
    return result


def _switch(role):
    """Move GPU ownership to role and record it in the state file.

    Inputs: role qwen, flux, parts, recon, or idle.
    Outputs: status() dict.
    Side effects: sleep/wake Qwen; unload Flux except when the new role
    is flux. Raises ValueError for an unknown role.
    """
    role = str(role or "").strip().lower()
    if role not in {"qwen", "flux", "parts", "recon", "idle"}:
        raise ValueError("GPU role must be qwen, flux, parts, recon or idle")
    if role == "qwen":
        unload_flux()
        wake_qwen()
    elif role in {"flux", "parts", "recon"}:
        sleep_qwen()
        if role != "flux":
            unload_flux()
    else:
        unload_flux()
        sleep_qwen()
    _write_state(owner=role)
    return status()


# ---------------------------------------------------------------------------
# Claim / release and context managers
# ---------------------------------------------------------------------------

def _acquire_file_lock():
    """Take an exclusive flock on LOCK_PATH.

    Inputs: none.
    Outputs: file descriptor.
    Side effects: creates the lock file; blocks until the lock is held;
    stores the fd in _LOCK_FD.
    """
    global _LOCK_FD
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o644)
    import fcntl
    from stage_runtime import check_cancel
    try:
        deadline = time.monotonic() + float(os.getenv("U1_GPU_LOCK_TIMEOUT", "120"))
        while True:
            check_cancel()
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("GPU is busy. Retry when the active stage finishes.")
                time.sleep(.2)
    except BaseException:
        os.close(fd)
        raise
    _LOCK_FD = fd
    return fd


def _release_file_lock():
    """Drop the flock and close the fd.

    Inputs: none.
    Outputs: none.
    Side effects: unlock and close _LOCK_FD.
    """
    global _LOCK_FD
    fd = _LOCK_FD
    _LOCK_FD = None
    if fd is None:
        return
    import fcntl
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def claim(role):
    """Claim the GPU for role, nesting if the same role is already held.

    Inputs: role string.
    Outputs: status() dict.
    Side effects: RLock; flock; _switch. Nested same-role claims bump
    _DEPTH. A different role while held raises RuntimeError.
    """
    global _DEPTH, _ROLE
    role = str(role or "").strip().lower()
    with _THREAD:
        if _DEPTH and _ROLE == role:
            _DEPTH += 1
            return status()
        if _DEPTH and _ROLE != role:
            raise RuntimeError(f"GPU is already claimed for {_ROLE}")
        _acquire_file_lock()
        try:
            report = _switch(role)
        except Exception:
            _release_file_lock()
            raise
        _DEPTH = 1
        _ROLE = role
        return report


def release(restore="qwen", *, already_offloaded=False):
    """Drop one claim depth; on the last release, optionally restore a role.

    Inputs: restore role, default "qwen". Empty restore skips _switch.
    Outputs: status() dict.
    Side effects: may _switch; always clears depth and flock on the last
    release, even if restore raises.
    """
    global _DEPTH, _ROLE
    with _THREAD:
        if _DEPTH > 1:
            _DEPTH -= 1
            return status()
        try:
            if restore and _DEPTH:
                if already_offloaded and restore == "qwen":
                    # A hosted chat endpoint has no local process to restore.
                    base = model_url()
                    if LLAMA_META.is_file() or _reachable(base + "/health") or _reachable(base + "/v1/models"):
                        wake_qwen()
                        _write_state(owner="qwen")
                    else:
                        _write_state(owner="idle")
                else:
                    _switch(restore)
        finally:
            held = _DEPTH
            _DEPTH = 0
            _ROLE = ""
            if held:
                _release_file_lock()
        return status()


# Decorated: keep any docstring untouched; notes live in comments above.
# occupy claims role for the with-block and restores qwen unless the
# claimed role was already qwen. release() still drops the flock if
# restore fails; the caller then sees that restore error.
@contextmanager
def occupy(role, restore="qwen"):
    report = claim(role)
    try:
        yield report
    finally:
        try:
            release(restore=restore if role != "qwen" else "")
        except Exception:
            logging.exception("Failed to restore GPU after %s", role)
            raise


# Each HTTP client owns one renewable claim. A disconnected pod cannot
# leave the process-wide file lock held forever.
_leases = {}
LEASE_SECONDS = 120
_LEASE_LOST = threading.Event()


def lease_lost():
    """True when a remote claim stopped renewing and the coordinator may have released it."""
    return _LEASE_LOST.is_set()


def lease_action(path, payload):
    with _THREAD:
        if path == "/claim":
            report = claim(payload.get("role") or "qwen")
            token = secrets.token_hex(24)
            _leases[token] = time.monotonic() + LEASE_SECONDS
            return dict(report, token=token)
        token = payload.get("token")
        if token not in _leases:
            raise ValueError("Unknown GPU claim")
        if path == "/renew":
            _leases[token] = time.monotonic() + LEASE_SECONDS
            return {"ok": True}
        del _leases[token]
        return release(restore=payload.get("restore", "qwen"))


def reap_leases():
    while True:
        time.sleep(5)
        with _THREAD:
            for token, expiry in list(_leases.items()):
                if expiry <= time.monotonic():
                    del _leases[token]
                    try:
                        release(restore="")
                    except Exception:
                        logging.exception("Expired GPU claim cleanup failed")


def _renew_lease(base, token):
    """POST /renew and surface the coordinator error body on failure."""
    from urllib.error import HTTPError
    try:
        return http_json(base + "/renew", {"token": token}, timeout=8)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error") or detail
        except json.JSONDecodeError:
            pass
        raise RuntimeError(detail or f"GPU renew failed with HTTP {exc.code}") from exc


@contextmanager
def remote_occupy(role, restore="qwen"):
    """Require a successful coordinator claim before local inference."""
    base = os.environ.get("U1_GPU_URL", f"http://127.0.0.1:{PORT}")
    response = http_json(base + "/claim", {"role": role}, timeout=WAKE_WAIT + SLEEP_WAIT + 180)
    token = response["token"]
    done = threading.Event()
    _LEASE_LOST.clear()

    def renew():
        ok_wait = max(0.05, min(10.0, LEASE_SECONDS / 3))
        fail_wait = max(0.05, min(1.0, LEASE_SECONDS / 6))
        fail_limit = max(0.15, min(30.0, LEASE_SECONDS / 2))
        wait = ok_wait
        failed_since = None
        while not done.wait(wait):
            try:
                _renew_lease(base, token)
                failed_since = None
                wait = ok_wait
            except Exception as exc:
                logging.warning("GPU lease renewal failed: %s", exc)
                wait = fail_wait
                if failed_since is None:
                    failed_since = time.monotonic()
                unknown = "Unknown GPU claim" in str(exc)
                if unknown or time.monotonic() - failed_since >= fail_limit:
                    _LEASE_LOST.set()
                    return

    try:
        threading.Thread(target=renew, daemon=True).start()
        yield
        if _LEASE_LOST.is_set():
            raise RuntimeError("GPU claim expired")
    finally:
        done.set()
        try:
            http_json(base + "/release", {"token": token, "restore": restore if role != "qwen" else ""},
                      timeout=WAKE_WAIT + 30)
        except Exception:
            logging.exception("GPU lease release failed")
        _LEASE_LOST.clear()


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    """Loopback API: GET /status; POST /claim, /release, /sleep-qwen, /wake-qwen."""

    def _send(self, payload, code=200):
        """Write a JSON response.

        Inputs: payload dict; HTTP code.
        Outputs: none.
        Side effects: client socket write.
        """
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        """GET /status returns status(); anything else is 404."""
        if urlparse(self.path).path == "/status":
            self._send(status())
            return
        self._send({"error": "Not found"}, 404)

    def do_POST(self):
        """POST claim/release/sleep-qwen/wake-qwen. Failures return 503."""
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        try:
            if path in {"/claim", "/release", "/renew"}:
                self._send(lease_action(path, payload))
                return
            if path == "/sleep-qwen":
                self._send(sleep_qwen())
                return
            if path == "/wake-qwen":
                self._send(wake_qwen())
                return
        except Exception as exc:
            self._send({"error": str(exc)[:400], **status()}, 503)
            return
        self._send({"error": "Not found"}, 404)

    def log_message(self, *_args):
        """Silence access logs."""
        return


if __name__ == "__main__":
    threading.Thread(target=reap_leases, daemon=True).start()
    pid = _find_llama_pid()
    if pid:
        _save_llama_meta(pid)
    print(f"U1 GPU coordinator http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
