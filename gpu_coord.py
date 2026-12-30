"""Hand the primary GPU between Qwen, Flux and PartCrafter."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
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
SLEEP_WAIT = float(os.environ.get("U1_GPU_SLEEP_WAIT", "25"))
WAKE_WAIT = float(os.environ.get("U1_GPU_WAKE_WAIT", "180"))

_THREAD = threading.RLock()
_DEPTH = 0
_ROLE = ""
_LOCK_FD = None


def model_url():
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
    try:
        with urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def _read_state():
    if STATE_PATH.is_file():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def _write_state(**fields):
    state = _read_state()
    state.update(fields)
    state["updated"] = time.time()
    STATE_PATH.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def served_chat_model(base=None):
    try:
        data = http_json((base or model_url()) + "/v1/models", timeout=2)
        items = data.get("data") or []
        if items:
            return items[0].get("id") or items[0].get("name") or "local"
    except Exception:
        pass
    return "local"


def llama_props(base=None):
    try:
        return http_json((base or model_url()) + "/props", timeout=5)
    except Exception:
        return {}


def qwen_runtime(base=None):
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
    try:
        return http_json(IMAGE + "/status", timeout=2)
    except Exception as exc:
        return {"service": False, "error": str(exc)[:200]}


def status():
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


def _llama_busy(base):
    try:
        slots = http_json(base + "/slots", timeout=1.5)
    except Exception:
        return False
    if isinstance(slots, list):
        return any(item.get("is_processing") for item in slots if isinstance(item, dict))
    return False


def _wait_llama_sleep(base, timeout=SLEEP_WAIT):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if llama_props(base).get("is_sleeping"):
            return True
        time.sleep(0.3)
    return bool(llama_props(base).get("is_sleeping"))


def _pid_from(path):
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return 0


def _find_llama_pid():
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
    for _ in range(20):
        try:
            http_json(IMAGE + "/offload", {}, timeout=60)
            break
        except Exception:
            try:
                http_json(IMAGE + "/unload", {"hold": True}, timeout=60)
                break
            except Exception:
                time.sleep(0.25)
    return image_status()


def _switch(role):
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


def _acquire_file_lock():
    global _LOCK_FD
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o644)
    import fcntl
    fcntl.flock(fd, fcntl.LOCK_EX)
    _LOCK_FD = fd
    return fd


def _release_file_lock():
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


def release(restore="qwen"):
    global _DEPTH, _ROLE
    with _THREAD:
        if _DEPTH > 1:
            _DEPTH -= 1
            return status()
        try:
            if restore and _DEPTH:
                _switch(restore)
        finally:
            held = _DEPTH
            _DEPTH = 0
            _ROLE = ""
            if held:
                _release_file_lock()
        return status()


@contextmanager
def occupy(role, restore="qwen"):
    claim(role)
    try:
        yield status()
    finally:
        try:
            release(restore=restore if role != "qwen" else "")
        except Exception:
            release(restore="")


@contextmanager
def remote_occupy(role, restore="qwen"):
    """Claim the GPU through the loopback coordinator. Used by the pod."""
    base = os.environ.get("U1_GPU_URL", f"http://127.0.0.1:{PORT}")
    claimed = False
    try:
        http_json(base + "/claim", {"role": role}, timeout=WAKE_WAIT + SLEEP_WAIT + 30)
        claimed = True
    except Exception:
        claimed = False
    try:
        yield
    finally:
        if claimed:
            try:
                http_json(
                    base + "/release",
                    {"restore": restore if role != "qwen" else ""},
                    timeout=WAKE_WAIT + 30,
                )
            except Exception:
                pass


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload, code=200):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if urlparse(self.path).path == "/status":
            self._send(status())
            return
        self._send({"error": "Not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        try:
            if path == "/claim":
                self._send(claim(payload.get("role") or "qwen"))
                return
            if path == "/release":
                self._send(release(restore=payload.get("restore", "qwen")))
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
        return


if __name__ == "__main__":
    pid = _find_llama_pid()
    if pid:
        _save_llama_meta(pid)
    print(f"U1 GPU coordinator http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
