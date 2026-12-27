"""Loopback image endpoint. Prefer vLLM-Omni; fall back to a local FLUX loader."""
import base64
import gc
import json
import os
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from uuid import uuid4

from prompts import IMAGE_NEGATIVE, image_prompt

HOST = "127.0.0.1"
PORT = int(os.environ.get("U1_IMAGE_PORT", "47834"))
VLLM_PORT = int(os.environ.get("U1_VLLM_IMAGE_PORT", "8099"))
ROOT = Path(__file__).resolve().parent
MODEL = os.environ.get("U1_IMAGE_MODEL", "black-forest-labs/FLUX.1-schnell")
LOCK = threading.Lock()
STATE = {
    "loaded": False,
    "busy": False,
    "sleeping": True,
    "backend": "diffusers",
    "last_error": "",
    "model": MODEL,
}
PIPE = None
VLLM_PROC = None


def vllm_bin():
    local = ROOT / ".vllm/bin/vllm"
    if local.is_file():
        return str(local)
    return shutil.which("vllm")


def vllm_url(path=""):
    return f"http://{HOST}:{VLLM_PORT}{path}"


def http_json(url, payload=None, timeout=8):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url, data=data, method="GET" if payload is None else "POST",
                  headers={"Content-Type": "application/json", "Accept": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        raw = response.read().decode("utf-8", "replace") or "{}"
        return json.loads(raw)


def vllm_ready():
    try:
        http_json(vllm_url("/v1/models"), timeout=1.5)
        return True
    except (URLError, TimeoutError, ValueError, OSError, json.JSONDecodeError):
        return False


def choose_backend():
    forced = os.environ.get("U1_IMAGE_BACKEND", "").strip().lower()
    if forced in {"vllm", "diffusers"}:
        return forced
    return "vllm" if vllm_bin() else "diffusers"


def status():
    STATE["backend"] = choose_backend()
    sleeping = STATE["sleeping"]
    if STATE["backend"] == "vllm" and vllm_ready():
        try:
            info = http_json(vllm_url("/is_sleeping"), timeout=1.5)
            sleeping = bool(info.get("is_sleeping", info.get("sleeping", sleeping)))
        except Exception:
            pass
    return {
        "service": True,
        "loaded": STATE["loaded"] and not sleeping,
        "sleeping": sleeping,
        "busy": STATE["busy"],
        "backend": STATE["backend"],
        "model": STATE["model"],
        "last_error": STATE["last_error"],
        "endpoint": f"http://{HOST}:{PORT}",
        "vllm": vllm_url() if STATE["backend"] == "vllm" else "",
    }


def start_vllm():
    global VLLM_PROC
    if vllm_ready():
        return
    binary = vllm_bin()
    if not binary:
        raise RuntimeError("Run make setup-vllm first")
    env = os.environ.copy()
    env["VLLM_SERVER_DEV_MODE"] = "1"
    log = (ROOT / "outputs" / "vllm-image.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    VLLM_PROC = subprocess.Popen(
        [
            binary, "serve", MODEL, "--omni",
            "--host", HOST, "--port", str(VLLM_PORT),
            "--enable-sleep-mode", "--enable-cpu-offload",
            "--served-model-name", "u1-image",
        ],
        cwd=ROOT,
        env=env,
        stdout=log.open("a"),
        stderr=subprocess.STDOUT,
    )
    for _ in range(120):
        if vllm_ready():
            return
        if VLLM_PROC.poll() is not None:
            raise RuntimeError(f"vLLM image server exited. See {log}")
        time.sleep(1)
    raise RuntimeError("vLLM image server did not become ready")


def vllm_sleep():
    for path, payload in (
        ("/sleep?level=1", None),
        ("/v1/omni/sleep", {"level": 1, "stage_ids": [0]}),
    ):
        try:
            http_json(vllm_url(path), payload or {}, timeout=30)
            STATE["sleeping"] = True
            STATE["loaded"] = False
            return
        except Exception:
            continue
    raise RuntimeError("vLLM sleep request failed")


def vllm_wake():
    for path, payload in (
        ("/wake_up", None),
        ("/v1/omni/wakeup", {"stage_ids": [0]}),
    ):
        try:
            http_json(vllm_url(path), payload or {}, timeout=60)
            STATE["sleeping"] = False
            STATE["loaded"] = True
            return
        except Exception:
            continue
    raise RuntimeError("vLLM wake request failed")


def load_diffusers():
    global PIPE
    if PIPE is not None:
        STATE["loaded"] = True
        STATE["sleeping"] = False
        return
    import torch
    from diffusers import FluxPipeline
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for the image endpoint")
    pipe = FluxPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    PIPE = pipe
    STATE["loaded"] = True
    STATE["sleeping"] = False
    STATE["last_error"] = ""


def unload_diffusers():
    global PIPE
    pipe = PIPE
    PIPE = None
    STATE["loaded"] = False
    STATE["sleeping"] = True
    if pipe is not None:
        del pipe
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def load():
    STATE["backend"] = choose_backend()
    if STATE["backend"] == "vllm":
        start_vllm()
        vllm_wake()
    else:
        load_diffusers()
    STATE["last_error"] = ""
    return status()


def unload():
    STATE["backend"] = choose_backend()
    if STATE["backend"] == "vllm" and vllm_ready():
        vllm_sleep()
    else:
        unload_diffusers()
    return status()


def generate_vllm(prompt, dest, system=None, seed=42):
    body = {
        "model": "u1-image",
        "prompt": image_prompt(prompt, system),
        "size": "896x896",
        "seed": int(seed),
        "n": 1,
    }
    data = http_json(vllm_url("/v1/images/generations"), body, timeout=600)
    item = (data.get("data") or [{}])[0]
    raw = item.get("b64_json")
    if not raw:
        raise RuntimeError("vLLM image endpoint returned no image")
    dest.write_bytes(base64.b64decode(raw))
    return {"file": str(dest), "prompt": body["prompt"], "backend": "vllm"}


def generate_diffusers(prompt, dest, system=None, seed=42):
    import torch
    image = PIPE(
        image_prompt(prompt, system),
        negative_prompt=IMAGE_NEGATIVE,
        width=896,
        height=896,
        guidance_scale=0.0,
        num_inference_steps=4,
        max_sequence_length=256,
        generator=torch.Generator("cpu").manual_seed(int(seed)),
    ).images[0]
    image.save(dest)
    return {"file": str(dest), "prompt": image_prompt(prompt, system), "backend": "diffusers"}


def generate(prompt, dest, system=None, seed=42):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    load()
    try:
        if STATE["backend"] == "vllm":
            return generate_vllm(prompt, dest, system, seed)
        return generate_diffusers(prompt, dest, system, seed)
    finally:
        unload()


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload, status=200, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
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
        if path not in {"/load", "/unload", "/generate"}:
            self._send({"error": "Not found"}, 404)
            return
        if not LOCK.acquire(blocking=False):
            self._send({"error": "Image endpoint is busy"}, 409)
            return
        STATE["busy"] = True
        try:
            if path == "/load":
                self._send(load())
            elif path == "/unload":
                self._send(unload())
            else:
                name = Path(payload.get("filename") or f"{uuid4().hex}.png").name
                dest = ROOT / "inputs" / name
                result = generate(payload.get("prompt", ""), dest, payload.get("system"), payload.get("seed", 42))
                result.update(status())
                self._send(result)
        except Exception as exc:
            STATE["last_error"] = str(exc)[:400]
            try:
                unload()
            except Exception:
                pass
            STATE["busy"] = False
            self._send({"error": STATE["last_error"], **status()}, 503)
        finally:
            STATE["busy"] = False
            LOCK.release()

    def log_message(self, *_args):
        return


if __name__ == "__main__":
    print(f"U1 image endpoint http://{HOST}:{PORT} backend={choose_backend()}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
