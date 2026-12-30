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

from lora import list_loras, lora_scale, lora_trigger, resolve_lora
from prompts import IMAGE_NEGATIVE, image_prompt
from u1_dev import enabled as dev_enabled, image_size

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
    "lora": "",
    "lora_scale": 1.0,
    "steps": 0,
}
PROGRESS = {
    "phase": "idle",
    "step": 0,
    "steps": 0,
    "percent": 0,
    "message": "Idle",
    "started": 0,
    "draft": 0,
    "drafts": 0,
    "elapsed": 0,
}
PIPE = None
IMG_PIPE = None
VLLM_PROC = None
LOAD_HOST_MB = int(os.environ.get("U1_FLUX_LOAD_HOST_MB", "28000"))
GEN_HOST_MB = int(os.environ.get("U1_FLUX_GEN_HOST_MB", "4096"))
HOLD_HOST_MB = int(os.environ.get("U1_FLUX_HOLD_HOST_MB", "6144"))
RSS_LIMIT_MB = int(os.environ.get("U1_FLUX_RSS_MB", "42000"))


def set_progress(phase, step=0, steps=0, message=""):
    total = int(steps or 0)
    current = int(step or 0)
    if phase == "idle":
        percent = 0
        PROGRESS["started"] = 0
        PROGRESS["draft"] = 0
        PROGRESS["drafts"] = 0
    elif total:
        percent = max(0, min(99, int(100 * current / total)))
    elif phase == "loading":
        percent = 8
    elif phase == "unloading":
        percent = 96
    else:
        percent = 20
    started = float(PROGRESS.get("started") or 0)
    elapsed = max(0, int(time.time() - started)) if started and phase != "idle" else 0
    PROGRESS.update({
        "phase": phase,
        "step": current,
        "steps": total,
        "percent": percent,
        "message": message or phase,
        "elapsed": elapsed,
    })
    STATE["steps"] = total


def live_progress():
    progress = dict(PROGRESS)
    started = float(progress.get("started") or 0)
    if STATE.get("busy") and started:
        progress["elapsed"] = max(0, int(time.time() - started))
        draft = int(progress.get("draft") or 0)
        drafts = int(progress.get("drafts") or 0)
        step = int(progress.get("step") or 0)
        steps = int(progress.get("steps") or 0)
        bits = []
        if drafts:
            bits.append(f"draft {draft or 1}/{drafts}")
        if steps:
            bits.append(f"step {step}/{steps}")
        elif progress.get("phase") and progress.get("phase") != "idle":
            bits.append(str(progress.get("phase")))
        if progress["elapsed"]:
            bits.append(f"{progress['elapsed']}s")
        if bits:
            progress["message"] = "Flux " + " · ".join(bits)
    return progress


def on_flux_step(pipe, step, timestep, callback_kwargs):
    total = int(STATE.get("steps") or 0)
    current = int(step) + 1
    set_progress("generating", current, total, f"Flux step {current}/{total or '?'}")
    return callback_kwargs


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
    return "vllm" if vllm_bin() and vllm_ready() else "diffusers"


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
        "lora": STATE.get("lora") or "",
        "lora_scale": STATE.get("lora_scale", 1.0),
        "loras": list_loras(),
        "last_error": STATE["last_error"],
        "progress": live_progress(),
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
        start_new_session=True,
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


def host_memory():
    info = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        key, raw = line.split(":", 1)
        info[key] = int(raw.strip().split()[0])
    return {
        "available_mb": info.get("MemAvailable", 0) // 1024,
        "swap_free_mb": info.get("SwapFree", 0) // 1024,
    }


def ensure_memory(need_load=False):
    mem = host_memory()
    need = LOAD_HOST_MB if need_load else GEN_HOST_MB
    if mem["available_mb"] < need:
        raise RuntimeError(
            f"Not enough system memory for Flux ({mem['available_mb']} MB free, {need} MB required). "
            "Wait for the current draft to finish, then retry."
        )
    return mem


def reclaim_cuda():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def release_offload(pipe):
    if pipe is None:
        return
    for name in ("maybe_free_model_hooks", "remove_all_hooks"):
        method = getattr(pipe, name, None)
        if method is None:
            continue
        try:
            method()
        except Exception:
            pass


def arm_offload(pipe):
    if pipe is None:
        return pipe
    hooks = getattr(pipe, "_all_hooks", None) or []
    if not hooks:
        pipe.enable_model_cpu_offload()
    if getattr(pipe, "vae", None) is not None:
        pipe.vae.enable_tiling()
    return pipe


def process_rss_mb():
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) // 1024
    return 0


def pipeline_dtype(pipe):
    if pipe is None:
        return None
    for name in ("transformer", "vae", "text_encoder_2", "text_encoder"):
        module = getattr(pipe, name, None)
        if module is None:
            continue
        try:
            return next(module.parameters()).dtype
        except (StopIteration, AttributeError):
            continue
    return None


def ensure_bf16(pipe):
    import torch
    dtype = pipeline_dtype(pipe)
    if dtype is not None and dtype != torch.bfloat16:
        raise RuntimeError(f"Flux weights were cast to {dtype} and were unloaded to protect system memory")
    return pipe


def ensure_rss():
    rss = process_rss_mb()
    if rss > RSS_LIMIT_MB:
        raise RuntimeError(f"Flux used {rss} MB of system memory and was unloaded")
    return rss


def memory_failure(exc):
    text = str(exc).lower()
    return isinstance(exc, MemoryError) or "out of memory" in text or ("cuda" in text and "memory" in text)


def clear_lora(pipe):
    if pipe is None:
        return
    for name in ("unfuse_lora", "unload_lora_weights"):
        method = getattr(pipe, name, None)
        if method is None:
            continue
        try:
            method()
        except Exception:
            pass
    STATE["lora"] = ""
    STATE["lora_scale"] = 1.0


def apply_lora(pipe, name, scale=1.0):
    clear_lora(pipe)
    if not name:
        return
    try:
        import peft  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Install PEFT in the image environment before loading a LoRA") from exc
    path = resolve_lora(name)
    pipe.load_lora_weights(str(path.parent), weight_name=path.name)
    weight = lora_scale(scale)
    try:
        pipe.set_adapters(["default"], adapter_weights=[weight])
    except Exception:
        if hasattr(pipe, "fuse_lora"):
            pipe.fuse_lora(lora_scale=weight)
    STATE["lora"] = path.name
    STATE["lora_scale"] = weight


def load_diffusers(lora="", scale=1.0):
    global PIPE
    if PIPE is None:
        import torch
        from diffusers import FluxPipeline
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for the image endpoint")
        ensure_memory(need_load=True)
        set_progress("loading", 0, 0, "Loading Flux")
        pipe = FluxPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
        PIPE = ensure_bf16(arm_offload(pipe))
        ensure_rss()
    apply_lora(PIPE, lora, scale)
    STATE["loaded"] = True
    STATE["sleeping"] = False
    STATE["last_error"] = ""


def unload_diffusers():
    global PIPE, IMG_PIPE
    pipes = [IMG_PIPE, PIPE]
    PIPE = None
    IMG_PIPE = None
    STATE["loaded"] = False
    STATE["sleeping"] = True
    STATE["lora"] = ""
    STATE["lora_scale"] = 1.0
    set_progress("unloading", 0, 0, "Unloading Flux")
    for pipe in pipes:
        if pipe is None:
            continue
        release_offload(pipe)
        clear_lora(pipe)
        for name in list(getattr(pipe, "components", {}) or {}):
            try:
                setattr(pipe, name, None)
            except Exception:
                pass
        del pipe
    reclaim_cuda()
    set_progress("idle", 0, 0, "Idle")


def txt2img_pipeline():
    if IMG_PIPE is not None:
        release_offload(IMG_PIPE)
    return arm_offload(PIPE)


def img2img_pipeline():
    # ComfyUI Flux img2img keeps one loaded model, VAE-encodes the source image,
    # then samples with denoise. Build the img2img wrapper from those same modules
    # and never recast or reload the weights.
    global IMG_PIPE
    from diffusers import FluxImg2ImgPipeline
    release_offload(PIPE)
    if IMG_PIPE is None:
        IMG_PIPE = FluxImg2ImgPipeline(
            scheduler=PIPE.scheduler,
            vae=PIPE.vae,
            text_encoder=PIPE.text_encoder,
            tokenizer=PIPE.tokenizer,
            text_encoder_2=PIPE.text_encoder_2,
            tokenizer_2=PIPE.tokenizer_2,
            transformer=PIPE.transformer,
            image_encoder=getattr(PIPE, "image_encoder", None),
            feature_extractor=getattr(PIPE, "feature_extractor", None),
        )
    pipe = ensure_bf16(arm_offload(IMG_PIPE))
    ensure_rss()
    return pipe


def load(lora="", scale=1.0):
    STATE["backend"] = "diffusers" if lora else choose_backend()
    if STATE["backend"] == "vllm":
        start_vllm()
        vllm_wake()
    else:
        load_diffusers(lora, scale)
    STATE["last_error"] = ""
    return status()


def unload():
    if PIPE is not None or STATE.get("backend") == "diffusers":
        unload_diffusers()
    elif STATE.get("backend") == "vllm" and vllm_ready():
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
    set_progress("generating", 0, 0, "Generating Flux image")
    data = http_json(vllm_url("/v1/images/generations"), body, timeout=600)
    item = (data.get("data") or [{}])[0]
    raw = item.get("b64_json")
    if not raw:
        raise RuntimeError("vLLM image endpoint returned no image")
    dest.write_bytes(base64.b64decode(raw))
    return {"file": str(dest), "prompt": body["prompt"], "backend": "vllm"}


def resolve_source_image(value):
    raw = str(value or "").strip()
    if not raw:
        return None
    rel = Path(raw)
    if rel.is_absolute():
        path = rel.resolve()
        path.relative_to(ROOT)
    else:
        if ".." in rel.parts:
            raise ValueError("Source image must stay under inputs/ or outputs/")
        path = (ROOT / rel).resolve()
        path.relative_to(ROOT)
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not path.is_file():
        raise ValueError("Choose a PNG or JPEG draft under inputs/ or outputs/")
    if path.parts and ROOT in path.parents:
        top = path.relative_to(ROOT).parts[0]
        if top not in {"inputs", "outputs"}:
            raise ValueError("Source image must stay under inputs/ or outputs/")
    return path


def generate_diffusers(prompt, dest, system=None, seed=42):
    import torch
    steps = 4
    pipe = txt2img_pipeline()
    set_progress("generating", 0, steps, f"Flux step 0/{steps}")
    image = pipe(
        image_prompt(prompt, system),
        negative_prompt=IMAGE_NEGATIVE,
        width=image_size(),
        height=image_size(),
        guidance_scale=0.0,
        num_inference_steps=steps,
        max_sequence_length=256,
        generator=torch.Generator("cpu").manual_seed(int(seed)),
        callback_on_step_end=on_flux_step,
    ).images[0]
    image.save(dest)
    return {
        "file": str(dest),
        "prompt": image_prompt(prompt, system),
        "backend": "diffusers",
        "lora": STATE.get("lora") or "",
        "lora_scale": STATE.get("lora_scale", 1.0),
    }


def generate_img2img(prompt, dest, source, system=None, seed=42, strength=0.62):
    import torch
    from PIL import Image
    size = image_size()
    init = Image.open(source).convert("RGB").resize((size, size))
    pipe = img2img_pipeline()
    steps = 8
    set_progress("generating", 0, steps, f"Flux step 0/{steps}")
    image = pipe(
        image_prompt(prompt, system),
        image=init,
        strength=float(strength),
        width=size,
        height=size,
        guidance_scale=0.0,
        num_inference_steps=steps,
        max_sequence_length=256,
        generator=torch.Generator("cpu").manual_seed(int(seed)),
        callback_on_step_end=on_flux_step,
    ).images[0]
    image.save(dest)
    return {
        "file": str(dest),
        "prompt": image_prompt(prompt, system),
        "backend": "diffusers-img2img",
        "source": str(source),
        "strength": float(strength),
        "lora": STATE.get("lora") or "",
        "lora_scale": STATE.get("lora_scale", 1.0),
    }


def generate(prompt, dest, system=None, seed=42, lora="", scale=1.0, trigger="", image="", strength=0.62, hold=False, draft=0, drafts=0):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = str(prompt or "")
    cue = lora_trigger(trigger)
    if cue:
        text = f"{cue}, {text}".strip(", ")
    source = resolve_source_image(image)
    from gpu_coord import claim, release
    claim("flux")
    held = False
    PROGRESS["started"] = time.time()
    PROGRESS["draft"] = int(draft or 0)
    PROGRESS["drafts"] = int(drafts or 0)
    try:
        ensure_memory(need_load=PIPE is None)
        if source or lora:
            STATE["backend"] = "diffusers"
            load_diffusers(lora, scale)
        else:
            load(lora, scale)
        if source:
            result = generate_img2img(text, dest, source, system, seed, strength)
        elif STATE["backend"] == "vllm":
            result = generate_vllm(text, dest, system, seed)
        else:
            result = generate_diffusers(text, dest, system, seed)
        reclaim_cuda()
        ensure_bf16(IMG_PIPE or PIPE)
        ensure_rss()
        if hold and host_memory()["available_mb"] >= HOLD_HOST_MB:
            held = True
            return result
        unload()
        return result
    except Exception as exc:
        try:
            unload()
        except Exception:
            pass
        if memory_failure(exc):
            raise RuntimeError("Flux ran out of memory and was unloaded. Retry the draft.") from exc
        raise
    finally:
        release("" if held else "qwen")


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
        path = urlparse(self.path).path
        if path in {"/status", "/progress"}:
            self._send(status() if path == "/status" else {"progress": dict(PROGRESS), "busy": STATE["busy"]})
            return
        if path == "/loras":
            self._send({"loras": list_loras()})
            return
        self._send({"error": "Not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if path not in {"/load", "/unload", "/offload", "/generate"}:
            self._send({"error": "Not found"}, 404)
            return
        if not LOCK.acquire(blocking=False):
            self._send({"error": "Image endpoint is busy"}, 409)
            return
        STATE["busy"] = True
        try:
            if path == "/load":
                from gpu_coord import claim
                claim("flux")
                self._send(load())
            elif path == "/offload" or (path == "/unload" and payload.get("hold")):
                self._send(unload())
            elif path == "/unload":
                from gpu_coord import release
                try:
                    self._send(unload())
                finally:
                    release("qwen")
            else:
                raw = str(payload.get("path") or payload.get("filename") or f"{uuid4().hex}.png")
                rel = Path(raw)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError("Image path must stay under inputs/ or outputs/")
                if rel.parts and rel.parts[0] in {"inputs", "outputs"}:
                    dest = (ROOT / rel).resolve()
                    dest.relative_to(ROOT)
                else:
                    dest = ROOT / "inputs" / Path(raw).name
                dest.parent.mkdir(parents=True, exist_ok=True)
                result = generate(
                    payload.get("prompt", ""),
                    dest,
                    payload.get("system"),
                    payload.get("seed", 42),
                    payload.get("lora") or "",
                    payload.get("lora_scale", 1.0),
                    payload.get("lora_trigger") or "",
                    payload.get("image") or payload.get("source") or "",
                    payload.get("strength", 0.62),
                    bool(payload.get("hold")),
                    payload.get("draft") or 0,
                    payload.get("drafts") or 0,
                )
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


def stop_image_children(*_args):
    proc = VLLM_PROC
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
    raise SystemExit(0)


if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGTERM, stop_image_children)
    signal.signal(signal.SIGINT, stop_image_children)
    print(f"U1 image endpoint http://{HOST}:{PORT} backend={choose_backend()}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
