"""Loopback image endpoint. Serve FLUX profiles with Diffusers or Auto with optional vLLM-Omni.

Role
----
This process owns FLUX.1 Schnell and FLUX.2 Klein for the studio. It loads the model,
samples txt2img or img2img, optionally applies a LoRA, then sleeps or
unloads so Qwen or PartCrafter can use the GPU. Host RAM is checked
before load and after generate; weights that leave bf16 or a process
that grows past the RSS cap are unloaded.

How it is started
-----------------
`make image` runs `python3 image_service.py`. The pod starts the same
script. Listen address is 127.0.0.1 and U1_IMAGE_PORT (default 47834).
vLLM-Omni, when used, is a child on U1_VLLM_IMAGE_PORT (default 8099).

How it connects
---------------
mini_pipeline.generate_image() POSTs /generate. gpu_coord.py GETs
/status and POSTs /offload or /unload when handing the GPU back to
Qwen. lora.py resolves adapters. prompts.py builds the Flux text.
u1_dev.image_size() sets Diffusers width and height. gpu_coord.claim
("flux") / release() serialize the primary GPU. LoRA or img2img always
use the Diffusers backend.
"""
import base64
import gc
import json
import math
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

from lora import check_lora, list_loras, lora_scale, lora_trigger, resolve_lora
from prompts import IMAGE_NEGATIVE, image_prompt, image_redraft_prompt
from u1_dev import enabled as dev_enabled, image_size
import gen_settings
import image_profiles

HOST = "127.0.0.1"
PORT = int(os.environ.get("U1_IMAGE_PORT", "47834"))
VLLM_PORT = int(os.environ.get("U1_VLLM_IMAGE_PORT", "8099"))
ROOT = Path(__file__).resolve().parent
MODEL, _ = image_profiles.resolve("auto")
# One generate/load/unload at a time. A second POST gets 409.
LOCK = threading.Lock()
_CANCEL_LOCK = threading.Lock()


def cancel_request(request_id):
    with _CANCEL_LOCK:
        if not request_id or request_id != STATE.get("request_id"):
            return False
        STATE["cancel"] = True
        return True

STATE = {
    "loaded": False,
    "busy": False,
    "sleeping": True,
    "backend": "diffusers",
    "last_error": "",
    "model": MODEL,
    "profile": "auto",
    "size": None,
    "metrics": {},
    "lora": "",
    "lora_scale": 1.0,
    "steps": 0,
    "cancel": False,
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
# Host RAM floors in megabytes. Load needs a large free pool because
# Flux weights are staged through system memory; generate needs less
# once the model is resident; hold keeps Flux only if this much remains.
LOAD_HOST_MB = int(os.environ.get("U1_FLUX_LOAD_HOST_MB", "28000"))
GEN_HOST_MB = int(os.environ.get("U1_FLUX_GEN_HOST_MB", "4096"))
HOLD_HOST_MB = int(os.environ.get("U1_FLUX_HOLD_HOST_MB", "6144"))
RSS_LIMIT_MB = int(os.environ.get("U1_FLUX_RSS_MB", "42000"))


# ---------------------------------------------------------------------------
# Progress reporting
# ---------------------------------------------------------------------------

def set_progress(phase, step=0, steps=0, message=""):
    """Update the module PROGRESS dict the studio polls.

    Inputs: phase name; current step; total steps; optional message.
    Outputs: none.
    Side effects: mutates PROGRESS and STATE["steps"]. Percent is capped
    at 99 until idle so the bar does not claim 100 before unload.
    Units: elapsed is whole seconds.
    """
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
    """Copy PROGRESS and refresh elapsed/message while a job is busy.

    Inputs: none.
    Outputs: progress dict. When busy, message becomes
    "Flux draft i/n · step s/t · Ns".
    Side effects: none on PROGRESS; returns a new dict.
    """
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
    """Diffusers callback_on_step_end: record 1-based step progress.

    Inputs: pipe, step (0-based), timestep, callback_kwargs (Diffusers).
    Outputs: callback_kwargs unchanged, as Diffusers requires.
    Side effects: set_progress("generating", ...).
    """
    if STATE.get("cancel"):
        raise InterruptedError("Cancelled by user")
    total = int(STATE.get("steps") or 0)
    current = int(step) + 1
    set_progress("generating", current, total, f"Flux step {current}/{total or '?'}")
    return callback_kwargs


# ---------------------------------------------------------------------------
# vLLM-Omni backend
# ---------------------------------------------------------------------------

def vllm_bin():
    """Path to the vllm executable.

    Inputs: none.
    Outputs: str path from .vllm/bin/vllm or PATH, or None.
    Side effects: may search PATH.
    """
    local = ROOT / ".vllm/bin/vllm"
    if local.is_file():
        return str(local)
    return shutil.which("vllm")


def vllm_url(path=""):
    """URL of the local vLLM image server.

    Inputs: optional path beginning with /.
    Outputs: http://127.0.0.1:<VLLM_PORT><path>
    Side effects: none.
    """
    return f"http://{HOST}:{VLLM_PORT}{path}"


def http_json(url, payload=None, timeout=8):
    """GET or POST JSON. payload None means GET.

    Inputs: url; optional payload dict; timeout seconds.
    Outputs: parsed JSON object.
    Side effects: HTTP request. Raises on network or JSON errors.
    """
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url, data=data, method="GET" if payload is None else "POST",
                  headers={"Content-Type": "application/json", "Accept": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        raw = response.read().decode("utf-8", "replace") or "{}"
        return json.loads(raw)


def vllm_ready():
    """True when GET /v1/models on the vLLM image port succeeds.

    Inputs: none.
    Outputs: bool.
    Side effects: HTTP GET with 1.5 s timeout.
    """
    try:
        http_json(vllm_url("/v1/models"), timeout=1.5)
        return True
    except (URLError, TimeoutError, ValueError, OSError, json.JSONDecodeError):
        return False


def choose_backend():
    """Pick vllm or diffusers.

    Inputs: none; U1_IMAGE_BACKEND can force either name.
    Outputs: "vllm" or "diffusers". vLLM is used only when the binary
    exists AND the server already answers /v1/models.
    Side effects: may probe the vLLM port.
    """
    forced = os.environ.get("U1_IMAGE_BACKEND", "").strip().lower()
    if forced in {"vllm", "diffusers"}:
        return forced
    return "vllm" if vllm_bin() and vllm_ready() else "diffusers"


def status():
    """Public status document for GET /status.

    Inputs: none.
    Outputs: dict with service, loaded, sleeping, busy, backend, model,
    lora, loras, last_error, progress, endpoint, vllm.
    Side effects: may query vLLM /is_sleeping.
    loaded is True only when STATE says loaded and the backend is awake.
    """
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
        "profile": STATE["profile"],
        "metrics": STATE["metrics"],
        "installed_profiles": image_profiles.available(),
        "lora": STATE.get("lora") or "",
        "lora_scale": STATE.get("lora_scale", 1.0),
        "loras": list_loras(),
        "last_error": STATE["last_error"],
        "progress": live_progress(),
        "endpoint": f"http://{HOST}:{PORT}",
        "vllm": vllm_url() if STATE["backend"] == "vllm" else "",
    }


def start_vllm():
    """Launch vLLM-Omni if it is not already answering.

    Inputs: none.
    Outputs: none. Raises if the binary is missing, the child exits, or
    120 one-second polls never see /v1/models.
    Side effects: Popen in a new session; appends outputs/vllm-image.log.
    Sleep mode and CPU offload are enabled so the coordinator can park
    Flux without killing the server.
    """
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
    """Ask vLLM to sleep (level 1) and mark STATE unloaded.

    Inputs: none.
    Outputs: none. Raises if both sleep URLs fail.
    Side effects: HTTP POST; STATE sleeping/loaded.
    """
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
    """Wake a sleeping vLLM image server.

    Inputs: none.
    Outputs: none. Raises if both wake URLs fail.
    Side effects: HTTP POST; STATE sleeping/loaded.
    """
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


# ---------------------------------------------------------------------------
# Host memory, CUDA reclaim, dtype and RSS guards
# ---------------------------------------------------------------------------

def host_memory():
    """Read MemAvailable and SwapFree from /proc/meminfo.

    Inputs: none.
    Outputs: dict available_mb, swap_free_mb.
    Side effects: reads /proc/meminfo.
    Units: megabytes (kB values divided by 1024).
    """
    info = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        key, raw = line.split(":", 1)
        info[key] = int(raw.strip().split()[0])
    return {
        "available_mb": info.get("MemAvailable", 0) // 1024,
        "swap_free_mb": info.get("SwapFree", 0) // 1024,
    }


def ensure_memory(need_load=False):
    """Refuse a draft when MemAvailable is below the load or generate floor.

    Inputs: need_load True uses LOAD_HOST_MB, else GEN_HOST_MB.
    Outputs: host_memory() dict.
    Side effects: none besides reading meminfo. Raises RuntimeError.
    Units: megabytes.
    """
    mem = host_memory()
    need = LOAD_HOST_MB if need_load else GEN_HOST_MB
    if mem["available_mb"] < need:
        raise RuntimeError(
            f"Not enough system memory for Flux ({mem['available_mb']} MB free, {need} MB required). "
            "Wait for the current draft to finish, then retry."
        )
    return mem


def reclaim_cuda():
    """Drop Python, CUDA and glibc caches after generate or unload.

    Inputs: none.
    Outputs: none.
    Side effects: gc.collect, torch.cuda.empty_cache/ipc_collect,
    malloc_trim. Failures are swallowed so unload still proceeds.
    """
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
    """Remove Diffusers CPU-offload hooks so modules can be freed.

    Inputs: pipe or None.
    Outputs: none.
    Side effects: calls maybe_free_model_hooks / remove_all_hooks.
    """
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
    """Enable model CPU offload and VAE tiling if not already hooked.

    Inputs: pipe or None.
    Outputs: the same pipe.
    Side effects: enable_model_cpu_offload and vae.enable_tiling.
    Offload keeps peak VRAM down on the 5090 while Qwen may still hold
    host RAM.
    """
    if pipe is None:
        return pipe
    hooks = getattr(pipe, "_all_hooks", None) or []
    if not hooks:
        pipe.enable_model_cpu_offload()
    if getattr(pipe, "vae", None) is not None:
        pipe.vae.enable_tiling()
    return pipe


def process_rss_mb():
    """Resident set size of this process.

    Inputs: none.
    Outputs: int megabytes, or 0 if VmRSS is missing.
    Side effects: reads /proc/self/status.
    Units: megabytes.
    """
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) // 1024
    return 0


def pipeline_dtype(pipe):
    """dtype of the first available Flux submodule parameters.

    Inputs: pipe or None.
    Outputs: torch dtype or None.
    Side effects: none.
    """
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
    """Unload path trigger: Flux must stay bfloat16.

    Inputs: pipe.
    Outputs: pipe. Raises RuntimeError if dtype is set and is not bf16.
    Side effects: none besides the check. A float32 cast would inflate
    host RAM; the caller unloads on this error.
    """
    import torch
    dtype = pipeline_dtype(pipe)
    if dtype is not None and dtype != torch.bfloat16:
        raise RuntimeError(f"Flux weights were cast to {dtype} and were unloaded to protect system memory")
    return pipe


def ensure_rss():
    """Unload path trigger: process RSS must stay under RSS_LIMIT_MB.

    Inputs: none.
    Outputs: current RSS in MB. Raises RuntimeError above the cap.
    Side effects: reads /proc/self/status.
    """
    rss = process_rss_mb()
    if rss > RSS_LIMIT_MB:
        raise RuntimeError(f"Flux used {rss} MB of system memory and was unloaded")
    return rss


def memory_failure(exc):
    """True when an exception looks like host or CUDA OOM.

    Inputs: exception.
    Outputs: bool.
    Side effects: none.
    """
    text = str(exc).lower()
    return isinstance(exc, MemoryError) or "out of memory" in text or ("cuda" in text and "memory" in text)


# ---------------------------------------------------------------------------
# LoRA attach / detach
# ---------------------------------------------------------------------------

def clear_lora(pipe):
    """Unfuse and unload any LoRA on pipe; reset STATE lora fields.

    Inputs: pipe or None.
    Outputs: none.
    Side effects: Diffusers unfuse/unload; STATE lora cleared.
    """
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
    """Load a library LoRA onto the Diffusers pipe.

    Inputs: pipe; LoRA basename or ""; scale (clamped by lora_scale).
    Outputs: none. Empty name only clears.
    Side effects: PEFT import check; load_lora_weights; set_adapters or
    fuse_lora; STATE lora fields.
    """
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


# ---------------------------------------------------------------------------
# Diffusers load / unload and pipeline wrappers
# ---------------------------------------------------------------------------

def klein():
    return STATE["model"] in (image_profiles.KLEIN, image_profiles.QUALITY)


def select_profile(profile):
    """Called under the service lock and GPU claim before loading or sampling."""
    model, size = image_profiles.resolve(profile)
    if STATE["model"] != model:
        unload()
    STATE.update(profile=profile, model=model, size=size, metrics={})
    if profile != "auto" and not image_profiles.installed(model):
        raise RuntimeError(f"Missing {model}. Run make setup-profile PROFILE={profile} on the GPU host.")


def load_pipeline():
    """Return the Diffusers pipeline class for the model that will be loaded."""
    if klein():
        try:
            from diffusers import Flux2KleinPipeline as Pipeline
        except ImportError as exc:
            raise RuntimeError("Klein requires updated Diffusers. Run make setup-text.") from exc
        return Pipeline
    from diffusers import FluxPipeline as Pipeline
    return Pipeline


def load_diffusers(lora="", scale=1.0):
    """Load the selected Flux pipeline in bf16 with CPU offload, then apply LoRA.

    Inputs: optional LoRA name and scale.
    Outputs: none. Raises if CUDA is missing or RAM is too low.
    Side effects: from_pretrained; PIPE global; STATE loaded.
    """
    global PIPE
    if PIPE is None:
        import torch
        Pipeline = load_pipeline()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available for the image endpoint")
        ensure_memory(need_load=True)
        set_progress("loading", 0, 0, "Loading Flux")
        pipe = Pipeline.from_pretrained(STATE["model"], torch_dtype=torch.bfloat16,
                                        local_files_only=STATE["profile"] != "auto" or klein())
        PIPE = ensure_bf16(arm_offload(pipe))
        ensure_rss()
    if lora:
        check_lora(lora, STATE["model"])
    apply_lora(PIPE, lora, scale)
    STATE["loaded"] = True
    STATE["sleeping"] = False
    STATE["last_error"] = ""


def unload_diffusers():
    """Drop PIPE and IMG_PIPE, free hooks, reclaim CUDA, mark sleeping.

    Inputs: none.
    Outputs: none.
    Side effects: mutates globals and STATE; set_progress unloading then
    idle.
    """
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
    """Return the text-to-image pipe with offload armed.

    Inputs: none; uses PIPE.
    Outputs: PIPE after arm_offload. If IMG_PIPE exists, its hooks are
    released first so the two wrappers do not both hold offload state.
    Side effects: hook changes on the pipes.
    """
    if IMG_PIPE is not None:
        release_offload(IMG_PIPE)
    return arm_offload(PIPE)


def img2img_pipeline():
    # ComfyUI Flux img2img keeps one loaded model, VAE-encodes the source image,
    # then samples with denoise. Build the img2img wrapper from those same modules
    # and never recast or reload the weights.
    """Wrap the already-loaded Flux modules as FluxImg2ImgPipeline.

    Inputs: none; uses PIPE.
    Outputs: IMG_PIPE after bf16 and RSS checks.
    Side effects: may construct IMG_PIPE once; releases PIPE offload
    hooks before arming the img2img wrapper.
    """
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


def generation_backend(force_diffusers=False):
    if force_diffusers or klein() or STATE["profile"] != "auto":
        return "diffusers"
    return choose_backend()


def load(lora="", scale=1.0, backend=None):
    """Wake vLLM or load Diffusers. LoRA forces Diffusers.

    Inputs: optional LoRA name and scale.
    Outputs: status() dict.
    Side effects: start_vllm/vllm_wake or load_diffusers.
    """
    backend = backend or generation_backend(lora)
    if STATE["loaded"] and backend != STATE["backend"]:
        unload()
    STATE["backend"] = backend
    if STATE["backend"] == "vllm":
        start_vllm()
        vllm_wake()
    else:
        load_diffusers(lora, scale)
    STATE["last_error"] = ""
    return status()


def unload():
    """Sleep vLLM or unload Diffusers, depending on backend and PIPE.

    Inputs: none.
    Outputs: status() dict.
    Side effects: unload_diffusers or vllm_sleep.
    """
    if PIPE is None and not STATE["loaded"] and STATE["sleeping"]:
        return status()
    if PIPE is not None or STATE.get("backend") == "diffusers":
        unload_diffusers()
    elif STATE.get("backend") == "vllm" and vllm_ready():
        vllm_sleep()
    else:
        unload_diffusers()
    return status()


# ---------------------------------------------------------------------------
# Generate paths
# ---------------------------------------------------------------------------

def flux_options(img2img=False):
    """Size, steps and guidance for this run, from the Settings panel."""
    chosen = gen_settings.overrides("image")
    width = chosen.get("width") or chosen.get("height") or image_size()
    height = chosen.get("height") or chosen.get("width") or image_size()
    if STATE["size"]:
        width = height = STATE["size"]
    cfg = chosen.get("cfg", 1.0)
    negative = chosen.get("negative") or IMAGE_NEGATIVE
    # Flux only honours a negative prompt through true CFG, which doubles the work per step.
    guidance = {"true_cfg_scale": cfg, "negative_prompt": negative} if cfg > 1 else {}
    return {"width": width, "height": height, "guidance": guidance, "negative": negative,
            "steps": chosen.get("img2img_steps", 10) if img2img else chosen.get("steps", 4),
            "style": chosen.get("style"),
            "denoise": chosen.get("denoise"),
            "denoise_default": 0.4}


def vllm_size():
    """vLLM follows the same Auto size as Diffusers unless a size was chosen."""
    chosen = gen_settings.overrides("image")
    width = chosen.get("width") or chosen.get("height") or image_size()
    return f"{width}x{chosen.get('height') or width}"


def flux_text(prompt, system=None, redraft=False):
    """Wrap a subject brief with the studio or redraft prefix."""
    if redraft:
        return image_redraft_prompt(prompt, system)
    return image_prompt(prompt, system)


def generate_vllm(prompt, dest, system=None, seed=42):
    """Sample one square image through the vLLM OpenAI-style images API.

    Inputs: prompt; dest Path; optional system override; seed.
    Outputs: dict {file, prompt, backend}.
    Side effects: HTTP POST with 600 s timeout; writes dest from b64_json.
    Units: size comes from flux_options().
    """
    body = {
        "model": "u1-image",
        "prompt": flux_text(prompt, system),
        "size": vllm_size(),
        "seed": int(seed),
        "n": 1,
    }
    set_progress("generating", 0, 0, "Generating Flux image")
    if STATE.get("cancel"):
        raise InterruptedError("Cancelled by user")
    data = http_json(vllm_url("/v1/images/generations"), body, timeout=600)
    if STATE.get("cancel"):
        raise InterruptedError("Cancelled by user")
    item = (data.get("data") or [{}])[0]
    raw = item.get("b64_json")
    if not raw:
        raise RuntimeError("vLLM image endpoint returned no image")
    dest.write_bytes(base64.b64decode(raw))
    return {"file": str(dest), "prompt": body["prompt"], "backend": "vllm"}


def resolve_source_image(value):
    """Resolve an img2img source that must live under inputs/ or outputs/.

    Inputs: value path string. Empty returns None.
    Outputs: resolved Path or None.
    Side effects: none. Raises ValueError on traversal, wrong suffix, or
    a top-level folder other than inputs/outputs.
    """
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


def generate_klein(prompt, dest, source, system, seed):
    """Distilled Klein accepts an optional reference directly, without Schnell CFG or strength."""
    import torch
    from PIL import Image
    opts = flux_options()
    text = flux_text(prompt, system, redraft=bool(source))
    reference = None
    if source:
        with Image.open(source) as original:
            reference = original.convert("RGB")
    steps = opts["steps"]
    set_progress("generating", 0, steps, f"Klein step 0/{steps}")
    image = PIPE(prompt=text, image=reference, width=opts["width"], height=opts["height"],
                 guidance_scale=1.0, num_inference_steps=steps,
                 generator=torch.Generator("cpu").manual_seed(int(seed)),
                 callback_on_step_end=on_flux_step).images[0]
    image.save(dest)
    return {"file": str(dest), "prompt": text, "backend": "diffusers"}


def generate_diffusers(prompt, dest, system=None, seed=42):
    """Flux schnell txt2img: 4 steps, guidance 0, square image_size().

    Inputs: prompt; dest; optional system; seed.
    Outputs: dict with file, prompt, backend, lora, lora_scale.
    Side effects: CUDA sampling; writes dest PNG.
    Units: width/height in pixels from image_size().
    """
    import torch
    opts = flux_options()
    steps = opts["steps"]
    pipe = txt2img_pipeline()
    set_progress("generating", 0, steps, f"Flux step 0/{steps}")
    image = pipe(
        flux_text(prompt, system),
        **{"negative_prompt": opts["negative"], **opts["guidance"]},
        width=opts["width"],
        height=opts["height"],
        guidance_scale=0.0,
        num_inference_steps=steps,
        max_sequence_length=256,
        generator=torch.Generator("cpu").manual_seed(int(seed)),
        callback_on_step_end=on_flux_step,
    ).images[0]
    image.save(dest)
    return {
        "file": str(dest),
        "prompt": flux_text(prompt, system),
        "backend": "diffusers",
        "lora": STATE.get("lora") or "",
        "lora_scale": STATE.get("lora_scale", 1.0),
    }


def generate_img2img(prompt, dest, source, system=None, seed=42, strength=0.4):
    """Flux img2img from a resized RGB draft. 10 steps, default strength 0.40.

    Inputs: prompt; dest; source Path; optional system; seed; strength.
    Outputs: dict including source path and strength.
    Side effects: reads source; CUDA sampling; writes dest.
    Units: strength is the Diffusers denoise fraction (higher = more
    change). Size is image_size() pixels.
    """
    import torch
    from PIL import Image
    opts = flux_options(img2img=True)
    # Settings denoise wins. Otherwise use the caller value, then 0.40.
    if opts.get("denoise") is not None:
        strength = opts["denoise"]
    elif strength is None:
        strength = opts.get("denoise_default", 0.4)
    init = Image.open(source).convert("RGB").resize((opts["width"], opts["height"]))
    pipe = img2img_pipeline()
    # Diffusers runs int(steps * strength) steps and fails when that is zero.
    steps = max(opts["steps"], math.ceil(1 / float(strength)))
    set_progress("generating", 0, steps, f"Flux step 0/{steps}")
    image = pipe(
        flux_text(prompt, system, redraft=True),
        image=init,
        strength=float(strength),
        width=opts["width"],
        height=opts["height"],
        **opts["guidance"],
        guidance_scale=0.0,
        num_inference_steps=steps,
        max_sequence_length=256,
        generator=torch.Generator("cpu").manual_seed(int(seed)),
        callback_on_step_end=on_flux_step,
    ).images[0]
    image.save(dest)
    return {
        "file": str(dest),
        "prompt": flux_text(prompt, system, redraft=True),
        "backend": "diffusers-img2img",
        "source": str(source),
        "strength": float(strength),
        "lora": STATE.get("lora") or "",
        "lora_scale": STATE.get("lora_scale", 1.0),
    }


def generate(prompt, dest, system=None, seed=42, lora="", scale=1.0, trigger="", image="", strength=0.4, hold=False, draft=0, drafts=0, image_profile="auto"):
    """Claim the GPU, sample one image, then hold or unload Flux.

    Inputs: prompt; dest; system; seed; LoRA name/scale/trigger; optional
    source image; strength; hold; draft index and total for progress.
    Outputs: result dict from the chosen generate_* helper.
    Side effects: claim("flux"); load; write dest; maybe unload; always
    release. If hold is True and MemAvailable >= HOLD_HOST_MB, Flux stays
    loaded and release("") leaves the GPU claimed for the next draft.
    Otherwise release("qwen") wakes the chat model.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = str(prompt or "")
    cue = lora_trigger(trigger)
    if cue:
        text = f"{cue}, {text}".strip(", ")
    source = resolve_source_image(image)
    system = system or flux_options()["style"]
    from gpu_coord import claim, release
    held = False
    PROGRESS["started"] = time.time()
    PROGRESS["draft"] = int(draft or 0)
    PROGRESS["drafts"] = int(drafts or 0)
    claim("flux")
    try:
        if STATE.get("cancel"):
            raise InterruptedError("Cancelled by user")
        select_profile(image_profile)
        if lora:
            check_lora(lora, STATE["model"])
        ensure_memory(need_load=PIPE is None)
        cuda = None
        backend = generation_backend(source or lora)
        if backend == "diffusers":
            import torch
            if torch.cuda.is_available():
                cuda = torch.cuda
                cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        load(lora, scale, backend)
        if STATE.get("cancel"):
            raise InterruptedError("Cancelled by user")
        if cuda:
            cuda.synchronize()
        loaded = time.perf_counter()
        if klein():
            result = generate_klein(text, dest, source, system, seed)
        elif source:
            result = generate_img2img(text, dest, source, system, seed, strength)
        elif STATE["backend"] == "vllm":
            result = generate_vllm(text, dest, system, seed)
        else:
            result = generate_diffusers(text, dest, system, seed)
        if cuda:
            cuda.synchronize()
        STATE["metrics"] = {
            "load_seconds": round(loaded - started, 3),
            "generation_seconds": round(time.perf_counter() - loaded, 3),
            "peak_vram_mib": round(cuda.max_memory_allocated() / 2**20) if cuda else None,
        }
        result.update(model=STATE["model"], profile=image_profile, metrics=STATE["metrics"])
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
        release("" if held or STATE["loaded"] else "qwen", already_offloaded=True)


# ---------------------------------------------------------------------------
# HTTP handler and process shutdown
# ---------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    """Loopback API: /status, /progress, /loras, /load, /unload, /offload, /generate."""

    def _send(self, payload, status=200, content_type="application/json"):
        """Write JSON or raw bytes.

        Inputs: payload; HTTP status; content type.
        Outputs: none.
        Side effects: client socket write.
        """
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        """GET /status, /progress, or /loras.

        /progress returns the raw PROGRESS dict (not live_progress).
        """
        path = urlparse(self.path).path
        if path in {"/status", "/progress"}:
            self._send(status() if path == "/status" else {"progress": dict(PROGRESS), "busy": STATE["busy"]})
            return
        if path == "/loras":
            self._send({"loras": list_loras()})
            return
        self._send({"error": "Not found"}, 404)

    def do_POST(self):
        """POST /load, /unload, /offload, /generate, /cancel. Non-blocking LOCK.

        /load claims flux then load(). /offload unloads without releasing
        the GPU (coordinator uses this). /unload without hold releases
        qwen. /generate writes a PNG under inputs/ or outputs/.
        /cancel sets a flag that the active generate checks between steps.
        Failures unload and return 503.
        """
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length) or b"{}")
        if path == "/cancel":
            matched = cancel_request(payload.get("request_id"))
            self._send({"ok": matched, "busy": STATE["busy"]}, 200 if matched else 409)
            return
        if path not in {"/load", "/unload", "/offload", "/generate"}:
            self._send({"error": "Not found"}, 404)
            return
        if not LOCK.acquire(blocking=False):
            self._send({"error": "Image endpoint is busy"}, 409)
            return
        with _CANCEL_LOCK:
            STATE.update(busy=True, cancel=False, request_id=payload.get("request_id") if path == "/generate" else None)
        try:
            if path == "/load":
                from gpu_coord import claim, release
                claim("flux")
                try:
                    select_profile(payload.get("image_profile", "auto"))
                    result = load()
                finally:
                    # Keep weights warm, but let other roles take the GPU.
                    release("")
                self._send(result)
            elif path == "/offload" or (path == "/unload" and payload.get("hold")):
                self._send(unload())
            elif path == "/unload":
                from gpu_coord import claim, release
                claim("flux")
                try:
                    result = unload()
                finally:
                    release("" if STATE["loaded"] else "qwen", already_offloaded=True)
                self._send(result)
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
                    payload.get("strength", 0.4),
                    bool(payload.get("hold")),
                    payload.get("draft") or 0,
                    payload.get("drafts") or 0,
                    payload.get("image_profile", "auto"),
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
            with _CANCEL_LOCK:
                STATE.update(busy=False, cancel=False, request_id=None)
            LOCK.release()

    def log_message(self, *_args):
        """Silence access logs.

        Inputs: ignored.
        Outputs: none.
        Side effects: none.
        """
        return


def stop_image_children(*_args):
    """SIGTERM/SIGINT handler: stop the vLLM child, then exit.

    Inputs: signal handler args (ignored).
    Outputs: none; raises SystemExit(0).
    Side effects: terminate then kill VLLM_PROC after 5 s.
    """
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
    STATE["backend"] = choose_backend()
    print(f"U1 image endpoint http://{HOST}:{PORT} backend={choose_backend()}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
