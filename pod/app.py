"""Portable local UI for the disconnected U1 design skill.

Starlette app served by uvicorn on U1_POD_HOST:U1_POD_PORT (default
127.0.0.1:47832). The browser loads index.html, markup.js and joints.js
from this process. JSON routes talk to:

  memory.py / artifacts.py  project list, review state, conversation
  graph.run_job             CAD and pipeline chat turns
  agent.py                  MCP inventory and skill text
  files.py / markup.py      uploads, downloads, viewer markup
  joint_plan.py             articulation drafts and builds
  pipeline :47833           Flux, reconstruction, PartCrafter
  image :47834              Flux status and LoRA list
  GPU coordinator :47835    which tenant currently owns the GPU

TURN_LOCKS serializes work per project so two requests cannot redraft
or chat at once. Pipeline form actions (simple redraft, reconstruct,
parts) wait on the pipeline job; the raw /api/pipeline proxies do not.
"""
import asyncio
import json
import os
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Route
from starlette.datastructures import UploadFile
import uvicorn

from agent import Snapshot, mcp_checked, list_mcp_tools, skill_text
from graph import run_job
from discover import discover, save
from files import UPLOAD_LIMIT, list_downloads, list_inputs, safe_download, safe_upload_name
from markup import apply_preview, delete_item, get_job, job_summary, list_models, save_item

# ---------------------------------------------------------------------------
# Process config, per-project turn locks, pipeline HTTP client
# ---------------------------------------------------------------------------

ROOT = Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()
HOST = os.environ.get("U1_POD_HOST", "127.0.0.1")
PORT = int(os.environ.get("U1_POD_PORT", "47832"))
PIPELINE = os.environ.get("U1_PIPELINE_URL", "http://127.0.0.1:47833")
IMAGE = os.environ.get("U1_IMAGE_URL", "http://127.0.0.1:47834")
HERE = Path(__file__).resolve().parent
# job_id -> asyncio.Lock. Created lazily; never removed for the process lifetime.
TURN_LOCKS = {}
TURN_BUSY = "This project is already working on a request. Wait for the current reply to finish."


def turn_lock(job_id):
    """Return the asyncio.Lock for this project, creating it on first use.

    Callers check lock.locked() before awaiting the lock so a second request
    can return 409 instead of queueing behind a long Flux or CAD turn.
    """
    lock = TURN_LOCKS.get(job_id)
    if lock is None:
        lock = asyncio.Lock()
        TURN_LOCKS[job_id] = lock
    return lock


def pipeline_request(path, payload=None, timeout=8):
    """GET or POST the GPU pipeline and return (body, status).

    payload None means GET. JSON responses are parsed; other content types
    return raw bytes (used for draft PNGs). HTTP errors raise RuntimeError
    with the service error text. Connection failures raise RuntimeError
    telling the operator to run make pipeline.
    """
    from urllib.error import URLError
    from urllib.request import Request, urlopen
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(PIPELINE + path, data=data, method="GET" if payload is None else "POST",
                  headers={"Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            body = response.read()
            if response.headers.get_content_type() == "application/json":
                return json.loads(body.decode()), response.status
            return body, response.status
    except URLError as exc:
        from urllib.error import HTTPError
        if isinstance(exc, HTTPError):
            detail = exc.read().decode("utf-8", "replace")
            try:
                detail = json.loads(detail).get("error") or detail
            except json.JSONDecodeError:
                pass
            raise RuntimeError(detail or f"Pipeline request failed with HTTP {exc.code}") from exc
        raise RuntimeError("Start the local GPU pipeline with make pipeline") from exc


# ---------------------------------------------------------------------------
# Static UI assets
# ---------------------------------------------------------------------------

async def home(_request):
    """GET / — serve pod/index.html with no-store and DENY framing."""
    html = (HERE / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html, headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"})


async def markup_script(_request):
    """GET /markup.js — serve the viewer markup script, uncached."""
    text = (HERE / "markup.js").read_text(encoding="utf-8")
    return Response(text, media_type="application/javascript", headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------------------
# Status, progress and dependent-service probes
# ---------------------------------------------------------------------------

_discovery = Snapshot(60)
_gpu = Snapshot(2)
_image = Snapshot(1)
_pipeline = Snapshot(5)


def discover_and_save():
    report = discover()
    save(report)
    return report


async def status(_request):
    """Build a dashboard snapshot without blocking chat or progress requests."""
    force = _request.query_params.get("refresh") == "1"
    if force:
        for snapshot in (_discovery, _pipeline, _image, _gpu):
            snapshot.until = 0
    report, inventory, pipeline, image, gpu, inputs = await asyncio.gather(
        _discovery.get(lambda: asyncio.to_thread(discover_and_save)),
        list_mcp_tools(force=force),
        _pipeline.get(lambda: asyncio.to_thread(pipeline_status)),
        _image.get(lambda: asyncio.to_thread(image_status)),
        _gpu.get(lambda: asyncio.to_thread(gpu_status)),
        asyncio.to_thread(list_inputs),
    )
    return JSONResponse({
        "offline": report.get("offline", True),
        "sandbox": sandbox_status(),
        "root": str(ROOT),
        "skill": "u1-design-local",
        "model": report,
        "checked": {"model": _discovery.checked, "mcp": mcp_checked(), "pipeline": _pipeline.checked,
                    "image": _image.checked, "gpu": _gpu.checked},
        "mcp": [{**item, "tools": [t["tool"] for t in item["tools"]]} for item in inventory],
        "pipeline": pipeline,
        "image": image,
        "gpu": gpu,
        "prompts": prompt_catalog(),
        "inputs": inputs,
    })


def sandbox_status():
    """Read pod/sandbox.json, or a default unset sandbox dict if missing."""
    path = ROOT / "pod" / "sandbox.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"sandbox": "pod", "mode": "unset", "tools": "local", "files": "local"}


def image_status():
    """GET the image endpoint /status, or {service: False, error} if it is down."""
    from urllib.request import urlopen
    try:
        with urlopen(IMAGE + "/status", timeout=2) as response:
            return json.loads(response.read().decode())
    except Exception as exc:
        return {"service": False, "error": str(exc)[:200]}


async def work_progress(job_id=""):
    """Build the progress-bar payload from image, GPU, pipeline and turn lock.

    If job_id is set, looks up artifacts.pipeline_id and polls that pipeline
    job. Image busy can force stage "drafting" when the pipeline is not
    already in a GPU stage. Percent floors: queued 5, drafting 12,
    running/reconstructing 70, crafting 85. indeterminate is True while
    busy and percent < 12. Idle resets percent to 0 and message to Idle.
    """
    image, gpu = await asyncio.gather(
        _image.get(lambda: asyncio.to_thread(image_status)),
        _gpu.get(lambda: asyncio.to_thread(gpu_status)),
    )
    pipeline = {}
    stage = ""
    if job_id:
        try:
            from artifacts import load_state
            key = (load_state(job_id) or {}).get("pipeline_id") or ""
            if key:
                data, _code = await asyncio.to_thread(pipeline_request, f"/jobs/{key}", timeout=2)
                if isinstance(data, dict):
                    pipeline = data
                    stage = str(data.get("state") or "")
        except Exception as exc:
            pipeline = {"error": str(exc)[:400]}
            stage = "unknown"
    image_progress = (image.get("progress") or {}) if image.get("busy") else {}
    turn_busy = bool(job_id and turn_lock(job_id).locked())
    if image.get("busy") and stage not in {"queued", "drafting", "running", "reconstructing", "crafting"}:
        stage = "drafting"
    busy = bool(turn_busy or image.get("busy") or stage in {"queued", "drafting", "running", "reconstructing", "crafting"})
    percent = int(image_progress.get("percent") or 0)
    message = image_progress.get("message") or ""
    elapsed = int(image_progress.get("elapsed") or 0)
    owner = str(gpu.get("owner") or "")
    if busy and owner in {"", "idle"}:
        owner = "flux" if image.get("busy") or image.get("loaded") else (owner or "busy")
    if stage == "queued":
        percent = max(percent, 5)
        message = message or "Flux draft queued"
    elif stage == "drafting":
        percent = max(percent, 12)
        message = message or "Generating Flux draft"
    elif stage == "running":
        percent = max(percent, 70)
        message = "Reconstructing 3D"
    elif stage == "reconstructing":
        percent = max(percent, 70)
        message = "Reconstructing 3D mesh"
    elif stage == "crafting":
        percent = max(percent, 85)
        message = "Splitting parts with PartCrafter"
    if turn_busy and (not message or message == "Idle"):
        message = "Working with the agent"
    if elapsed and message and f"{elapsed}s" not in message:
        message = f"{message} · {elapsed}s"
    if not busy:
        percent = 0
        message = {"failed": "Job failed", "cancelled": "Job cancelled", "unknown": "Job status unavailable",
                   "awaiting_approval": "Waiting for draft approval", "awaiting_mesh": "Waiting for mesh review",
                   "done": "Job complete"}.get(stage, "Idle")
        owner = owner or "idle"
    detail = "\n".join([
        message or ("Working" if busy else "Idle"),
        f"GPU: {owner or 'idle'} · image {'busy' if image.get('busy') else ('loaded' if image.get('loaded') else 'offloaded')} · pipeline {stage or 'idle'}",
        f"Qwen {'sleeping' if (gpu.get('qwen') or {}).get('sleeping') else 'awake'} · Flux {'loaded' if (gpu.get('flux') or {}).get('loaded') or image.get('loaded') else 'offloaded'}",
    ])
    return {
        "busy": busy,
        "percent": percent,
        "message": message or ("Working" if busy else "Idle"),
        "detail": detail,
        "elapsed": elapsed,
        "indeterminate": bool(busy and percent < 12),
        "stage": stage,
        "image": image_progress,
        "gpu": {"owner": owner, "service": bool(gpu.get("service"))},
        "pipeline": {"id": pipeline.get("id") or "", "state": pipeline.get("state") or stage,
                     "error": pipeline.get("error") or "", "action": pipeline.get("action") or ""},
    }


async def progress(request: Request):
    """GET /api/progress?job_id= — JSON from work_progress for the 1s UI poll."""
    job_id = str(request.query_params.get("job_id") or "").strip()
    return JSONResponse(await work_progress(job_id))


def gpu_status():
    """GET the GPU coordinator /status (U1_GPU_URL or :47835), or a down stub."""
    from urllib.request import urlopen
    url = os.environ.get("U1_GPU_URL", "http://127.0.0.1:47835")
    try:
        with urlopen(url + "/status", timeout=2) as response:
            return json.loads(response.read().decode())
    except Exception as exc:
        return {"service": False, "error": str(exc)[:200]}


def prompt_catalog():
    """Load prompts.catalog() from the repo root for status and /api/prompts."""
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from prompts import catalog
    return catalog()


def pipeline_status():
    """GET pipeline /status and mark service True, or return a down stub."""
    try:
        data, _ = pipeline_request("/status")
        data["service"] = True
        return data
    except Exception as exc:
        return {"service": False, "error": str(exc)}


async def inventory(_request):
    """GET /api/mcp — full MCP inventory from agent.list_mcp_tools()."""
    return JSONResponse(await list_mcp_tools())


async def skill(_request):
    """GET /api/skill — {"name": "u1-design-local", "text": skill markdown}."""
    return JSONResponse({"name": "u1-design-local", "text": skill_text()})


async def prompts(_request):
    """GET /api/prompts — the chat/image system prompt catalog."""
    return JSONResponse(prompt_catalog())


# ---------------------------------------------------------------------------
# Project list payload and CRUD
# ---------------------------------------------------------------------------

def project_part_boxes(job_id, parts):
    """Load the newest *-part-boxes.json beside the project's latest part STLs."""
    files = [str(path) for path in parts or [] if str(path).endswith(".stl")]
    if not files:
        return []
    newest = Path(files[-1])
    folder = newest.parent if newest.is_absolute() else (ROOT / newest).parent
    reports = sorted(folder.glob("*-part-boxes.json"))
    if not reports:
        return []
    try:
        data = json.loads(reports[-1].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def project_payload(job):
    """Merge a memory jobs row with artifacts state for the UI project card.

    Adds pipeline choice, parts, review, draft images, LoRA, recon backend,
    draft count, mesh detail, mesh approval, output_dir, design_request
    allowed flag, and the conversation log. Defaults: recon triposr,
    draft_count 3, mesh_detail 384, lora_scale 1.0.
    """
    from artifacts import load_state, project_parts
    state = load_state(job["id"])
    item = dict(job)
    item["pipeline"] = state.get("pipeline_choice") or ""
    item["parts"] = project_parts(job["id"])
    item["part_boxes"] = project_part_boxes(job["id"], item["parts"])
    item["review"] = state.get("review") or "idle"
    item["pipeline_id"] = state.get("pipeline_id") or ""
    item["draft_image"] = state.get("draft_image") or ""
    item["draft_images"] = state.get("draft_images") or ([state["draft_image"]] if state.get("draft_image") else [])
    item["draft_chosen"] = bool(state.get("draft_chosen"))
    item["reference_image"] = state.get("reference_image", "")
    item["reference_name"] = state.get("reference_name", "")
    item["lora"] = state.get("lora") or ""
    item["lora_scale"] = state.get("lora_scale") if state.get("lora_scale") is not None else 1.0
    item["lora_trigger"] = state.get("lora_trigger") or ""
    from artifacts import design_request_allowed
    item["design_request"] = design_request_allowed(job["id"])
    item["recon_backend"] = "triposr"
    item["image_profile"] = state.get("image_profile", "auto")
    item["draft_count"] = state.get("draft_count") if state.get("draft_count") is not None else 3
    item["mesh_detail"] = state.get("mesh_detail") if state.get("mesh_detail") is not None else 384
    item["mesh_file"] = state.get("mesh_file") or ""
    item["mesh_approved"] = bool(state.get("mesh_approved"))
    item["output_dir"] = state.get("output_dir") or f"outputs/{job['id']}"
    from artifacts import read_conversation
    item["conversation"] = read_conversation(job["id"])
    return item


async def projects_index(_request):
    """GET /api/projects — {"projects": [project_payload, ...]} newest first."""
    from memory import open_store
    return JSONResponse({"projects": [project_payload(job) for job in open_store().list_jobs()]})


async def projects_create(request: Request):
    """POST /api/projects — create a project.

    Body: {"title"|"name": str, optional "pipeline": "code-3d"|"text-image-3d"}.
    Empty title -> 422. Writes a requirement fact with the title, ensures
    the outputs folder, and sets pipeline when it is one of the two paths.
    Returns project_payload with HTTP 201.
    """
    from memory import open_store
    payload = await request.json()
    title = str(payload.get("title") or payload.get("name") or "").strip()
    if not title:
        return JSONResponse({"error": "Name the project first"}, 422)
    store = open_store()
    job_id = store.create_job(title=title)
    store.write(job_id, "requirement", "project", title, exact=True)
    pipeline = str(payload.get("pipeline") or "code-3d")
    from artifacts import ensure_project_outputs, set_pipeline
    ensure_project_outputs(job_id)
    if pipeline in {"code-3d", "text-image-3d"}:
        set_pipeline(job_id, pipeline)
    return JSONResponse(project_payload(store.get_job(job_id)), 201)


async def projects_mesh_detail(request: Request):
    """POST /api/projects/{id}/mesh-detail — set reconstruction resolution.

    Body: {"mesh_detail"|"resolution": int}. Unknown project 404. Invalid
    values are clamped by artifacts.set_mesh_detail (128/256/384/512);
    ValueError becomes 422. Returns project_payload.
    """
    from memory import open_store
    from artifacts import set_mesh_detail
    payload = await request.json()
    job_id = request.path_params["id"]
    store = open_store()
    if not store.get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    try:
        set_mesh_detail(job_id, payload.get("mesh_detail") or payload.get("resolution") or 384)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    return JSONResponse(project_payload(store.get_job(job_id)))


async def projects_reference(request: Request):
    """Attach or remove the project's Describe image without selecting a draft."""
    from starlette.datastructures import UploadFile
    from artifacts import load_state, save_state
    from files import REFERENCE_LIMIT, discard_reference, store_reference
    from memory import open_store

    job_id = request.path_params["id"]
    if not open_store().get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    lock = turn_lock(job_id)
    if lock.locked():
        return JSONResponse({"error": TURN_BUSY}, 409)
    async with lock:
        old = load_state(job_id).get("reference_image", "")
        path = name = ""
        if request.method == "POST":
            # Bound the multipart body before Starlette spools it to disk.
            length = request.headers.get("content-length", "")
            if not length.isdecimal() or int(length) > REFERENCE_LIMIT + 65536:
                return JSONResponse({"error": "Upload one image up to 12 MiB"}, 413)
            async with request.form(max_files=1, max_fields=0) as form:
                upload = form.get("file")
                if not isinstance(upload, UploadFile) or not upload.filename:
                    return JSONResponse({"error": "Choose a reference image"}, 422)
                if upload.size > REFERENCE_LIMIT:
                    return JSONResponse({"error": "Choose an image up to 12 MiB"}, 413)
                name = Path(upload.filename.replace("\\", "/")).name[:160]
                try:
                    path = await asyncio.to_thread(store_reference, job_id, upload.file)
                except ValueError as exc:
                    return JSONResponse({"error": str(exc)}, 422)
        result = {"reference_image": path, "reference_name": name}
        try:
            save_state(job_id, **result)
        except Exception:
            discard_reference(job_id, path)
            raise
        discard_reference(job_id, old)
        return JSONResponse(result)


async def projects_image_profile(request: Request):
    from artifacts import save_state
    from image_profiles import resolve
    from memory import open_store
    job_id = request.path_params["id"]
    store = open_store()
    if not store.get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    profile = (await request.json()).get("image_profile")
    try:
        resolve(profile)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    if turn_lock(job_id).locked():
        return JSONResponse({"error": TURN_BUSY}, 409)
    save_state(job_id, image_profile=profile)
    return JSONResponse({"image_profile": profile})


async def projects_draft_count(request: Request):
    """POST /api/projects/{id}/draft-count — set Flux draft count (1-6).

    Body: {"draft_count"|"count": int}. 404/422 as with mesh-detail.
    Returns project_payload.
    """
    from memory import open_store
    from artifacts import set_draft_count
    payload = await request.json()
    job_id = request.path_params["id"]
    store = open_store()
    if not store.get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    try:
        set_draft_count(job_id, payload.get("draft_count") or payload.get("count") or 3)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    return JSONResponse(project_payload(store.get_job(job_id)))


async def projects_recon(request: Request):
    """POST /api/projects/{id}/recon — set the reconstruction backend to TripoSR.

    Body: {"recon_backend"|"backend": str}. Returns project_payload.
    """
    from memory import open_store
    from artifacts import set_recon
    payload = await request.json()
    job_id = request.path_params["id"]
    store = open_store()
    if not store.get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    try:
        set_recon(job_id, payload.get("recon_backend") or payload.get("backend") or "triposr")
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    return JSONResponse(project_payload(store.get_job(job_id)))


async def projects_pipeline(request: Request):
    """POST /api/projects/{id}/pipeline — switch Agentic CAD vs image pipeline.

    Body: {"pipeline"|"path": "code-3d"|"text-image-3d"}. Returns project_payload.
    """
    from memory import open_store
    from artifacts import set_pipeline
    payload = await request.json()
    job_id = request.path_params["id"]
    store = open_store()
    if not store.get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    try:
        set_pipeline(job_id, str(payload.get("pipeline") or payload.get("path") or ""))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    return JSONResponse(project_payload(store.get_job(job_id)))


# ---------------------------------------------------------------------------
# LoRA list, upload and per-project selection
# ---------------------------------------------------------------------------

async def loras_index(_request):
    """GET /api/loras — {"loras": [...]} from the image service, else lora.list_loras()."""
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from lora import list_loras
    report = await asyncio.to_thread(image_status)
    items = report.get("loras") if isinstance(report, dict) else None
    return JSONResponse({"loras": items if items is not None else list_loras()})


async def loras_upload(request: Request):
    """POST /api/loras — multipart upload of a .safetensors LoRA.

    Form field "file". Writes inputs/loras/<safe name> in 1 MiB chunks,
    capped at lora.LORA_LIMIT (512 MB). Empty or oversized files are
    deleted and return 422. Success: 201 {"name", "path", "bytes"}.
    """
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from lora import LORA_LIMIT, safe_lora_name
    form = await request.form()
    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        return JSONResponse({"error": "Choose a LoRA file"}, 422)
    try:
        name = safe_lora_name(upload.filename)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    folder = ROOT / "inputs" / "loras"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name
    size = 0
    try:
        with dest.open("wb") as handle:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > LORA_LIMIT:
                    raise ValueError("LoRA files must be 512 MB or smaller")
                handle.write(chunk)
    except ValueError as exc:
        dest.unlink(missing_ok=True)
        return JSONResponse({"error": str(exc)}, 422)
    if not size:
        dest.unlink(missing_ok=True)
        return JSONResponse({"error": "The LoRA file is empty"}, 422)
    return JSONResponse({"name": name, "path": f"inputs/loras/{name}", "bytes": size}, 201)


async def projects_lora(request: Request):
    """POST /api/projects/{id}/lora — store LoRA name, scale and trigger.

    Body: {"lora"|"name", "lora_scale"|"scale", "lora_trigger"|"trigger"}.
    Returns project_payload.
    """
    from memory import open_store
    from artifacts import set_lora
    payload = await request.json()
    job_id = request.path_params["id"]
    store = open_store()
    if not store.get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    try:
        set_lora(
            job_id,
            payload.get("lora") or payload.get("name") or "",
            payload.get("lora_scale", payload.get("scale", 1.0)),
            payload.get("lora_trigger") or payload.get("trigger") or "",
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    return JSONResponse(project_payload(store.get_job(job_id)))


async def projects_select_draft(request: Request):
    """POST /api/projects/{id}/draft — pick one Flux image.

    Body: {"image": path}. Empty image clears draft_chosen. Returns project_payload.
    """
    from memory import open_store
    from artifacts import select_draft
    payload = await request.json()
    job_id = request.path_params["id"]
    if not open_store().get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    try:
        select_draft(job_id, payload.get("image") or "")
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    return JSONResponse(project_payload(open_store().get_job(job_id)))


async def projects_handoff(request: Request):
    """POST /api/projects/{id}/handoff — move PartCrafter parts into Agentic CAD.

    Requires existing project_parts (else 422). Sets pipeline to code-3d,
    takes the turn lock (409 if busy), then drafts joints from the parts
    or creates a fresh draft. Response: reply, parts, plan, stage
    await_review, route code-3d. Joint failures return 503.
    """
    from memory import open_store
    from artifacts import project_parts, set_pipeline
    job_id = request.path_params["id"]
    store = open_store()
    if not store.get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    parts = project_parts(job_id)
    if not parts:
        return JSONResponse({"error": "This project has no STL parts to refine yet"}, 422)
    set_pipeline(job_id, "code-3d")
    import joint_plan
    lock = turn_lock(job_id)
    if lock.locked():
        return JSONResponse({"error": TURN_BUSY}, 409)
    async with lock:
        try:
            plan = await asyncio.to_thread(joint_plan.draft_for_parts, job_id) or joint_plan.load_plan(job_id)
            if not plan:
                plan = await asyncio.to_thread(joint_plan.create_draft, job_id)
        except Exception as exc:
            return JSONResponse({"error": "Could not draft joints: " + str(exc)[:600]}, 503)
    return JSONResponse({"reply": joint_plan.draft_message(plan), "parts": parts, "plan": plan,
                         "stage": "await_review", "route": "code-3d"})


async def projects_rename(request: Request):
    """POST /api/projects/{id} — rename. Body: {"title"|"name"}. Returns the jobs row.

    Unknown project or empty name -> 422 from memory.rename_job.
    """
    from memory import open_store
    payload = await request.json()
    try:
        job = open_store().rename_job(request.path_params["id"], payload.get("title") or payload.get("name") or "")
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    return JSONResponse(job)


# ---------------------------------------------------------------------------
# Chat turn: CAD design request or pipeline-channel graph run
# ---------------------------------------------------------------------------

async def complete(request: Request):
    """POST /api/chat — one design or pipeline chat turn.

    Body: {"job_id", "prompt" and/or "messages", optional "channel"
    ("cad"|"pipeline"), optional "image" when channel is pipeline}.
    Requires an existing project. 409 if the turn lock is held.
    Pipeline channel selects the draft image and forces text-image-3d.
    CAD channel requires design_request_allowed. Appends user and agent
    lines to the conversation. Prefixes the reply with Stage/Route when
    the graph returned them. Graph exceptions become 503. Response is the
    run_job dict plus conversation.
    """
    from memory import open_store
    payload = await request.json()
    messages = payload.get("messages") or []
    if payload.get("prompt"):
        messages = list(messages) + [{"role": "user", "content": str(payload["prompt"])}]
    if not messages:
        return JSONResponse({"error": "Send a prompt"}, 422)
    job_id = str(payload.get("job_id") or "").strip()
    if not job_id or not open_store().get_job(job_id):
        return JSONResponse({"error": "Create or select a project before sending a design request"}, 422)
    lock = turn_lock(job_id)
    if lock.locked():
        return JSONResponse({"error": TURN_BUSY}, 409)
    async with lock:
        channel = str(payload.get("channel") or "cad").strip().lower()
        from artifacts import design_request_allowed, load_state
        state = load_state(job_id)
        if channel == "pipeline":
            pipeline = "text-image-3d"
            from artifacts import select_draft
            try:
                select_draft(job_id, payload.get("image") or "")
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, 422)
        else:
            if not design_request_allowed(job_id):
                return JSONResponse({
                    "error": "Design request is for Agentic CAD, or for refining parts from the image pipeline. Use the Image → 3D → PartCrafter form for Flux drafts.",
                }, 422)
            pipeline = None
            channel = "cad"
        from artifacts import append_conversation
        user_text = str(payload.get("prompt") or (messages[-1].get("content") if messages else "") or "")
        append_conversation(job_id, "user", user_text, channel=channel)
        try:
            result = await run_job(
                messages,
                job_id=job_id,
                prompt=payload.get("prompt"),
                pipeline=pipeline,
                channel=channel,
                describe=channel == "pipeline" and payload.get("describe") is True,
            )
        except Exception as exc:
            append_conversation(job_id, "agent", str(exc)[:800], channel=channel)
            return JSONResponse({"error": str(exc)[:800]}, 503)
        reply = result.get("reply") or result.get("error") or ""
        if result.get("stage") or result.get("route"):
            reply = f"Stage: {result.get('stage') or 'unset'}\nRoute: {result.get('route') or 'unset'}\n\n{reply}".strip()
        append_conversation(job_id, "agent", reply, channel=channel)
        result["conversation"] = __import__("artifacts").read_conversation(job_id)
        return JSONResponse(result)


async def wait_for_pipeline_job(key, wanted, timeout=2100):
    """Poll pipeline GET /jobs/{key} every second until state is wanted or failed.

    Default timeout 2100s. Returns the report dict. Raises RuntimeError
    "Flux redraft timed out" even when the caller was reconstructing or
    crafting, because the message is shared.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    report = {}
    while asyncio.get_running_loop().time() < deadline:
        data, _code = await asyncio.to_thread(pipeline_request, f"/jobs/{key}", timeout=8)
        report = data if isinstance(data, dict) else {}
        state = str(report.get("state") or "")
        if state in wanted or state in {"failed", "cancelled"}:
            return report
        await asyncio.sleep(1)
    raise RuntimeError("Flux redraft timed out")


# ---------------------------------------------------------------------------
# Image-pipeline form actions that wait for Flux / recon / PartCrafter
# ---------------------------------------------------------------------------

async def projects_simple_redraft(request: Request):
    """POST /api/projects/{id}/simple-redraft — Flux-only revision, Qwen stays asleep.

    Body: {"feedback"|"prompt", optional "image"}. Requires review in
    awaiting_approval, awaiting_mesh or done, and an existing pipeline_id.
    Keeps Flux loaded (hold True). If a draft is chosen, sends that image
    at denoise 0.40. Waits for awaiting_approval, then record_draft.
    On failure restores review to awaiting_approval and returns 503.
    Success returns project_payload plus stage, route, reply, pipeline.
    """
    from memory import open_store
    from artifacts import append_conversation, append_feedback, load_state, record_draft, select_draft
    job_id = request.path_params["id"]
    if not open_store().get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    payload = await request.json()
    feedback = str(payload.get("feedback") or payload.get("prompt") or "").strip()
    if not feedback:
        return JSONResponse({"error": "Write feedback before a simple redraft"}, 422)
    lock = turn_lock(job_id)
    if lock.locked():
        return JSONResponse({"error": TURN_BUSY}, 409)
    async with lock:
        state = load_state(job_id)
        if state.get("review") not in {"awaiting_approval", "awaiting_mesh", "done"}:
            return JSONResponse({"error": "Generate a Flux draft before a simple redraft"}, 422)
        key = str(state.get("pipeline_id") or "")
        if not key:
            return JSONResponse({"error": "No Flux draft is ready to revise"}, 422)
        try:
            select_draft(job_id, payload.get("image") or "")
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, 422)
        state = load_state(job_id)
        selected = state.get("draft_image") if state.get("draft_chosen") else ""
        brief = str(state.get("brief") or "").strip()
        prompt = f"{brief}. Apply this revision: {feedback}".strip(". ")
        append_conversation(job_id, "user", "Simple redraft: " + feedback, channel="pipeline")
        append_feedback(job_id, feedback)
        redraft = {
            "image_profile": state.get("image_profile", "auto"),
            "brief": prompt,
            "prompt": prompt,
            "feedback": feedback,
            "job_id": job_id,
            "hold": True,
            "lora": state.get("lora") or "",
            "lora_scale": state.get("lora_scale") if state.get("lora_scale") is not None else 1.0,
            "lora_trigger": state.get("lora_trigger") or "",
            "count": state.get("draft_count") if state.get("draft_count") is not None else 3,
            "project_name": (open_store().get_job(job_id) or {}).get("title") or "",
        }
        source = selected or state.get("reference_image")
        if source:
            redraft["image"] = source
            redraft["strength"] = 0.4
        try:
            from artifacts import save_state
            save_state(job_id, pipeline_id=key, review="drafting")
            await asyncio.to_thread(pipeline_request, f"/jobs/{key}/redraft", redraft, timeout=15)
            report = await wait_for_pipeline_job(key, {"awaiting_approval"})
            if report.get("state") != "awaiting_approval":
                raise RuntimeError(report.get("error") or "Simple Flux redraft failed")
            image_stage = (((report.get("report") or {}).get("stages") or {}).get("image") or {})
            image = image_stage.get("file")
            record_draft(job_id, key, image, brief or prompt, seed=report.get("seed", 43), images=image_stage.get("files") or [])
        except Exception as exc:
            save_state(job_id, review="awaiting_approval")
            append_conversation(job_id, "agent", str(exc)[:800], channel="pipeline")
            return JSONResponse({"error": str(exc)[:800]}, 503)
        reply = (
            "Simple redraft kept Flux loaded and applied the feedback"
            + (" to the selected image." if selected else " to the reference image." if source else " from the current brief.")
            + " Review the new image, send another simple redraft, run a full Qwen redraft, or approve it to reconstruct the 3D mesh."
        )
        append_conversation(job_id, "agent", reply, channel="pipeline")
        result = project_payload(open_store().get_job(job_id))
        result.update({
            "stage": "await_review",
            "route": "text-image-3d",
            "reply": reply,
            "review": True,
            "pipeline": {"id": key, **report},
            "job_id": job_id,
        })
        return JSONResponse(result)


def pipeline_form(payload, state):
    """Build the reconstruct/parts POST body from the UI form and project state.

    Defaults: longest_mm 100, resolution from mesh_detail or 384, num_parts 9,
    recon_backend triposr. job_id and project_name come from the merged state.
    """
    return {
        "longest_mm": float(payload.get("longest_mm") or 100),
        "resolution": int(payload.get("resolution") or state.get("mesh_detail") or 384),
        "num_parts": int(payload.get("num_parts") or 9),
        "recon_backend": "triposr",
        "job_id": state.get("job_id") or "",
        "project_name": state.get("project_name") or "",
    }


async def projects_reconstruct(request: Request):
    """POST /api/projects/{id}/reconstruct — approve the draft and build a mesh.

    Body may include image, resolution, longest_mm, recon_backend.
    Review must be awaiting_approval, approved, awaiting_mesh or done.
    Requires a chosen draft_image. Calls pipeline /approve, waits for
    awaiting_mesh, then record_mesh. Failure restores awaiting_approval.
    """
    from memory import open_store
    from artifacts import append_conversation, load_state, record_approval, record_mesh, select_draft
    job_id = request.path_params["id"]
    if not open_store().get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    payload = await request.json()
    lock = turn_lock(job_id)
    if lock.locked():
        return JSONResponse({"error": TURN_BUSY}, 409)
    async with lock:
        state = load_state(job_id)
        if state.get("review") not in {"awaiting_approval", "approved", "awaiting_mesh", "done"}:
            return JSONResponse({"error": "Approve a Flux draft before reconstructing the mesh"}, 422)
        key = str(state.get("pipeline_id") or "")
        if not key:
            return JSONResponse({"error": "No Flux draft is ready to reconstruct"}, 422)
        try:
            select_draft(job_id, payload.get("image") or state.get("draft_image") or "")
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, 422)
        state = load_state(job_id)
        if not state.get("draft_chosen") or not state.get("draft_image"):
            return JSONResponse({"error": "Select a Flux image before reconstructing the mesh"}, 422)
        append_conversation(job_id, "user", "Approve the selected Flux draft and reconstruct the 3D mesh.", channel="pipeline")
        try:
            record_approval(job_id)
            from artifacts import set_mesh_detail
            if payload.get("resolution") is not None:
                set_mesh_detail(job_id, payload.get("resolution"))
                state = load_state(job_id)
            spec = pipeline_form(payload, {**state, "job_id": job_id, "project_name": (open_store().get_job(job_id) or {}).get("title") or ""})
            spec["image"] = state.get("draft_image")
            await asyncio.to_thread(pipeline_request, f"/jobs/{key}/approve", spec, timeout=15)
            report = await wait_for_pipeline_job(key, {"awaiting_mesh"})
            if report.get("state") != "awaiting_mesh":
                raise RuntimeError(report.get("error") or "3D reconstruction failed")
            recon = (((report.get("report") or {}).get("stages") or {}).get("recon") or {})
            record_mesh(job_id, recon.get("file"))
        except Exception as exc:
            from artifacts import save_state
            save_state(job_id, review="awaiting_approval")
            append_conversation(job_id, "agent", str(exc)[:800], channel="pipeline")
            return JSONResponse({"error": str(exc)[:800]}, 503)
        reply = "Reconstructed the mesh from the approved Flux image. Inspect it in the model viewer, then continue to PartCrafter."
        append_conversation(job_id, "agent", reply, channel="pipeline")
        result = project_payload(open_store().get_job(job_id))
        result.update({
            "stage": "await_review",
            "route": "text-image-3d",
            "reply": reply,
            "review": True,
            "pipeline": {"id": key, **report},
            "job_id": job_id,
        })
        return JSONResponse(result)


async def projects_parts(request: Request):
    """POST /api/projects/{id}/parts — approve the mesh and run PartCrafter.

    Requires review awaiting_mesh or done and a mesh_file. Collects STL
    paths from every pipeline stage, record_parts, sets review done, then
    first_joint_draft. Failure restores awaiting_mesh and mesh_approved
    False. Success reply is the handoff sentence from the README.
    """
    from memory import open_store
    from artifacts import append_conversation, load_state, record_mesh_approval, record_parts
    job_id = request.path_params["id"]
    if not open_store().get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    payload = await request.json()
    lock = turn_lock(job_id)
    if lock.locked():
        return JSONResponse({"error": TURN_BUSY}, 409)
    async with lock:
        state = load_state(job_id)
        if state.get("review") not in {"awaiting_mesh", "done"} or not state.get("mesh_file"):
            return JSONResponse({"error": "Review the reconstructed mesh before PartCrafter"}, 422)
        key = str(state.get("pipeline_id") or "")
        if not key:
            return JSONResponse({"error": "No reconstructed mesh is ready for PartCrafter"}, 422)
        append_conversation(job_id, "user", "Approve the reconstructed mesh and continue to PartCrafter.", channel="pipeline")
        try:
            record_mesh_approval(job_id)
            from artifacts import set_mesh_detail
            if payload.get("resolution") is not None:
                set_mesh_detail(job_id, payload.get("resolution"))
                state = load_state(job_id)
            spec = pipeline_form(payload, {**state, "job_id": job_id, "project_name": (open_store().get_job(job_id) or {}).get("title") or ""})
            await asyncio.to_thread(pipeline_request, f"/jobs/{key}/parts", spec, timeout=15)
            report = await wait_for_pipeline_job(key, {"done"})
            if report.get("state") != "done":
                raise RuntimeError(report.get("error") or "PartCrafter failed")
            files = []
            stages = ((report.get("report") or {}).get("stages") or {})
            for stage in stages.values():
                if isinstance(stage, dict):
                    if stage.get("file"):
                        files.append(str(stage["file"]))
                    if stage.get("assembled"):
                        files.append(str(stage["assembled"]))
                    files.extend(str(item) for item in stage.get("files") or [])
            record_parts(job_id, [path for path in files if str(path).endswith(".stl")])
            from artifacts import save_state
            save_state(job_id, review="done")
        except Exception as exc:
            from artifacts import save_state
            save_state(job_id, review="awaiting_mesh", mesh_approved=False)
            append_conversation(job_id, "agent", str(exc)[:800], channel="pipeline")
            return JSONResponse({"error": str(exc)[:800]}, 503)
        reply = "3D assets created, move to Agentic CAD for further refinement"
        from graph import first_joint_draft
        await first_joint_draft(job_id)
        append_conversation(job_id, "agent", reply, channel="pipeline")
        result = project_payload(open_store().get_job(job_id))
        result.update({
            "stage": "done",
            "route": "text-image-3d",
            "reply": reply,
            "review": False,
            "pipeline": {"id": key, **report},
            "job_id": job_id,
            "files": files,
        })
        return JSONResponse(result)


# ---------------------------------------------------------------------------
# Thin proxies to the GPU pipeline service
# ---------------------------------------------------------------------------

async def start_pipeline(request: Request):
    """POST /api/pipeline — proxy POST /jobs with the raw JSON body.

    Returns the pipeline JSON and status code, or 503 on connection error.
    Does not take the project turn lock.
    """
    payload = await request.json()
    try:
        data, code = await asyncio.to_thread(pipeline_request, "/jobs", payload, timeout=15)
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:800]}, 503)
    return JSONResponse(data, code)


async def pipeline_action(request: Request):
    """POST /api/pipeline/{id}/{action} — proxy POST /jobs/{id}/{action}."""
    key = request.path_params["id"]
    action = request.path_params["action"]
    raw = await request.body()
    payload = json.loads(raw or b"{}")
    try:
        data, code = await asyncio.to_thread(pipeline_request, f"/jobs/{key}/{action}", payload, timeout=15)
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:800]}, 503)
    return JSONResponse(data, code)


async def pipeline_job(request: Request):
    """GET /api/pipeline/{id} — proxy GET /jobs/{id}."""
    key = request.path_params["id"]
    try:
        data, code = await asyncio.to_thread(pipeline_request, f"/jobs/{key}", timeout=15)
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:800]}, 503)
    return JSONResponse(data, code)


# ---------------------------------------------------------------------------
# Outputs, downloads and STL upload/inspect
# ---------------------------------------------------------------------------

async def outputs_index(request: Request):
    """GET /api/outputs?job_id= — files, zip URL and output_dir for one project.

    Missing job_id yields empty files and zip. Unknown job_id -> 404.
    """
    from memory import open_store
    job_id = str(request.query_params.get("job_id") or "").strip()
    if job_id and not open_store().get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    files = await asyncio.to_thread(list_downloads, job_id) if job_id else []
    zip_url = f"/download.zip?job_id={job_id}" if job_id else ""
    from artifacts import load_state
    output_dir = ((load_state(job_id) or {}).get("output_dir") if job_id else "") or (f"outputs/{job_id}" if job_id else "")
    return JSONResponse({"files": files, "zip": zip_url, "job_id": job_id, "output_dir": output_dir})


async def download_file(request: Request):
    """GET /download/{path} — FileResponse for a safe inputs/outputs path.

    Invalid path 400, missing file 404. Cache-Control no-store.
    """
    try:
        target = safe_download(request.path_params["path"])
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 400)
    except FileNotFoundError:
        return JSONResponse({"error": "Missing file"}, 404)
    return FileResponse(target, filename=target.name, headers={"Cache-Control": "no-store"})


def download_zip(request: Request):
    """GET /download.zip?job_id= — zip of list_downloads for that project.

    Requires a selected existing project. Archive names use the stored
    relative paths. Filename is <project_slug or job_id>-outputs.zip.
    """
    import io
    import zipfile
    job_id = str(request.query_params.get("job_id") or "").strip()
    if not job_id:
        return JSONResponse({"error": "Select a project before downloading outputs"}, 422)
    from memory import open_store
    from artifacts import load_state
    if not open_store().get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in list_downloads(job_id):
            archive.write(ROOT / item["path"], item["path"])
    return Response(
        buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename={((load_state(job_id) or {}).get('project_slug') or job_id)}-outputs.zip"},
    )


async def upload_stl(request: Request):
    """POST /api/upload — multipart STL into inputs/.

    Form field "file". Empty, non-STL or over UPLOAD_LIMIT -> 422.
    Name collisions get a 3-byte hex suffix. Then inspect_stl.inspect_file
    is attempted; inspect errors are returned in the inspect object rather
    than failing the upload. Response: path, bytes, inspect.
    """
    form = await request.form()
    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        return JSONResponse({"error": "Choose an STL file"}, 422)
    try:
        name = safe_upload_name(upload.filename)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    data = await upload.read()
    if not data:
        return JSONResponse({"error": "The STL file is empty"}, 422)
    if len(data) > UPLOAD_LIMIT:
        return JSONResponse({"error": "STL files must be 128 MiB or smaller"}, 422)
    folder = ROOT / "inputs"
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / name
    if dest.exists():
        dest = folder / f"{dest.stem}-{os.urandom(3).hex()}{dest.suffix}"
    dest.write_bytes(data)
    report = None
    try:
        import sys
        sys.path.insert(0, str(ROOT))
        from inspect_stl import inspect_file
        report = await asyncio.to_thread(inspect_file, dest)
        report["path"] = str(dest.relative_to(ROOT))
    except Exception as exc:
        report = {"path": str(dest.relative_to(ROOT)), "error": str(exc)[:400]}
    return JSONResponse({"path": str(dest.relative_to(ROOT)), "bytes": dest.stat().st_size, "inspect": report})


async def inspect_uploaded(request: Request):
    """GET /api/inspect?path= — inspect_stl report for an existing STL.

    Path must pass safe_download and end in .stl. Report includes path.
    """
    rel = request.query_params.get("path") or ""
    try:
        target = safe_download(rel)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 400)
    except FileNotFoundError:
        return JSONResponse({"error": "Missing file"}, 404)
    if target.suffix.lower() != ".stl":
        return JSONResponse({"error": "Inspect an STL file"}, 422)
    import sys
    sys.path.insert(0, str(ROOT))
    from inspect_stl import inspect_file
    report = await asyncio.to_thread(inspect_file, target)
    report["path"] = str(target.relative_to(ROOT))
    return JSONResponse(report)


# ---------------------------------------------------------------------------
# Viewer models and markup
# ---------------------------------------------------------------------------

async def models_index(_request):
    """GET /api/models — {"files": await asyncio.to_thread(list_models)} of real STL files."""
    return JSONResponse({"files": await asyncio.to_thread(list_models)})


async def markup_index(request: Request):
    """GET /api/markup?job_id= — markup job dict, or {"items": []} if no job_id."""
    job_id = request.query_params.get("job_id") or ""
    return JSONResponse(get_job(job_id) if job_id else {"items": []})


async def markup_save(request: Request):
    """POST /api/markup — save one viewer item. Body: {job_id, item} or the item fields.

    Validation errors -> 422. Returns the updated markup job.
    """
    payload = await request.json()
    try:
        job = save_item(str(payload.get("job_id") or ""), payload.get("item") or payload)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    return JSONResponse(job)


async def markup_delete(request: Request):
    """POST /api/markup/delete — body {job_id, id}. Returns the updated job."""
    payload = await request.json()
    try:
        job = delete_item(str(payload.get("job_id") or ""), str(payload.get("id") or ""))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    return JSONResponse(job)


async def markup_preview(request: Request):
    """POST /api/markup/preview — body {job_id, id}. Writes a transformed STL.

    Any exception becomes 422 with a truncated error string.
    """
    payload = await request.json()
    try:
        report = apply_preview(str(payload.get("job_id") or ""), str(payload.get("id") or ""))
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:400]}, 422)
    return JSONResponse(report)


async def pipeline_image(request: Request):
    """GET /api/pipeline/{id}/image — proxy the draft PNG or JSON error."""
    key = request.path_params["id"]
    try:
        data, code = await asyncio.to_thread(pipeline_request, f"/jobs/{key}/image", timeout=15)
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:800]}, 503)
    if isinstance(data, (bytes, bytearray)):
        return Response(data, media_type="image/png", status_code=code)
    return JSONResponse(data, code)


# ---------------------------------------------------------------------------
# Joint catalog and per-project articulation actions
# ---------------------------------------------------------------------------

async def editor_script(_request):
    return Response((HERE / "editor.js").read_text(encoding="utf-8"),
                    media_type="application/javascript", headers={"Cache-Control": "no-store"})


async def joints_script(_request):
    """GET /joints.js — serve the joints workspace script, uncached."""
    text = (HERE / "joints.js").read_text(encoding="utf-8")
    return Response(text, media_type="application/javascript", headers={"Cache-Control": "no-store"})


async def joints_catalog(_request):
    """GET /api/joints — joint_plan.catalog() for the Joint catalog UI."""
    import joint_plan
    return JSONResponse(joint_plan.catalog())


async def joint_icon(request: Request):
    """GET /joints/{kind}.svg — SVG icon for one catalog joint id.

    Unknown kind -> 404. Cached for one hour. Importing joint_plan adds
    the repo root to sys.path so joint_icons can be imported.
    """
    import joint_plan  # noqa: F401  (adds the project root to sys.path)
    from joint_icons import ICONS, icon_svg
    kind = request.path_params["kind"]
    if kind not in ICONS:
        return JSONResponse({"error": "Unknown joint"}, 404)
    return Response(icon_svg(kind), media_type="image/svg+xml", headers={"Cache-Control": "max-age=3600"})


async def project_joints(request: Request):
    """GET /api/projects/{id}/joints — current plan, part count, pending flag.

    pending is joint_plan.needs_parts_draft. Unknown project -> 404.
    """
    from memory import open_store
    import joint_plan
    job_id = request.path_params["id"]
    if not open_store().get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    sources = joint_plan.source_parts(job_id)
    return JSONResponse({"plan": joint_plan.load_plan(job_id), "parts": len(sources),
                         "part_files": [part["file"] for part in sources],
                         "pending": joint_plan.needs_parts_draft(job_id)})


async def project_joints_action(request: Request):
    """POST /api/projects/{id}/joints/{action} — mutate the articulation draft.

    Requires design_request_allowed and the turn lock. Actions:
      draft  create_draft from description/family/source/model
      guide  joint_plan.guide with agent.complete_json
      edit   row-control edits
      pin    add one pin
      auto   draft_for_parts or existing plan
      pins   apply_pins in one pass; notes returned separately
      build  write joint STLs
      sample write a fit coupon
    ValueError/TypeError -> 422, other errors -> 503, unknown action -> 404.
    """
    from memory import open_store
    from artifacts import append_conversation, design_request_allowed
    import joint_plan
    job_id, action = request.path_params["id"], request.path_params["action"]
    if not open_store().get_job(job_id):
        return JSONResponse({"error": "Unknown project"}, 404)
    payload = await request.json()
    if not design_request_allowed(job_id):
        # An explicit conversion of the reviewed reconstruction can skip PartCrafter.
        from artifacts import load_state
        mesh = load_state(job_id).get("mesh_file")
        if action != "character" or not mesh or payload.get("model") != mesh:
            return JSONResponse({"error": "Select the project reconstruction or switch to Agentic CAD"}, 422)
    lock = turn_lock(job_id)
    if lock.locked():
        return JSONResponse({"error": TURN_BUSY}, 409)
    async with lock:
        try:
            if action == "detail":
                plan = await asyncio.to_thread(joint_plan.detailed_draft, job_id, payload.get("model",""),
                    payload.get("height",100),payload.get("preset","auto"),payload.get("armored",False),
                    payload.get("up","auto"),payload.get("subframe",True),payload.get("description",""))
                message = joint_plan.draft_message(plan)
                append_conversation(job_id,"agent",message,channel="cad")
                return JSONResponse({"plan":plan,"message":message})
            if action == "character":
                result = await asyncio.to_thread(joint_plan.fit_character, job_id, payload.get("model"),
                    payload.get("preset","auto"),payload.get("armored",False),
                    payload.get("height",177.8),payload.get("up","auto"))
                append_conversation(job_id,"agent",result["message"]+" "+result["report"],channel="cad")
                return JSONResponse(result)
            if action == "draft":
                plan = await asyncio.to_thread(joint_plan.create_draft, job_id, payload.get("description") or "",
                                               payload.get("family") or "auto", payload.get("source") or "auto",
                                               payload.get("model") or "")
                message = joint_plan.draft_message(plan)
                append_conversation(job_id, "agent", message, channel="cad")
                return JSONResponse({"plan": plan, "message": message})
            if action == "guide":
                from agent import complete_json
                text = str(payload.get("text") or "")
                plan, changes, unparsed = await asyncio.to_thread(joint_plan.guide, job_id, text, payload.get("focus") or "", complete_json)
                message = "\n".join(changes) or "I couldn't match that to the draft."
                if unparsed:
                    message += "\nNot applied: " + "; ".join(unparsed) + "\nName a joint or object and a direction, such as \"add a hinge on the north end of " + plan["objects"][0]["name"] + "\"."
                append_conversation(job_id, "user", text, channel="cad")
                append_conversation(job_id, "agent", message, channel="cad")
                return JSONResponse({"plan": plan, "changes": changes, "message": message})
            if action == "edit":
                plan, changes = await asyncio.to_thread(joint_plan.edit_plan, job_id, payload)
                return JSONResponse({"plan": plan, "changes": changes, "message": "\n".join(changes)})
            if action == "pin":
                plan, changes, entry = await asyncio.to_thread(joint_plan.add_pin, job_id, payload)
                append_conversation(job_id, "user", changes[0], channel="cad")
                return JSONResponse({"plan": plan, "changes": changes, "pin": entry, "message": changes[0]})
            if action == "auto":
                plan = await asyncio.to_thread(joint_plan.draft_for_parts, job_id) or joint_plan.load_plan(job_id)
                return JSONResponse({"plan": plan, "message": joint_plan.draft_message(plan) if plan else ""})
            if action == "pins":
                plan, changes, entries = await asyncio.to_thread(joint_plan.apply_pins, job_id, payload.get("pins") or [])
                append_conversation(job_id, "user", " ".join(changes), channel="cad")
                notes = [e for e in entries if e["kind"] == "note"]
                return JSONResponse({"plan": plan, "changes": changes, "pins": entries, "notes": notes,
                                     "message": f"Applied {len(entries)} pin{'s' if len(entries) != 1 else ''} in one pass."})
            if action == "build":
                result = await asyncio.to_thread(joint_plan.build, job_id, payload.get("objects") or payload.get("object") or "")
                fit = result.get("fit") or {}
                result["message"] = "\n".join([
                    f"Built {len(result['files'])} object file(s) with prototype joints. Print a fit coupon first.",
                    fit.get("summary") or "",
                    f"Fit revisions: {result.get('revisions', 0)} of {result.get('budget', 0)}.",
                    *result["notes"],
                ])
                append_conversation(job_id, "agent", result["message"], channel="cad")
                return JSONResponse(result)
            if action == "sample":
                path = await asyncio.to_thread(joint_plan.coupon, job_id, payload.get("joint") or "", payload.get("size_mm"))
                return JSONResponse({"path": path})
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": str(exc)[:400]}, 422)
        except Exception as exc:
            return JSONResponse({"error": str(exc)[:600]}, 503)
    return JSONResponse({"error": "Unknown joint action"}, 404)


# ---------------------------------------------------------------------------
# Route table and process entry
# ---------------------------------------------------------------------------

def _settings():
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import gen_settings
    return gen_settings


def _settings_view():
    """Settings schema and values, plus what Auto currently resolves to."""
    view = _settings().describe()
    size = 512 if sandbox_status().get("dev") else 768
    view["auto"] = {"image": {"width": size, "height": size}}
    return view


async def settings_index(_request):
    """GET /api/settings: schema, stored overrides and preset names."""
    return JSONResponse(_settings_view())


async def settings_save(request: Request):
    """POST /api/settings with {values: {group: {key: value}}}, {preset} or {reset: group}."""
    gs = _settings()
    payload = await request.json()
    try:
        if payload.get("preset"):
            if payload["preset"] not in gs.PRESETS:
                raise ValueError("Unknown preset")
            gs.save(gs.PRESETS[payload["preset"]], replace=True)
        elif payload.get("reset"):
            group = payload["reset"]
            if group not in gs.FIELDS:
                raise ValueError("Unknown settings group")
            gs.save({group: {key: None for key in gs.FIELDS[group]}})
        else:
            gs.save(payload.get("values") or {})
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 422)
    return JSONResponse(_settings_view())


async def plate_request(request):
    import joint_plan  # adds the repo root
    import plate_tools
    return await plate_tools.web(request)


app = Starlette(routes=[Route('/plate/{action}', plate_request, methods=['POST']),

    Route("/health.js", lambda _r: FileResponse(HERE / "health.js", media_type="text/javascript")),
    Route("/health.css", lambda _r: FileResponse(HERE / "health.css", media_type="text/css")),
    Route("/settings.js", lambda _r: Response((HERE / "settings.js").read_text(encoding="utf-8"), media_type="application/javascript", headers={"Cache-Control": "no-store"})),
    Route("/api/settings", settings_index),
    Route("/api/settings", settings_save, methods=["POST"]),
    Route("/sheet.js", lambda _r: FileResponse(HERE.parent / "sheet.js", media_type="text/javascript")),
    Route("/joints.js", joints_script),
    Route("/editor.js", editor_script),
    Route("/joints/{kind}.svg", joint_icon),
    Route("/api/joints", joints_catalog),
    Route("/api/projects/{id}/joints", project_joints),
    Route("/api/projects/{id}/joints/{action}", project_joints_action, methods=["POST"]),
    Route("/", home),
    Route("/markup.js", markup_script),
    Route("/api/models", models_index),
    Route("/api/markup", markup_index),
    Route("/api/markup", markup_save, methods=["POST"]),
    Route("/api/markup/delete", markup_delete, methods=["POST"]),
    Route("/api/markup/preview", markup_preview, methods=["POST"]),
    Route("/api/status", status),
    Route("/api/progress", progress),
    Route("/api/mcp", inventory),
    Route("/api/skill", skill),
    Route("/api/prompts", prompts),
    Route("/api/projects", projects_index),
    Route("/api/projects", projects_create, methods=["POST"]),
    Route("/api/projects/{id}", projects_rename, methods=["POST"]),
    Route("/api/projects/{id}/pipeline", projects_pipeline, methods=["POST"]),
    Route("/api/projects/{id}/recon", projects_recon, methods=["POST"]),
    Route("/api/projects/{id}/reference", projects_reference, methods=["POST", "DELETE"]),
    Route("/api/projects/{id}/image-profile", projects_image_profile, methods=["POST"]),
    Route("/api/projects/{id}/draft-count", projects_draft_count, methods=["POST"]),
    Route("/api/projects/{id}/mesh-detail", projects_mesh_detail, methods=["POST"]),
    Route("/api/projects/{id}/handoff", projects_handoff, methods=["POST"]),
    Route("/api/projects/{id}/draft", projects_select_draft, methods=["POST"]),
    Route("/api/projects/{id}/simple-redraft", projects_simple_redraft, methods=["POST"]),
    Route("/api/projects/{id}/reconstruct", projects_reconstruct, methods=["POST"]),
    Route("/api/projects/{id}/parts", projects_parts, methods=["POST"]),
    Route("/api/projects/{id}/lora", projects_lora, methods=["POST"]),
    Route("/api/loras", loras_index),
    Route("/api/loras", loras_upload, methods=["POST"]),
    Route("/api/chat", complete, methods=["POST"]),
    Route("/api/pipeline", start_pipeline, methods=["POST"]),
    Route("/api/pipeline/{id}/image", pipeline_image),
    Route("/api/pipeline/{id}/{action}", pipeline_action, methods=["POST"]),
    Route("/api/pipeline/{id}", pipeline_job),
    Route("/api/outputs", outputs_index),
    Route("/api/upload", upload_stl, methods=["POST"]),
    Route("/api/inspect", inspect_uploaded),
    Route("/download.zip", download_zip),
    Route("/download/{path:path}", download_file),
])


if __name__ == "__main__":
    print(f"U1 local skill pod http://{HOST}:{PORT}", flush=True)
    uvicorn.run(app, host=HOST, port=PORT)
