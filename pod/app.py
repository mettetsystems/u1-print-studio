"""Portable local UI for the disconnected U1 design skill."""
import json
import os
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response
from starlette.routing import Route
from starlette.datastructures import UploadFile
import uvicorn

from agent import list_mcp_tools, skill_text
from graph import run_job
from discover import discover, save
from files import UPLOAD_LIMIT, list_downloads, list_inputs, safe_download, safe_upload_name

ROOT = Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()
HOST = os.environ.get("U1_POD_HOST", "127.0.0.1")
PORT = int(os.environ.get("U1_POD_PORT", "47832"))
PIPELINE = os.environ.get("U1_PIPELINE_URL", "http://127.0.0.1:47833")
IMAGE = os.environ.get("U1_IMAGE_URL", "http://127.0.0.1:47834")
HERE = Path(__file__).resolve().parent


def pipeline_request(path, payload=None, timeout=8):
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
        raise RuntimeError("Start the local GPU pipeline with make pipeline") from exc


async def home(_request):
    html = (HERE / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html, headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"})


async def status(_request):
    report = discover()
    save(report)
    inventory = await list_mcp_tools()
    return JSONResponse({
        "offline": report.get("offline", True),
        "sandbox": sandbox_status(),
        "root": str(ROOT),
        "skill": "u1-design-local",
        "model": report,
        "mcp": [{"name": item["name"], "ok": item["ok"], "tools": [t["tool"] for t in item["tools"]],
                 "error": item.get("error")} for item in inventory],
        "pipeline": pipeline_status(),
        "image": image_status(),
        "prompts": prompt_catalog(),
        "inputs": list_inputs(),
    })


def sandbox_status():
    path = ROOT / "pod" / "sandbox.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"sandbox": "pod", "mode": "unset", "tools": "local", "files": "local"}


def image_status():
    from urllib.request import urlopen
    try:
        with urlopen(IMAGE + "/status", timeout=2) as response:
            return json.loads(response.read().decode())
    except Exception as exc:
        return {"service": False, "error": str(exc)[:200]}


def prompt_catalog():
    import sys
    sys.path.insert(0, str(ROOT))
    from prompts import catalog
    return catalog()


def pipeline_status():
    try:
        data, _ = pipeline_request("/status")
        data["service"] = True
        return data
    except Exception as exc:
        return {"service": False, "error": str(exc)}


async def inventory(_request):
    return JSONResponse(await list_mcp_tools())


async def skill(_request):
    return JSONResponse({"name": "u1-design-local", "text": skill_text()})


async def prompts(_request):
    return JSONResponse(prompt_catalog())


async def complete(request: Request):
    payload = await request.json()
    messages = payload.get("messages") or []
    if payload.get("prompt"):
        messages = list(messages) + [{"role": "user", "content": str(payload["prompt"])}]
    if not messages:
        return JSONResponse({"error": "Send a prompt"}, 422)
    try:
        result = await run_job(messages, job_id=payload.get("job_id"), prompt=payload.get("prompt"))
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:800]}, 503)
    return JSONResponse(result)


async def start_pipeline(request: Request):
    payload = await request.json()
    try:
        data, code = pipeline_request("/jobs", payload, timeout=15)
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:800]}, 503)
    return JSONResponse(data, code)


async def pipeline_job(request: Request):
    key = request.path_params["id"]
    try:
        data, code = pipeline_request(f"/jobs/{key}", timeout=15)
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:800]}, 503)
    return JSONResponse(data, code)


async def outputs_index(_request):
    return JSONResponse({"files": list_downloads(), "zip": "/download.zip"})


async def download_file(request: Request):
    try:
        target = safe_download(request.path_params["path"])
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, 400)
    except FileNotFoundError:
        return JSONResponse({"error": "Missing file"}, 404)
    return FileResponse(target, filename=target.name)


async def download_zip(_request):
    import io
    import zipfile
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for item in list_downloads():
            if item["path"].startswith("outputs/"):
                archive.write(ROOT / item["path"], item["path"])
    return Response(
        buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=u1-pod-outputs.zip"},
    )


async def upload_stl(request: Request):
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
        report = inspect_file(dest)
        report["path"] = str(dest.relative_to(ROOT))
    except Exception as exc:
        report = {"path": str(dest.relative_to(ROOT)), "error": str(exc)[:400]}
    return JSONResponse({"path": str(dest.relative_to(ROOT)), "bytes": dest.stat().st_size, "inspect": report})


async def inspect_uploaded(request: Request):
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
    report = inspect_file(target)
    report["path"] = str(target.relative_to(ROOT))
    return JSONResponse(report)


async def pipeline_image(request: Request):
    key = request.path_params["id"]
    try:
        data, code = pipeline_request(f"/jobs/{key}/image", timeout=15)
    except Exception as exc:
        return JSONResponse({"error": str(exc)[:800]}, 503)
    if isinstance(data, (bytes, bytearray)):
        return Response(data, media_type="image/png", status_code=code)
    return JSONResponse(data, code)


app = Starlette(routes=[
    Route("/", home),
    Route("/api/status", status),
    Route("/api/mcp", inventory),
    Route("/api/skill", skill),
    Route("/api/prompts", prompts),
    Route("/api/chat", complete, methods=["POST"]),
    Route("/api/pipeline", start_pipeline, methods=["POST"]),
    Route("/api/pipeline/{id}/image", pipeline_image),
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
