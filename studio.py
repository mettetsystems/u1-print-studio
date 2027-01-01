"""Loopback-only job service. One GPU job at a time."""
# ---------------------------------------------------------------------------
# Role
# ---------------------------------------------------------------------------
# This is the CPU/GPU desktop studio HTTP server. It serves the static UI
# (index.html, viewer.js, sheet.js), accepts photo uploads, queues one
# reconstruction job at a time, and exposes an OpenAPI 3.1 document.
# desktop.sh cad starts it with U1_CAD_ONLY=1 for the CPU-only path
# (make run). desktop.sh studio starts it without that flag for GPU
# generation (make run-gpu).
#
# How it connects
# ---------------
# pipeline.py supplies ROOT, source() (filename checks under inputs/) and
# generate() (TripoSR reconstruction). Text and 2D-reference jobs spawn
# .text/bin/python reference.py, which writes a PNG into inputs/.
# index.html is read on every GET / and has the session token plus a few
# CAD-mode strings substituted before the HTML is returned. viewer.js and
# sheet.js are served as static files. openai_job.py imports BASE_URL and
# Job from this module. test_local.py drives the ASGI app in-process.
# Job history lives only in the jobs dict; STL/PNG files persist on disk.
# ---------------------------------------------------------------------------
import json
import os
import secrets
from stage_runtime import run_stage
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.applications import Starlette
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Route
from pipeline import ROOT, generate, source

# ---------------------------------------------------------------------------
# Process-wide configuration
# ---------------------------------------------------------------------------
# U1_PORT defaults to 47831, matching README and Makefile. Invalid values
# fail at import so a bad export cannot bind a random port later.
PORT = int(os.getenv('U1_PORT', '47831'))
if not 1 <= PORT <= 65535:
    raise ValueError('U1_PORT must be between 1 and 65535')
BASE_URL = f'http://127.0.0.1:{PORT}'
# desktop.sh cad sets this so make run stays CPU-only: GPU job POST is
# refused, the generation form is hidden, and OpenAPI exposes the CPU assistant and uploads.
CAD_ONLY = os.getenv("U1_CAD_ONLY") == "1"
# Fresh bearer token each process. Printed at startup; the UI embeds it.
TOKEN = secrets.token_urlsafe()
# One worker so Flux/TripoSR never overlap on the same GPU.
pool = ThreadPoolExecutor(max_workers=1)
# In-memory job table keyed by uuid4 hex. Lost on restart.
jobs = {}
# Suggested Orca starting profiles shown after a successful STL. These are
# text hints only; this server never slices.
profiles = {
    'display': '2 walls, 10% adaptive cubic',
    'bending': '4 walls, 15% gyroid',
    'compression': '3 walls, 20% cubic',
    'changing': '4 walls, 20% gyroid',
}


# ---------------------------------------------------------------------------
# Job request schema
# ---------------------------------------------------------------------------
class Job(BaseModel):
    """Validated POST /jobs body.

    Inputs: JSON fields mode, prompt, filename, longest_mm, resolution, load.
    Outputs: a Job instance after valid_input runs.
    Side effects: image mode calls pipeline.source(), which raises if the
    filename is not a PNG/JPEG already stored in inputs/.
    Units: longest_mm is millimetres along the longest bounding-box axis
    after reconstruction. resolution is the TripoSR marching-cubes grid.
    Extra keys are forbidden so a client cannot smuggle unused fields.
    """
    model_config = ConfigDict(extra='forbid')
    mode: Literal['text', 'image', 'reference']
    prompt: str = Field(default='', max_length=800)
    filename: str = Field(default='', max_length=200)
    longest_mm: float = Field(default=100, gt=0, le=1000)
    resolution: Literal[128, 256, 384, 512] = 256
    load: Literal['display', 'bending', 'compression', 'changing'] = 'display'

    @model_validator(mode='after')
    def valid_input(self):
        if self.mode == 'image':
            source(self.filename)
        elif not self.prompt.strip():
            raise ValueError('Enter a description')
        return self


# ---------------------------------------------------------------------------
# Background reconstruction
# ---------------------------------------------------------------------------
def run(key, spec):
    """Execute one queued job on the single worker thread.

    Inputs: key (job id already present in jobs); spec (validated Job).
    Outputs: none. Mutates jobs[key] to running, then done or failed.
    Side effects: may spawn reference.py to write inputs/<key>.png, then
    call pipeline.generate() which writes outputs/<uuid>/preview.stl and
    report.json. Errors are stored as error text truncated to 600 chars.
    Units: spec.longest_mm and spec.resolution are forwarded unchanged.
    Text and reference modes both generate a PNG. Only text and image
    modes then reconstruct an STL. Reference mode stops after the PNG.
    """
    data = jobs[key]
    data['state'] = 'running'
    try:
        filename = spec.filename
        if spec.mode != 'image':
            python = ROOT / '.text/bin/python'
            if not python.exists():
                raise ValueError('Run make setup-text first')
            # Prompt is rewritten so Flux/TripoSR see an isolated, reconstruction-
            # friendly view rather than the user's raw description.
            prompt = ('Single isolated 3D printable sculpture of ' + spec.prompt +
                      '. Full object in frame, three-quarter view, matte surface, thick joined '
                      'features, clear silhouette, plain white background, diffuse lighting, '
                      'no shadows, props, labels, lettering or borders.')
            filename = key + '.png'
            run_stage("image", [python, ROOT/'reference.py', prompt, ROOT/'inputs'/filename]).check_returncode()
            data.update(reference=f'/jobs/{key}/png', filename=filename, prompt=prompt)
        if spec.mode != 'reference':
            report = generate(filename, spec.longest_mm, spec.resolution)
            data.update(report=report, stl=f'/jobs/{key}/stl')
        data['state'] = 'done'
    except Exception as exc:
        data.update(state='failed', error=str(exc)[:600])


# ---------------------------------------------------------------------------
# Static assets and optional kit files
# ---------------------------------------------------------------------------
async def sheet_script(request):
    """Serve sheet.js for the parts-sheet planner.

    Inputs: Starlette request (unused).
    Outputs: FileResponse of ROOT/sheet.js as text/javascript.
    Side effects: reads the file from disk.
    """
    return FileResponse(ROOT/'sheet.js', media_type='text/javascript')


async def viewer_script(request):
    """Serve viewer.js for the WebGL STL preview.

    Inputs: Starlette request (unused).
    Outputs: FileResponse of ROOT/viewer.js as text/javascript.
    Side effects: reads the file from disk.
    """
    return FileResponse(ROOT/'viewer.js', media_type='text/javascript')


async def kit_file(request):
    """Serve an allow-listed file from outputs/roxy/.

    Inputs: path parameter name.
    Outputs: FileResponse, or JSON 404 if the name is not on the allow
    list or the file is missing.
    Side effects: reads the file. The allow list blocks path traversal
    because only exact basenames are accepted.
    """
    name = request.path_params['name']
    path = ROOT / 'outputs' / 'roxy' / name
    if name not in {'assembled.stl', 'U1.stl', 'viewer.json', 'preview.png', 'rear.png', 'standing.png', 'standing.stl', 'U1-color.3mf', 'Roxy-Wide.zip', 'Roxy-Two.zip'} or not path.is_file():
        return JSONResponse({'error': 'Unknown kit file'}, 404)
    return FileResponse(path)


# ---------------------------------------------------------------------------
# HTML shell
# ---------------------------------------------------------------------------
async def home(request):
    """Return index.html with the session token and optional CAD/kit edits.

    Inputs: Starlette request (unused).
    Outputs: HTMLResponse with Cache-Control no-store and X-Frame-Options
    DENY so the token-bearing page is not cached or framed.
    Side effects: reads index.html. Substitutes the generated bearer token
    into the page. CAD_ONLY hides GPU generation controls and rewrites a
    few labels. If outputs/roxy/viewer.json exists, the kit panel is shown.
    """
    html = (ROOT/'index.html').read_text().replace('TOKEN_VALUE', TOKEN)
    if CAD_ONLY:
        html = html.replace('<form id="assistant" hidden', '<form id="assistant"')
        html = html.replace('<form id="form">','<form id="form" hidden>').replace(
            '<section>', '<section style="grid-template-columns:1fr">').replace(
            'Design a printable object','Review CAD parts').replace('Ready to create','Open a CAD export')
    if (ROOT/'outputs/roxy/viewer.json').is_file():
        html = html.replace('id="roxy" hidden', 'id="roxy"')
    return HTMLResponse(html,
                        headers={'Cache-Control': 'no-store', 'X-Frame-Options': 'DENY'})


# ---------------------------------------------------------------------------
# Upload and job submission
# ---------------------------------------------------------------------------
async def submit(request):
    """Handle POST /upload and POST /jobs.

    Inputs: Authorization Bearer token; multipart image for /upload, or
    JSON Job body for /jobs.
    Outputs: 200 {filename} after upload; 202 {id} after a job is queued;
    401 on a bad token; 422 on validation errors; 503 if CAD_ONLY and the
    path is not /upload.
    Side effects: writes an orientation-corrected RGBA PNG under inputs/
    named uuid4().hex + '.png'. Queues run() on the single worker.
    Units: upload size limit is 16_000_000 bytes; pixel count limit is
    24_000_000. Image metadata is cleared before save.
    GET handlers do not call this function, so job lookup is unauthenticated.
    """
    if CAD_ONLY and request.url.path != '/upload':
        return JSONResponse({'error':'GPU generation is disabled in CAD mode'},503)
    if not secrets.compare_digest(request.headers.get('authorization','').encode(), ('Bearer '+TOKEN).encode()):
        return JSONResponse({'error':'Invalid local token'}, 401)
    try:
        if request.url.path == '/upload':
            async with request.form(max_files=1, max_fields=0) as form:
                upload = form['image']
                if not upload.size or upload.size > 16_000_000:
                    raise ValueError('Maximum 16 MB')
                from PIL import Image
                try:
                    decoded = Image.open(upload.file, formats=['JPEG','PNG'])
                except (Image.DecompressionBombError, OSError) as exc:
                    raise ValueError('Choose a valid PNG or JPEG up to 24 megapixels') from exc
                with decoded as photo:
                    if photo.width * photo.height > 24000000:
                        raise ValueError('Maximum 24 megapixels')
                    name = uuid4().hex + '.png'
                    from PIL.ImageOps import exif_transpose
                    # Apply EXIF orientation, drop metadata, always store PNG.
                    image = exif_transpose(photo).convert('RGBA')
                    image.info.clear()
                    image.save(ROOT/'inputs'/name)
                return JSONResponse({'filename':name})
        spec = Job.model_validate(await request.json())
    except (ValueError, OSError, KeyError, AttributeError) as e:
        return JSONResponse({'error':str(e)[:500]},422)
    key = uuid4().hex
    jobs[key] = dict(state='queued', starting_profile=profiles[spec.load])
    pool.submit(run, key, spec)
    return JSONResponse({'id':key},202)


# ---------------------------------------------------------------------------
# Job lookup and downloads
# ---------------------------------------------------------------------------
async def lookup(request):
    """Return job JSON or a generated PNG/STL.

    Inputs: path id, optional kind (stl or png).
    Outputs: JSON copy of the job dict; FileResponse preview.stl; FileResponse
    of the source PNG; or JSON 404.
    Side effects: reads jobs and the files named in the report. STL download
    uses the absolute path stored in report['file'] from pipeline.export.
    No bearer check: any local client that knows the id can read the job.
    """
    data = jobs.get(request.path_params['id'])
    kind = request.path_params.get('kind')
    if data and not kind:
        return JSONResponse(data.copy())
    if data and kind == 'stl' and 'stl' in data:
        return FileResponse(data['report']['file'], filename='preview.stl')
    if data and kind == 'png' and 'reference' in data:
        return FileResponse(source(data['filename']))
    return JSONResponse({'error':'Unknown job or file'},404)


# ---------------------------------------------------------------------------
# OpenAPI document
# ---------------------------------------------------------------------------
def operation(name, status='200', body=None, args=()):
    """Build one OpenAPI operation object.

    Inputs: operationId name; success status string; optional requestBody
    content map; optional path parameter names.
    Outputs: dict with responses, and security+requestBody when body is set.
    Side effects: none.
    When body is present the operation requires the local bearer scheme.
    GET operations omit security, matching lookup()'s missing token check.
    """
    op = dict(operationId=name, responses={status:{'description':'Success'}})
    if body:
        op.update(security=[{'local':[]}], requestBody={'required':True, 'content':body})
    if args:
        op['parameters'] = [dict(name=n, required=True, schema={'type':'string'}, **{'in':'path'}) for n in args]
    return op


async def assistant(request):
    """CPU endpoint and tool broker. The browser never handles provider credentials."""
    if not CAD_ONLY:
        return JSONResponse({"error": "Use make run for the CPU assistant"}, 404)
    if not secrets.compare_digest(request.headers.get('authorization', '').encode(), ('Bearer ' + TOKEN).encode()):
        return JSONResponse({"error": "Invalid local token"}, 401)
    import cpu_agent
    try:
        if request.url.path == "/ai/status":
            return JSONResponse(await cpu_agent.describe(request.query_params.get("refresh") == "1"))
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("session", ""), str):
            raise ValueError("Expected an assistant request")
        return JSONResponse(await cpu_agent.turn(body))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)[:500]}, 422)


async def artifact(request):
    if CAD_ONLY:
        import cpu_agent
        path = cpu_agent.download(**request.path_params)
        if path:
            return FileResponse(path, filename=path.name)
    return JSONResponse({"error": "Unknown output"}, 404)


async def schema(request):
    """Serve the OpenAPI 3.1 document for this process.

    Inputs: Starlette request (unused).
    Outputs: JSONResponse. CAD_ONLY exposes uploads and AI routes.
    Side effects: none. servers[0].url is BASE_URL for the current PORT.
    """
    upload = {'type':'object','required':['image'],'properties':{'image':{'type':'string','format':'binary'}}}
    schema_doc = {'openapi':'3.1.0','info':{'title':'U1 CAD viewer' if CAD_ONLY else 'U1 Studio','version':'1.0'},
        'servers':[{'url':BASE_URL}],
        'components':{'securitySchemes':{'local':{'type':'http','scheme':'bearer'}}},
        'paths':{
        '/upload':{'post':operation('uploadImage','200',{'multipart/form-data':{'schema':upload}})},
        '/jobs':{'post':operation('createJob','202',{'application/json':{'schema':Job.model_json_schema()}})},
        '/jobs/{id}':{'get':operation('getJob',args=['id'])},
        '/jobs/{id}/{kind}':{'get':operation('downloadResult',args=['id','kind'])}}}
    if CAD_ONLY:
        schema_doc['paths'].pop('/jobs')
        schema_doc['paths'].pop('/jobs/{id}')
        schema_doc['paths'].pop('/jobs/{id}/{kind}')
        for name in ("status", "turn"):
            schema_doc["paths"]["/ai/" + name] = {"post": operation("assistant_" + name,
                body={"application/json": {"schema": {"type": "object"}}})}
        schema_doc["paths"]["/ai/files/{session}/{handle}"] = {"get": operation("assistant_file", args=["session", "handle"])}
    return JSONResponse(schema_doc)


# ---------------------------------------------------------------------------
# ASGI app
# ---------------------------------------------------------------------------
# Routes are loopback-only. TrustedHostMiddleware rejects Host headers other
# than 127.0.0.1 and localhost so a DNS-rebinding page cannot talk to the
# token-bearing UI. uvicorn binds 127.0.0.1 explicitly in __main__.
async def plate_request(request):
    if not secrets.compare_digest(request.headers.get('authorization','').encode(), ('Bearer '+TOKEN).encode()):
        return JSONResponse({'error':'Invalid local token'}, 401)
    import plate_tools
    return await plate_tools.web(request)


app = Starlette(routes=[Route('/plate/{action}', plate_request, methods=['POST']),
    Route('/',home), Route('/roxy/{name}',kit_file), Route('/viewer.js',viewer_script), Route('/sheet.js',sheet_script), Route('/openapi.json',schema),
    Route('/health.js', lambda _: FileResponse(ROOT / 'pod/health.js', media_type='text/javascript')),
    Route('/health.css', lambda _: FileResponse(ROOT / 'pod/health.css', media_type='text/css')),
    Route('/ai/status',assistant,methods=['POST']), Route('/ai/turn',assistant,methods=['POST']),
    Route('/ai/files/{session}/{handle}',artifact),
    Route('/upload',submit,methods=['POST']), Route('/jobs',submit,methods=['POST']),
    Route('/jobs/{id}',lookup), Route('/jobs/{id}/{kind}',lookup)])
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1','localhost'])
if __name__ == '__main__':
    import uvicorn
    print('Local session token', TOKEN, flush=True)
    uvicorn.run(app, host='127.0.0.1', port=PORT)
