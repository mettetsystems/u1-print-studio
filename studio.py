"""Loopback-only job service. One GPU job at a time."""
import json
import os
import secrets
import subprocess
from concurrent.futures import ThreadPoolExecutor
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.applications import Starlette
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Route
from pipeline import ROOT, generate, source

PORT = int(os.getenv('U1_PORT', '47831'))
if not 1 <= PORT <= 65535:
    raise ValueError('U1_PORT must be between 1 and 65535')
BASE_URL = f'http://127.0.0.1:{PORT}'
CAD_ONLY = os.getenv("U1_CAD_ONLY") == "1"
TOKEN = secrets.token_urlsafe()
pool = ThreadPoolExecutor(max_workers=1)
jobs = {}
profiles = {
    'display': '2 walls, 10% adaptive cubic',
    'bending': '4 walls, 15% gyroid',
    'compression': '3 walls, 20% cubic',
    'changing': '4 walls, 20% gyroid',
}


class Job(BaseModel):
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


def run(key, spec):
    data = jobs[key]
    data['state'] = 'running'
    try:
        filename = spec.filename
        if spec.mode != 'image':
            python = ROOT / '.text/bin/python'
            if not python.exists():
                raise ValueError('Run make setup-text first')
            prompt = ('Single isolated 3D printable sculpture of ' + spec.prompt +
                      '. Full object in frame, three-quarter view, matte surface, thick joined '
                      'features, clear silhouette, plain white background, diffuse lighting, '
                      'no shadows, props, labels, lettering or borders.')
            filename = key + '.png'
            subprocess.run([python, ROOT/'reference.py', prompt, ROOT/'inputs'/filename], check=True)
            data.update(reference=f'/jobs/{key}/png', filename=filename, prompt=prompt)
        if spec.mode != 'reference':
            report = generate(filename, spec.longest_mm, spec.resolution)
            data.update(report=report, stl=f'/jobs/{key}/stl')
        data['state'] = 'done'
    except Exception as exc:
        data.update(state='failed', error=str(exc)[:600])


async def sheet_script(request):
    return FileResponse(ROOT/'sheet.js', media_type='text/javascript')


async def viewer_script(request):
    return FileResponse(ROOT/'viewer.js', media_type='text/javascript')


async def kit_file(request):
    name = request.path_params['name']
    path = ROOT / 'outputs' / 'roxy' / name
    if name not in {'assembled.stl', 'U1.stl', 'viewer.json', 'preview.png', 'rear.png', 'standing.png', 'standing.stl', 'U1-color.3mf', 'Roxy-Wide.zip', 'Roxy-Two.zip'} or not path.is_file():
        return JSONResponse({'error': 'Unknown kit file'}, 404)
    return FileResponse(path)


async def home(request):
    html = (ROOT/'index.html').read_text().replace('TOKEN_VALUE', TOKEN)
    if CAD_ONLY:
        html = html.replace('<form id="form">','<form id="form" hidden>').replace(
            '<section>', '<section style="grid-template-columns:1fr">').replace(
            'Design a printable object','Review CAD parts').replace('Ready to create','Open a CAD export')
    if (ROOT/'outputs/roxy/viewer.json').is_file():
        html = html.replace('id="roxy" hidden', 'id="roxy"')
    return HTMLResponse(html,
                        headers={'Cache-Control': 'no-store', 'X-Frame-Options': 'DENY'})


async def submit(request):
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


async def lookup(request):
    data = jobs.get(request.path_params['id'])
    kind = request.path_params.get('kind')
    if data and not kind:
        return JSONResponse(data.copy())
    if data and kind == 'stl' and 'stl' in data:
        return FileResponse(data['report']['file'], filename='preview.stl')
    if data and kind == 'png' and 'reference' in data:
        return FileResponse(source(data['filename']))
    return JSONResponse({'error':'Unknown job or file'},404)


def operation(name, status='200', body=None, args=()):
    op = dict(operationId=name, responses={status:{'description':'Success'}})
    if body:
        op.update(security=[{'local':[]}], requestBody={'required':True, 'content':body})
    if args:
        op['parameters'] = [dict(name=n, required=True, schema={'type':'string'}, **{'in':'path'}) for n in args]
    return op


async def schema(request):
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
        schema_doc['paths'] = {'/upload':schema_doc['paths']['/upload']}
    return JSONResponse(schema_doc)


app = Starlette(routes=[Route('/',home), Route('/roxy/{name}',kit_file), Route('/viewer.js',viewer_script), Route('/sheet.js',sheet_script), Route('/openapi.json',schema),
    Route('/upload',submit,methods=['POST']), Route('/jobs',submit,methods=['POST']),
    Route('/jobs/{id}',lookup), Route('/jobs/{id}/{kind}',lookup)])
app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1','localhost'])
if __name__ == '__main__':
    import uvicorn
    print('Local session token', TOKEN, flush=True)
    uvicorn.run(app, host='127.0.0.1', port=PORT)
