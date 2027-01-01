"""CPU print checks and multi-object 3MF export for a single packed binary STL."""
import asyncio
import io
import json
from pathlib import Path
import sys
import zipfile
from xml.sax.saxutils import quoteattr

import numpy as np
import trimesh


def walls(mesh, solid, point=None, radius=None):
    """Sample inward normal chords on finished faces. Missing hits are unknown."""
    if solid is None or not hasattr(solid, 'ray_cast'):
        return None
    centers = mesh.triangles_center
    ids = np.arange(len(centers))
    if point is not None:
        ids = ids[np.linalg.norm(centers-point, axis=1) <= radius]
    if not len(ids):
        return None
    weights = mesh.area_faces[ids].cumsum()
    sample = ids[np.searchsorted(weights, weights[-1]*(np.arange(256)+.5)/256)]
    widths = []
    for i in np.unique(sample):
        at, n = centers[i], mesh.face_normals[i]
        for hit in solid.ray_cast(at+.001*n, at-(mesh.scale+1)*n):
            width = float(np.dot(at-hit.position, n))
            if width > .0001 and np.dot(n, hit.normal) < -.1:
                widths.append(width)
                break
    return round(min(widths), 4) if widths else None


def inspect_part(mesh):
    from joint_build import to_solid
    warnings = []
    solid = to_solid(mesh) if mesh.is_volume else None
    if solid is None:
        warnings.append('Open or invalid solid')
    groups = trimesh.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces)), engine='scipy')
    heights = mesh.triangles[:, :, 2].min(axis=1)
    floating = sum(float(heights[group].min()) > .01 for group in groups)
    if len(groups) > 1:
        warnings.append('Disconnected shells')
    if floating:
        warnings.append('Floating shells')
    wall = walls(mesh, solid)
    if wall is None or wall < .8:
        warnings.append('Unknown wall thickness' if wall is None else 'Sampled wall below 0.8 mm')
    down = -mesh.face_normals[:, 2]
    z = mesh.triangles_center[:, 2]
    over = (down > np.sqrt(.5)) & (z > .01)
    projected = mesh.area_faces[over]*down[over]
    bridge = mesh.area_faces[(down > .995) & over].sum()
    if projected.sum() > .01:
        warnings.append('Check overhangs and possible bridges')
    return dict(shells=len(groups), floating=floating, wall_mm=wall,
                overhang_mm2=round(float(projected.sum()), 2), bridge_candidate_mm2=round(float(bridge), 2),
                support_g=round(float(projected @ z[over])*.15*1.24/1000, 3), warnings=warnings)


def unpack(raw, items):
    if not isinstance(items, list) or not 1 <= len(items) <= 300 or len(raw) < 84:
        raise ValueError('Expected a packed plate and 1–300 part records')
    count = int.from_bytes(raw[80:84], 'little')
    if count > 2600000 or len(raw) != 84+50*count:
        raise ValueError('Invalid binary STL length')
    faces = np.ndarray((count, 3, 3), '<f4', buffer=raw, offset=96, strides=(50, 12, 4))
    if not np.isfinite(faces).all() or np.abs(faces).max() > 10000:
        raise ValueError('Invalid plate coordinates')
    start = 0
    parts = []
    for item in items:
        n, slot = item['triangles'], item['slot']
        if type(n) is not int or not 0 < n <= count-start or type(slot) is not int or not 1 <= slot <= 4:
            raise ValueError('Invalid part length or filament slot')
        name = str(item['name'])
        if len(name) > 512 or any(ord(c) < 32 for c in name):
            raise ValueError('Invalid part name')
        mesh = trimesh.Trimesh(faces[start:start+n].reshape(-1, 3), np.arange(n*3).reshape(-1, 3))
        parts.append((name, slot, mesh))
        start += n
    if start != count:
        raise ValueError('Part manifest does not match plate')
    return parts


def validate(parts, tower=70, margin=11, gap=73):
    if not (0 <= tower <= 270 and 0 <= margin <= 135 and 0 <= gap <= 270):
        raise ValueError('Invalid plate dimensions')
    rows = []
    edge = max(11, margin)
    for i, (name, slot, mesh) in enumerate(parts):
        row = dict(name=name, slot=slot, **inspect_part(mesh))
        lo, hi = mesh.bounds
        if lo[:2].min() < edge-.001 or hi[:2].max() > 270-edge+.001 or lo[2] < -.001 or hi[2] > 270.001:
            row['warnings'].append('Outside print envelope')
        if tower and min(hi[:2]) > 270-edge-tower-8+.001:
            row['warnings'].append('Tower clearance')
        for j, (_, _, other) in enumerate(parts[:i]):
            a, b = other.bounds
            separation = np.maximum(lo[:2]-b[:2], a[:2]-hi[:2]).max()
            if separation < max(73, gap)-.001:
                for target in (row, rows[j]):
                    warning = 'Overlapping footprints' if separation < -.001 else 'Review toolhead clearance'
                    if warning not in target['warnings']:
                        target['warnings'].append(warning)
        rows.append(row)
    return dict(parts=rows, flagged=sum(bool(r['warnings']) for r in rows),
                note='Sampled walls, 45° projection, 15% support at 1.24 g/cm³. Verify slots, actual tool travel and supports in Orca.')


def project(parts):
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml', '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
        archive.writestr('_rels/.rels', '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
        with archive.open('3D/3dmodel.model', 'w') as stream:
            def emit(line):
                stream.write((line+'\n').encode())
            emit('<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><basematerials id="1">')
            for i, color in enumerate(('FFFFFF', '161616', 'FFD600', 'DA261E'), 1):
                emit(f'<base name="Slot {i}" displaycolor="#{color}"/>')
            emit('</basematerials>')
            multicolor = any(slot != 1 for _, slot, _ in parts)
            for i, (name, slot, mesh) in enumerate(parts, 2):
                code = ('4', '8', '0C', '1C')[slot-1]
                paint = f' paint_color="{code}"' if multicolor else ''
                emit(f'<object id="{i}" type="model" name={quoteattr(name)} pid="1" pindex="{slot-1}"><mesh><vertices>')
                for x, y, z in mesh.vertices:
                    emit(f'<vertex x="{x:.9g}" y="{y:.9g}" z="{z:.9g}"/>')
                emit('</vertices><triangles>')
                for a, b, c in mesh.faces:
                    emit(f'<triangle v1="{a}" v2="{b}" v3="{c}"{paint}/>')
                emit('</triangles></mesh></object>')
            emit('</resources><build>')
            for i in range(2, len(parts)+2):
                emit(f'<item objectid="{i}"/>')
            emit('</build></model>')
    return out.getvalue()


def repair(path):
    mesh = trimesh.load(path, force='mesh')
    mesh.update_faces(mesh.unique_faces() & mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fill_holes(mesh)
    mesh.fix_normals(multibody=True)
    report = inspect_part(mesh)
    dest = path.with_suffix('.repaired.stl')
    with dest.open('xb') as stream:
        stream.write(mesh.export(file_type='stl'))
    return dict(copy=str(dest), **report)


_lock = asyncio.Lock()


async def web(request):
    from starlette.responses import JSONResponse, Response
    action = request.path_params['action']
    if request.headers.get('x-u1-plate') != '1' or action not in ('validate', '3mf'):
        return Response('Invalid plate request', 400)
    if _lock.locked():
        return Response('Plate analysis busy', 429)
    async with _lock:
        try:
            async with request.form(max_files=1, max_fields=1) as form:
                raw = await form['stl'].read(130000085)
                info = json.loads(form['manifest'])
            parts = await asyncio.to_thread(unpack, raw, info['parts'])
            if action == '3mf':
                return Response(await asyncio.to_thread(project, parts), media_type='model/3mf')
            return JSONResponse(await asyncio.to_thread(validate, parts, info['tower'], info['margin'], info['gap']))
        except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
            return Response(f'Invalid plate: {exc}', 400)


if __name__ == '__main__':
    if sys.argv[1] == 'repair':
        print(json.dumps(repair(Path(sys.argv[2])), indent=2))
    else:
        folder = Path(sys.argv[1])
        for plate in json.loads((folder/'layout.json').read_text()):
            path = folder/Path(plate['file']).name
            parts = unpack(path.read_bytes(), plate['parts'])
            report = validate(parts)
            path.with_suffix('.validation.json').write_text(json.dumps(report, indent=2)+'\n')
            path.with_suffix('.3mf').write_bytes(project(parts))
            print(path.name, report['flagged'], 'parts flagged for review')
