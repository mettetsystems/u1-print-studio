"""Content-addressed seam results. Only numeric arrays and JSON are cached."""
import hashlib
import json
import os
import zipfile
from pathlib import Path
import tempfile

import numpy as np
import manifold3d as md

VERSION = hashlib.sha256(b''.join(Path(__file__).with_name(name).read_bytes() for name in
    ('joint_build.py', 'joint_assembly.py', 'joint_placement.py', 'joint_catalog.py', 'joint_cache.py'))).digest()


def fitted(build, parent, child, kind, point, direction, size, clearance, record, **options):
    # Inputs include earlier Booleans on *these* bodies. Unrelated chains can
    # reuse their meshes even when a different joint has changed.
    digest = hashlib.sha256(VERSION)
    digest.update(json.dumps([kind, point, direction, size, clearance, options]).encode())
    for solid in (parent, child):
        mesh = solid.to_mesh()
        digest.update(str(mesh.vert_properties.shape).encode())
        digest.update(mesh.vert_properties.tobytes())
        digest.update(mesh.tri_verts.tobytes())
    folder = Path(tempfile.gettempdir()) / f"u1-seams-{os.getuid()}"
    folder.mkdir(exist_ok=True, mode=0o700)
    path = folder / (digest.hexdigest() + '.npz')
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as data:
                bodies = [md.Manifold(md.Mesh(data[f'v{i}'], data[f'f{i}'])) for i in range(int(data['count']))]
                if all(not b.is_empty() for b in bodies) and len(bodies) >= 2:
                    record.update(json.loads(str(data['frame'])), cached=True)
                    return bodies[0], bodies[1], bodies[2:]
        except (ValueError, OSError, KeyError, EOFError, zipfile.BadZipFile):
            pass
    frame = {}
    a, b, hardware = build(parent, child, kind, point, direction, size, clearance, frame, **options)
    record.update(frame, cached=False)
    arrays = {}
    for i, body in enumerate([a, b, *hardware]):
        mesh = body.to_mesh()
        arrays[f'v{i}'], arrays[f'f{i}'] = mesh.vert_properties, mesh.tri_verts
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        np.savez(tmp, count=len(hardware)+2, frame=json.dumps(frame), **arrays)
    os.replace(tmp.name, path)
    try:
        prune(folder)
    except FileNotFoundError:
        pass  # A concurrent builder already pruned an entry.
    return a, b, hardware


def prune(folder):
    if len(list(folder.glob('*.npz'))) > 256:
        for old in sorted(folder.glob('*.npz'), key=lambda f: f.stat().st_mtime)[:32]:
            old.unlink(missing_ok=True)
