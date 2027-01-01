"""Screen projected support volume for six up axes on newly generated parts."""
import json
import os
from pathlib import Path
import subprocess
import sys


AXES = ('+X', '-X', '+Y', '-Y', '+Z', '-Z')


def scores(mesh, gpu=False):
    # [triangle center, unit normal, area], millimetres. Ignore bed contact.
    centers = mesh.triangles_center
    area = mesh.area_faces
    normals = mesh.face_normals
    low, high = mesh.bounds
    if gpu:
        import torch
        centers, area, normals, low, high = [
            torch.tensor(a, device='cuda', dtype=torch.float32) for a in (centers, area, normals, low, high)]
    values = []
    for i in range(3):
        for sign in (1, -1):
            z = centers[:,i]-low[i] if sign == 1 else high[i]-centers[:,i]
            down = -sign*normals[:,i]
            values.append((area*down*z*(z>.01)*(down>.70710678)).sum())
    if gpu:
        values = torch.stack(values).cpu().tolist()
    return {axis: round(float(value), 2) for axis, value in zip(AXES, values)}


def screen(files, meshes, gpus):
    # A separate process releases the CUDA context when the batch ends.
    secondary = gpus.get('recon')
    python = Path(__file__).parent/'.venv/bin/python'
    if (secondary and secondary != gpus.get('parts') and python.is_file()
            and not os.getenv('CUDA_VISIBLE_DEVICES') and sum(len(m.faces) for m in meshes) >= 50000):
        try:
            output = subprocess.check_output([str(python), __file__, *map(str,files)], timeout=30,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=secondary['uuid']), stderr=subprocess.PIPE)
            return {'device': secondary['name'], 'projection_mm3': json.loads(output)}
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return {'device': 'cpu', 'projection_mm3': [scores(m) for m in meshes]}


if __name__ == '__main__':
    import trimesh
    print(json.dumps([scores(trimesh.load(path, force='mesh'), True) for path in sys.argv[1:]]))
