"""Inspect and adjust existing STL files. Mesh bytes are data, not code."""
from pathlib import Path

import numpy as np
import trimesh


def load_mesh(path):
    mesh = trimesh.load(str(path), force="mesh", process=True)
    mesh.merge_vertices()
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError("STL has no usable triangles")
    return mesh


def component_count(mesh):
    try:
        return int(mesh.body_count)
    except Exception:
        parent = list(range(len(mesh.faces)))

        def find(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for left, right in mesh.face_adjacency:
            a, b = find(int(left)), find(int(right))
            if a != b:
                parent[b] = a
        return len({find(i) for i in range(len(mesh.faces))}) if len(mesh.faces) else 0


def inspect_file(path):
    source = Path(path)
    mesh = load_mesh(source)
    extents = mesh.extents
    bounds = mesh.bounds
    volume = float(mesh.volume) if mesh.is_watertight else None
    return {
        "path": str(source),
        "units": "millimeters assumed; STL is unitless",
        "triangles": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        "dimensions_mm": [round(float(v), 3) for v in extents],
        "bounds_mm": {
            "min": [round(float(v), 3) for v in bounds[0]],
            "max": [round(float(v), 3) for v in bounds[1]],
        },
        "watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "components": component_count(mesh),
        "volume_mm3": None if volume is None else round(volume, 3),
        "review": "Confirm scale, orientation, walls and fit before printing. STL carries no color or units.",
    }


def _scale_vector(scale):
    if isinstance(scale, (int, float)):
        values = [float(scale)] * 3
    else:
        values = [float(v) for v in scale]
        if len(values) != 3:
            raise ValueError("Scale needs one number or three axis values")
    if any(v <= 0 or v > 100 for v in values):
        raise ValueError("Scale must be greater than 0 and at most 100")
    return values


def _triple(values, name):
    items = [float(v) for v in values]
    if len(items) != 3:
        raise ValueError(f"{name} needs three numbers")
    return items


def adjust_file(path, out, scale=1.0, rotate_deg=(0, 0, 0), translate=(0, 0, 0), sit_on_bed=False):
    source = Path(path)
    dest = Path(out)
    if dest.resolve() == source.resolve():
        raise ValueError("Write adjustments to a new file")
    mesh = load_mesh(source)
    mesh.apply_scale(_scale_vector(scale))
    rx, ry, rz = _triple(rotate_deg, "rotate_deg")
    if any(abs(v) > 0 for v in (rx, ry, rz)):
        mesh.apply_transform(trimesh.transformations.euler_matrix(
            np.radians(rx), np.radians(ry), np.radians(rz), axes="sxyz"
        ))
    mesh.apply_translation(_triple(translate, "translate"))
    if sit_on_bed:
        mesh.apply_translation([0, 0, -float(mesh.bounds[0][2])])
    dest.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(dest))
    report = inspect_file(dest)
    report["source"] = str(source)
    report["path"] = str(dest)
    return report


def boolean_files(left, right, op, out):
    if op not in {"union", "difference", "intersection"}:
        raise ValueError("Use union, difference or intersection")
    dest = Path(out)
    a = load_mesh(left)
    b = load_mesh(right)
    if not a.is_watertight or not b.is_watertight:
        raise ValueError("Boolean edits need closed STL solids")
    try:
        result = trimesh.boolean.boolean_manifold([a, b], operation=op)
    except Exception:
        result = getattr(a, op)(b)
    if result is None or result.is_empty:
        raise ValueError("Boolean produced an empty mesh")
    dest.parent.mkdir(parents=True, exist_ok=True)
    result.export(str(dest))
    report = inspect_file(dest)
    report["source"] = [str(left), str(right)]
    report["operation"] = op
    report["path"] = str(dest)
    return report


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(inspect_file(sys.argv[1]), indent=2))
