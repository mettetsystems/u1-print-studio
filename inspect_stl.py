"""Inspect and adjust existing STL files. Mesh bytes are data, not code."""
# Role: CPU-side STL report and copy-on-write edits used by the studio upload
# path, pod/markup.py, pod/mcp_workspace.py (inspect_stl, adjust_stl,
# boolean_stl) and the skill instruction to inspect before editing. The
# original bytes are never overwritten: adjust_file and boolean_files refuse
# to write onto the source path. Units are assumed millimetres because STL
# itself is unitless. Coordinate frame is the file's own XYZ; sit_on_bed
# only shifts Z so the lowest vertex sits at 0.
from pathlib import Path

import numpy as np
import trimesh


def load_mesh(path):
    """Load one STL as a single Trimesh, merging coincident vertices.

    Inputs: path to a binary or ASCII STL.
    Outputs: trimesh.Trimesh with process=True (degenerate faces removed).
    Side effects: reads the file.
    Raises ValueError if there are no triangles or any vertex is non-finite.
    """
    mesh = trimesh.load(str(path), force="mesh", process=True)
    mesh.merge_vertices()
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError("STL has no usable triangles")
    return mesh


def component_count(mesh):
    """Count connected triangle shells.

    Prefers trimesh's body_count. If that property fails (open or unusual
    meshes), falls back to union-find over face_adjacency so two faces that
    share an edge belong to the same component.
    Inputs: a loaded mesh. Outputs: integer count, 0 if there are no faces.
    """
    try:
        return int(mesh.body_count)
    except Exception:
        parent = list(range(len(mesh.faces)))

        def find(index):
            # Path-compressing find for the union-find forest.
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
    """Build the JSON inspection report for one STL.

    Inputs: path. Outputs: dict with triangle/vertex counts, dimensions and
      bounds in assumed millimetres, watertight and winding flags, component
      count, and volume only when the mesh is watertight.
    Side effects: reads the file. Does not write.
    Coordinate frame: the STL's own XYZ. Volume is cubic millimetres.
    """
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
    """Accept a uniform scale or three axis scales, each in (0, 100].

    The upper cap of 100 is a safety bound against accidental huge rescales,
    not a printer limit. Negative or zero scales are rejected because they
    would invert or collapse the mesh.
    """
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
    """Require exactly three numeric values (rotation degrees or millimetres)."""
    items = [float(v) for v in values]
    if len(items) != 3:
        raise ValueError(f"{name} needs three numbers")
    return items


def adjust_file(path, out, scale=1.0, rotate_deg=(0, 0, 0), translate=(0, 0, 0), sit_on_bed=False):
    """Write a scaled, rotated and/or translated copy of an STL.

    Order of operations: scale, then Euler rotate (sxyz, degrees), then
    translate, then optional sit-on-bed (shift Z so min Z is 0).
    Inputs: source path, distinct output path, scale, rotate_deg, translate
      in millimetres, sit_on_bed flag.
    Outputs: inspect_file report of the written copy, with source and path
      rewritten to the two files involved.
    Side effects: creates parent directories and writes dest. Raises if dest
      resolves to the same file as the source.
    Coordinate frame: source XYZ; rotation is about the mesh origin, not the
      bounding-box centre.
    """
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
    """Union, subtract or intersect two closed STL solids and write a new file.

    Inputs: two STL paths, op in {union, difference, intersection}, dest path.
    Outputs: inspect_file report of the result, plus source list and operation.
    Side effects: writes dest. Requires both inputs watertight.
    Tries the Manifold engine first, then trimesh's fallback boolean. An empty
    result is an error rather than a silent empty STL.
    Coordinate frame: both meshes must already share a frame; this function
    does not align them.
    """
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
