"""Prototype joint geometry, articulation draft previews and joint placement on STL objects."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import manifold3d as md
import trimesh

from joint_catalog import (BED_CENTER, JOINT_BY_ID, anchor_point, describe_placement,
                           direction_vector, resolve_joint)

M = md.Manifold
Q = 32


# ---------------------------------------------------------------- primitives (unit scale: size 10 mm)

def cyl(r, z0, z1, r2=None, x=0.0, y=0.0):
    return M.cylinder(z1 - z0, r, r if r2 is None else r2, Q).translate((x, y, z0))


def xcyl(r, x0, x1, y=0.0, z=0.0):
    return M.cylinder(x1 - x0, r, r, Q).rotate((0, 90, 0)).translate((x0, y, z))


def ycyl(r, y0, y1, x=0.0, z=0.0):
    return M.cylinder(y1 - y0, r, r, Q).rotate((-90, 0, 0)).translate((x, y0, z))


def ball(r, x=0.0, y=0.0, z=0.0):
    return M.sphere(r, Q).translate((x, y, z))


def box(x0, x1, y0, y1, z0, z1):
    return M.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def union(*parts):
    return M.batch_boolean(list(parts), md.OpType.Add)


def hull(*parts):
    return M.batch_hull(list(parts))


# Each builder returns dict(male=, cut=, mates=[...]) in a 10 mm unit frame.
# z=0 is the attachment surface and +z points out of the object.

def _socket(r, z, c, top=None, outer=None):
    outer = outer or r + 1.6
    top = top if top is not None else z + r + 2.5
    body = cyl(outer, z - r * 0.55, top)
    return body - ball(r + c, z=z) - cyl(r * 0.55, z - r - 2, z)


def _stud(r, z, neck=None):
    return union(cyl(neck or r * 0.5, -2, z), ball(r, z=z))


def _fork(gap, cheek, r, z, c, pin=1.2):
    a, b = gap / 2, gap / 2 + cheek
    side = lambda s: hull(box(min(s * a, s * b), max(s * a, s * b), -r, r, -2, z), xcyl(r, min(s * a, s * b), max(s * a, s * b), z=z))
    return union(side(1), side(-1), box(-b, b, -r, r, -2, 0.4)) - xcyl(pin + c * 0.4, -b - 1, b + 1, z=z)


def _tongue(gap, r, z, c, length=6, pin=1.2):
    h = gap / 2 - c
    return hull(xcyl(r, -h, h, z=z), box(-h, h, -r * 0.8, r * 0.8, z, z + length)) - xcyl(pin + c, -h - 1, h + 1, z=z)


def _pin(half, z, pin=1.2, c=0.25):
    return union(xcyl(pin, -half, half, z=z), xcyl(pin * 1.6, half + c, half + c + 0.8, z=z), xcyl(pin, half - 0.1, half + c + 0.1, z=z))


def _mushroom(r, z0, z1):
    return union(cyl(r, z0, z1 - 1.5), cyl(r * 1.3, z1 - 1.6, z1 - 0.8), cyl(r * 1.3, z1 - 0.8, z1, r * 0.9))


def _mushroom_cut(r, z0, z1, c):
    return union(cyl(r + c, z0 - 1, z1), cyl(r * 1.3 + c, z1 - 1.6 - c, z1 + c))


def _gear(r, teeth, x0, x1, z):
    pts = []
    for i in range(teeth * 2):
        a = math.pi * i / teeth
        rr = r if i % 2 == 0 else r * 0.82
        pts.append((rr * math.cos(a), rr * math.sin(a)))
    return md.CrossSection([pts]).extrude(x1 - x0).rotate((0, 90, 0)).translate((x0, 0, z))


def _thread(r, length, pitch, depth):
    n = 48
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        rr = r - depth * (0.5 + 0.5 * math.cos(a))
        pts.append((rr * math.cos(a), rr * math.sin(a)))
    turns = length / pitch
    return md.CrossSection([pts]).extrude(length, int(turns * 16), 360 * turns)


def build_unit(kind, c=0.25):
    k = kind
    if k == "ball":
        return dict(male=_stud(3.5, 4.5), mates=[_socket(3.5, 4.5, c)])
    if k == "double_ball":
        cut = union(ball(3 + c, z=-1.2), cyl(2.2, -1.2, 3))
        bar = union(ball(3, z=-1.2), ball(3, z=7.5), cyl(1.4, -1.2, 7.5))
        return dict(cut=cut, mates=[bar, _socket(3, 7.5, c)])
    if k == "ball_hinge":
        disc = union(xcyl(3.6, -1.6 + c, 1.6 - c, z=4.5), cyl(1.3, 4.5, 10.5), ball(2.8, z=11)) - xcyl(1.1 + c, -3, 3, z=4.5)
        return dict(male=_fork(3.2, 1.8, 3.6, 4.5, c, 1.1), mates=[disc, _pin(3.4, 4.5, 1.1, c), _socket(2.8, 11, c)])
    if k == "ball_chain":
        mates, z = [], 3.5
        for i in range(3):
            link = _socket(2.6, z, c, top=z + 4, outer=4)
            if i < 2:
                link = union(link, cyl(1.3, z + 3.5, z + 8), ball(2.6, z=z + 8))
            mates.append(link)
            z += 8
        return dict(male=_stud(2.6, 3.5), mates=mates)
    if k == "hinge":
        tongue = union(_tongue(3.6, 3.5, 4.5, c), box(-3.6, 3.6, -3, 3, 9.5, 13))
        return dict(male=_fork(3.6, 2, 3.5, 4.5, c), mates=[tongue, _pin(3.8, 4.5, c=c)])
    if k == "double_hinge":
        h = 1.8 - c
        link = hull(xcyl(3.2, -h, h, z=4), xcyl(3.2, -h, h, z=11)) - xcyl(1.2 + c, -3, 3, z=4) - xcyl(1.2 + c, -3, 3, z=11)
        upper = union(_fork(3.6, 2, 3.2, 4, c).mirror((0, 0, 1)).translate((0, 0, 15)), box(-3.8, 3.8, -3.2, 3.2, 16, 19))
        return dict(male=_fork(3.6, 2, 3.2, 4, c), mates=[link, upper, _pin(3.8, 4, c=c), _pin(3.8, 11, c=c)])
    if k == "disc_hinge":
        housing = cyl(5, -2, 6.5) - box(-1.6, 1.6, -6, 6, 0.5, 7) - xcyl(1.2 + c * 0.4, -6, 6, z=4.5)
        disc = union(xcyl(3.4, -1.6 + c, 1.6 - c, z=4.5), cyl(1.3, 4.5, 12)) - xcyl(1.2 + c, -3, 3, z=4.5)
        return dict(male=housing, mates=[disc, _pin(4.9, 4.5, c=c)])
    if k == "swivel_hinge":
        plug = union(_mushroom(2.2, -6, 0).mirror((0, 0, 1)).translate((0, 0, -5)), cyl(2.2, -1, 1.5),
                     _fork(3, 1.6, 3, 5, c, 1.1).trim_by_plane((0, 0, 1), 1), cyl(3.6, 0.6, 1.8))
        cut = _mushroom_cut(2.2, -6, 0, c).mirror((0, 0, 1)).translate((0, 0, -5))
        tongue = union(_tongue(3, 3, 5, c, 6, 1.1), cyl(3.2, 10, 13))
        return dict(cut=cut, mates=[plug, tongue, _pin(3.1, 5, 1.1, c)])
    if k == "butterfly":
        cut = union(box(-3 - c, 3 + c, -8, 3.5 + c, -7, 1), ycyl(1.3, -12, 8, z=-3))
        block = union(hull(ycyl(3.2, -3, 3, z=-3), box(-2.5, 2.5, -3, 3, -3, 3)), cyl(1.6, 2.5, 7), ball(3, z=7.5)) - ycyl(1.3 + c, -5, 5, z=-3)
        pin = ycyl(1.3, -11, 7, z=-3)
        return dict(cut=cut, mates=[block, pin, _socket(3, 7.5, c)])
    if k == "rocker":
        base = union(_fork(4, 2, 3.2, 4, c), box(-4, 4, -4, 4, -2, 0.8))
        h = 2 - c
        rocker = union(hull(xcyl(3, -h, h, z=4), box(-h, h, -4.5, 4.5, 8, 9)), box(-4.5, 4.5, -5.5, 5.5, 8.5, 11)) - xcyl(1.2 + c, -3, 3, z=4)
        return dict(male=base, mates=[rocker, _pin(4, 4, c=c)])
    if k == "ratchet":
        fork = union(_fork(3.6, 2, 4.2, 5, c), box(-1.2, 1.2, 3.9 + c * 0.5, 5.2, -2, 4.2), box(-1.2, 1.2, 0, 5.2, -2, 0.5))
        h = 1.8 - c
        wheel = union(_gear(3.9, 12, -h, h, 5), box(-h, h, -2, 2, 5, 11), box(-3.8, 3.8, -3, 3, 10.5, 14)) - xcyl(1.2 + c, -3, 3, z=5)
        return dict(male=fork, mates=[wheel, _pin(3.8, 5, c=c)])
    if k == "drop_hip":
        cut = union(box(-2.2 - c, 2.2 + c, -10, 3.5, -7, 1), xcyl(1.2, -8, 8, z=-3.5))
        arm = union(hull(xcyl(3, -2.2, 2.2, z=-3.5), box(-2.2, 2.2, -2, 2, -3.5, 4)), cyl(1.6, 3.5, 8), ball(3.2, z=8.5)) - xcyl(1.2 + c, -3, 3, z=-3.5)
        return dict(cut=cut, mates=[arm, xcyl(1.2, -7, 7, z=-3.5), _socket(3.2, 8.5, c)])
    if k == "swivel":
        male = union(cyl(5, -2, 0.6), _mushroom(2.5, 0.5, 6.5))
        mate = cyl(5, 0.6 + c, 9) - _mushroom_cut(2.5, 0.5, 6.5, c)
        return dict(male=male, mates=[mate])
    if k == "universal":
        lower = _fork(6, 1.8, 2.6, 6, c, 1.1)
        s = 3 - c
        spider = box(-s, s, -s, s, 6 - 2.4, 6 + 2.4) - xcyl(1.1 + c, -4, 4, z=6) - ycyl(1.1 + c, -4, 4, z=6)
        upper = union(_fork(6, 1.8, 2.6, 6, c, 1.1).mirror((0, 0, 1)).rotate((0, 0, 90)).translate((0, 0, 12)), box(-2.6, 2.6, -4.8, 4.8, 13, 15))
        return dict(male=lower, mates=[spider, upper, _pin(4.8, 6, 1.1, c)])
    if k == "saddle":
        lower = union(box(-4, 4, -4, 4, -2, 1), xcyl(4, -4, 4, z=1) - ycyl(5, -6, 6, z=8.5))
        lower = lower.trim_by_plane((0, 0, 1), -2)
        upper = (ycyl(5 - c, -4, 4, z=8.5) ^ box(-4, 4, -4, 4, 3, 9))
        upper = union(upper, box(-4, 4, -4, 4, 8, 11)) - (lower.translate((0, 0, c)))
        return dict(male=lower, mates=[upper])
    if k == "slider":
        sleeve = box(-4, 4, -4, 4, -2, 10) - box(-2 - c, 2 + c, -2.5 - c, 2.5 + c, 1, 11)
        rod = union(box(-2, 2, -2.5, 2.5, 3, 16), box(-3.5, 3.5, -3.5, 3.5, 16, 18))
        return dict(male=sleeve, mates=[rod])
    if k == "four_bar":
        base = union(box(-1.5, 1.5, -7, 7, -2, 3), xcyl(2.5, -1.5, 1.5, y=-5, z=3), xcyl(2.5, -1.5, 1.5, y=5, z=3))
        holes = union(xcyl(1 + c, -5, 5, y=-5, z=3), xcyl(1 + c, -5, 5, y=5, z=3))
        base = base - holes
        mates = []
        for y in (-5, 5):
            mates.append(hull(xcyl(2.2, 1.5 + c, 3 + c, y=y, z=3), xcyl(2.2, 1.5 + c, 3 + c, y=y, z=15)) - xcyl(1 + c, 0, 5, y=y, z=3) - xcyl(1 + c, 0, 5, y=y, z=15))
        top = union(box(-1.5, 1.5, -7, 7, 15, 18), xcyl(2.5, -1.5, 1.5, y=-5, z=15), xcyl(2.5, -1.5, 1.5, y=5, z=15)) - holes.translate((0, 0, 12))
        return dict(male=base, mates=mates + [top])
    if k == "screw":
        shaft = union(cyl(4.5, -2, 0.8), _thread(3.5, 10, 2.5, 1.0).translate((0, 0, 0.7)))
        nut = M.cylinder(6, 6, 6, 6).translate((0, 0, 3.2)) - _thread(3.5 + c, 10, 2.5, 1.0).translate((0, 0, 0.7))
        return dict(male=shaft, mates=[nut])
    if k == "wheel_axle":
        axle = union(cyl(3.5, -2, 0.8), _mushroom(2, 0.7, 9))
        wheel = (cyl(8, 0.8 + c, 7) - _mushroom_cut(2, 0.7, 9, c))
        return dict(male=axle, mates=[wheel])
    if k == "living_hinge":
        return dict(male=union(box(-4.5, 4.5, -1.5, 1.5, -2, 1), box(-4.5, 4.5, -0.3, 0.3, 0.9, 4.1), box(-4.5, 4.5, -1.5, 1.5, 4, 10)), mates=[])
    if k == "t_crotch":
        cut = union(box(-1.8 - c, 1.8 + c, -1.8 - c, 1.8 + c, -6, 1), xcyl(1.2, -6, 6, z=-4))
        bar = union(box(-1.8, 1.8, -1.8, 1.8, -5.5, 4), xcyl(2.2, -8, 8, z=4)) - xcyl(1.2, -3, 3, z=-4)
        return dict(cut=cut, mates=[bar])
    if k == "peg":
        d = lambda r, z0, z1: cyl(r, z0, z1) ^ box(-r - 1, r * 0.7 + (r - 2.5), -r - 1, r + 1, z0 - 1, z1 + 1)
        return dict(male=d(2.5, -2, 6), mates=[cyl(4.5, c, 8.5) - d(2.5 + c * 0.6, -1, 6 + c)])
    if k == "snap":
        stud = union(cyl(2.8, -2, 5), cyl(2.8, 5, 6, 3.5), cyl(3.5, 6, 8, 2.6)) - box(-0.8, 0.8, -5, 5, 1, 9)
        mate = cyl(5.5, c, 10) - cyl(2.8 + c, -1, 5) - cyl(3.5 + c, 4.8, 8 + c)
        return dict(male=stud, mates=[mate])
    if k == "c_clip":
        ring = xcyl(4.2, -3, 3, z=5) - xcyl(2.6 + c, -4, 4, z=5) - box(-4, 4, -2, 2, 5, 10)
        return dict(male=union(ring, box(-3, 3, -2, 2, -2, 1.8)), mates=[xcyl(2.6, -8, 8, z=5)])
    if k == "dovetail":
        def trap(g, z0):
            pts = [(-2.2 - g, z0), (2.2 + g, z0), (2.2 + g, 0), (3.6 + g, 4 + g), (-3.6 - g, 4 + g), (-2.2 - g, 0)]
            # cross-section in (x, z), extruded along y
            return md.CrossSection([pts]).extrude(10 + 2 * g).rotate((90, 0, 0)).translate((0, 5 + g, 0))
        return dict(male=trap(0, -2), mates=[box(-6, 6, -5, 5, c, 7) - trap(c, -1)])
    if k == "magnet":
        pocket = cyl(3.05 + c * 0.4, -2.1, 1)
        return dict(cut=pocket, mates=[cyl(5, c, 5) - cyl(3.05 + c * 0.4, 0, 2.1 + c)])
    raise ValueError(f"No geometry for joint {kind}")


def build_joint(kind, size=10.0, clearance=0.25):
    kind = resolve_joint(kind)
    size = float(size)
    if not 3 <= size <= 60:
        raise ValueError("Joint size must be between 3 and 60 mm")
    if not 0.05 <= clearance <= 0.8:
        raise ValueError("Clearance must be between 0.05 and 0.8 mm")
    s = size / 10.0
    unit = build_unit(kind, min(clearance / s, 0.6))
    sc = lambda m: m.scale((s, s, s)) if m is not None else None
    return {"male": sc(unit.get("male")), "cut": sc(unit.get("cut")), "mates": [sc(m) for m in unit.get("mates", [])]}


# ---------------------------------------------------------------- frames and meshes

def frame(origin, direction):
    z = np.asarray(direction, float)
    z /= np.linalg.norm(z)
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(ref, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z, np.asarray(origin, float)])


def place(solid, origin, direction):
    return solid.transform(frame(origin, direction).tolist())


def to_mesh(solid):
    mesh = solid.to_mesh()
    return trimesh.Trimesh(np.asarray(mesh.vert_properties[:, :3], float), np.asarray(mesh.tri_verts), process=False)


def to_solid(mesh):
    try:
        solid = M(md.Mesh(np.asarray(mesh.vertices, dtype="float32"), np.asarray(mesh.faces, dtype="uint32")))
    except Exception:
        return None
    return None if solid.is_empty() or solid.volume() <= 0 else solid


def load(path):
    mesh = trimesh.load(str(path), force="mesh")
    if mesh.is_empty:
        raise ValueError(f"{Path(path).name} has no triangles")
    return mesh


def vertices(path):
    """Read STL vertices quickly without building a full mesh."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], "little")
        if n and 84 + 50 * n == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84, count=n)
            return rec["v"].reshape(-1, 3).astype(float)
    return np.asarray(load(path).vertices, float)


def measure(path):
    v = vertices(path)
    return v.min(0).tolist(), v.max(0).tolist()


def surface_anchor(mesh, cardinal="", vertical=None):
    """Find where the placement ray meets the actual surface."""
    lo, hi = mesh.bounds
    d = np.asarray(direction_vector(cardinal, vertical), float)
    target = np.asarray(anchor_point(lo, hi, cardinal, vertical), float)
    v = np.asarray(mesh.vertices)
    if len(v) > 60000:
        v = v[:: len(v) // 60000 + 1]
    rel = v - target
    along = rel @ d
    radial = np.linalg.norm(rel - np.outer(along, d), axis=1)
    span = float(np.max(hi - lo))
    for frac in (0.04, 0.08, 0.15, 0.3):
        near = radial <= max(span * frac, 1.0)
        if near.sum() >= 3:
            return target + d * float(along[near].max())
    # Flat faces of simple solids have vertices only at corners.
    try:
        start = target + d * (span + 10)
        hits, _, _ = mesh.ray.intersects_location([start], [-d])
        if len(hits):
            return hits[np.argmax((hits - target) @ d)]
    except Exception:
        pass
    return target


def auto_size(extents):
    dims = sorted(float(v) for v in extents)
    return round(max(4.0, min(16.0, dims[1] * 0.75 if dims[0] < 4 else min(dims[0], dims[1]) * 0.9)), 1)


def accessory(name, size):
    """Simple stand-in shape for an added object, pointing along +z."""
    n, s = name.lower(), size
    if re.search(r"tail|tentacle|antenna|horn", n):
        return cyl(s * 0.35, -s * 0.2, s * 2.5, s * 0.08)
    if re.search(r"wing|fin|shield|panel|plate|cape", n):
        return hull(box(-s * 0.3, s * 0.3, -s * 0.1, s * 0.1, -s * 0.2, s * 0.2), box(-s, s, -s * 0.06, s * 0.06, s * 1.2, s * 2))
    if re.search(r"spike|blade|claw|sword|spear", n):
        return M.cylinder(s * 2.2, s * 0.4, 0.2, 4).translate((0, 0, -s * 0.2))
    if re.search(r"wheel|thruster|cannon|barrel|tube|jet", n):
        return cyl(s * 0.5, -s * 0.2, s * 1.2) - cyl(s * 0.3, s * 0.6, s * 1.3)
    if re.search(r"ball|orb|gem|eye|knob", n):
        return ball(s * 0.6, z=s * 0.4)
    return box(-s / 2, s / 2, -s / 2, s / 2, -s * 0.2, s)


def attach(mesh, entries, clearance=0.25, solid=None):
    """Attach entries to one mesh. Returns (body_mesh, [mate meshes], notes)."""
    solid = solid if solid is not None else to_solid(mesh)
    loose, mates, notes = [], [], []
    for e in entries:
        size = e.get("size_mm") or auto_size(mesh.extents)
        d = direction_vector(e.get("cardinal"), e.get("vertical"))
        origin = np.asarray(e["pin_mm"], float) if e.get("pin_mm") else surface_anchor(mesh, e.get("cardinal"), e.get("vertical"))
        if e.get("kind") == "object":
            part = {"male": accessory(e.get("add", ""), size), "cut": None, "mates": []}
        else:
            part = build_joint(e["joint"], size, clearance)
        put = lambda m: place(m, origin, d)
        if solid is not None:
            if part["cut"] is not None:
                solid = solid - put(part["cut"])
            if part["male"] is not None:
                solid = solid + put(part["male"])
        else:
            if part["male"] is not None:
                loose.append(to_mesh(put(part["male"])))
            if part["cut"] is not None:
                notes.append(f"{e.get('name', 'joint')}: the mesh is open, so its socket was not cut")
        mates += [to_mesh(put(m)) for m in part["mates"]]
    body = to_mesh(solid) if solid is not None else trimesh.util.concatenate([mesh] + loose)
    if solid is None and loose:
        notes.append("The mesh is open, so added geometry overlaps it without a Boolean union")
    return body, mates, notes


# ---------------------------------------------------------------- draft preview

def segment(o):
    w, l, h = o["size"]
    x, y, z = o["center"]
    if o["shape"] == "round":
        s = M.sphere(1, 24).scale((w / 2, l / 2, h / 2))
    elif o["shape"] == "limb":
        r = min(w, l, h) / 2
        if l >= w:
            s = hull(M.sphere(r, 16).translate((0, -l / 2 + r, 0)), M.sphere(r, 16).translate((0, l / 2 - r, 0)))
        else:
            s = hull(M.sphere(r, 16).translate((-w / 2 + r, 0, 0)), M.sphere(r, 16).translate((w / 2 - r, 0, 0)))
    else:
        b = min(w, l, h) * 0.18
        s = hull(M.cube((w - 2 * b, l, h - 2 * b), True), M.cube((w, l - 2 * b, h - 2 * b), True), M.cube((w - 2 * b, l - 2 * b, h), True))
    return s.translate((x, y, z))


def _glyph_mesh(kind, size, origin, d):
    j = build_joint(kind, max(3.0, min(60.0, size)))
    return [to_mesh(place(p, origin, d)) for p in [j["male"], *j["mates"]] if p is not None]


def _entry_mesh(e, size, at, d):
    if e["kind"] == "joint":
        return _glyph_mesh(e["joint"], size, at, d)
    return [to_mesh(place(accessory(e["add"], size), at, d))]


def template_bodies(plan):
    """Blockout bodies for a template draft, with gaps opened for the joint hardware."""
    objs = {o["name"]: o for o in plan["objects"] if not o.get("separate")}
    entries = [e for e in plan["joints"] if e["kind"] != "note" and e["object"] in objs]
    trim = {n: [np.array(o["center"]) - np.array(o["size"]) / 2, np.array(o["center"]) + np.array(o["size"]) / 2] for n, o in objs.items()}
    extra = {n: [] for n in objs}
    for e in entries:
        a, b = objs.get(e["object"]), objs.get(e.get("child"))
        if not b or e["kind"] != "joint" or e.get("pin_mm"):
            continue
        ca, cb = np.array(a["center"]), np.array(b["center"])
        delta = cb - ca
        axis = int(np.argmax(np.abs(delta[:2])))
        if abs(delta[axis]) < 1e-3:
            continue
        sign = 1 if delta[axis] > 0 else -1
        size = e.get("size_mm") or max(4.0, min(14.0, min(min(a["size"]), min(b["size"])) * 0.9))
        mid = (ca[axis] + sign * a["size"][axis] / 2 + cb[axis] - sign * b["size"][axis] / 2) / 2
        gap = size * 0.45
        for o, s in ((a, sign), (b, -sign)):
            lo, hi = trim[o["name"]]
            limit = o["size"][axis] * 0.3
            if s > 0:
                hi[axis] = max(min(hi[axis], mid - gap), o["center"][axis] + o["size"][axis] / 2 - limit)
            else:
                lo[axis] = min(max(lo[axis], mid + gap), o["center"][axis] - o["size"][axis] / 2 + limit)
        at = (ca + cb) / 2
        other = 1 - axis
        small = a if a["size"][other] < b["size"][other] else b
        at[other] = small["center"][other]
        at[2] = max(size * 0.5, min(ca[2], cb[2]))
        d = np.zeros(3)
        d[axis] = sign
        at[axis] = mid - sign * size * 0.55
        extra[a["name"]] += _glyph_mesh(e["joint"], size, at, d)
    bodies = {}
    for n, o in objs.items():
        lo, hi = trim[n]
        body = to_mesh(segment({**o, "center": ((lo + hi) / 2).tolist(), "size": (hi - lo).tolist()}))
        bodies[n] = body
        for e in entries:
            if e["object"] != n or (e.get("child") in objs and e["kind"] == "joint"):
                continue
            size = e.get("size_mm") or auto_size(o["size"])
            at = np.asarray(e["pin_mm"], float) if e.get("pin_mm") else surface_anchor(body, e["cardinal"], e["vertical"])
            extra[n] += _entry_mesh(e, size, at, direction_vector(e["cardinal"], e["vertical"]))
    return bodies, extra


def is_assembly(plan):
    return plan.get("mode") == "parts" and sum(1 for o in plan["objects"] if o.get("file") and not o.get("separate")) > 1


def render_draft(plan, root, out):
    """Write one preview STL in assembled coordinates and describe each part's triangle range."""
    # Objects pinned from unrelated files have their own coordinates, so keep them out of the shared preview.
    objs = [o for o in plan["objects"] if not o.get("separate")]
    notes = []
    if is_assembly(plan):
        import joint_assembly
        bodies, extra, notes = joint_assembly.assemble(plan, root, target=max(8000, 160000 // len(objs)))
    elif plan.get("mode") == "parts":
        bodies, extra = {}, {}
        for o in objs:
            mesh = load(Path(root) / o["file"])
            bodies[o["name"]], extra[o["name"]] = mesh, []
            for e in plan["joints"]:
                if e["object"] != o["name"] or e["kind"] == "note":
                    continue
                size = e.get("size_mm") or auto_size(o["size"])
                at = np.asarray(e["pin_mm"], float) if e.get("pin_mm") else surface_anchor(mesh, e["cardinal"], e["vertical"])
                extra[o["name"]] += _entry_mesh(e, size, at, direction_vector(e["cardinal"], e["vertical"]))
    else:
        bodies, extra = template_bodies(plan)
    meshes, scene, start = [], [], 0
    for o in objs:
        body = bodies[o["name"]]
        group = [body] + extra.get(o["name"], [])
        count = sum(len(m.faces) for m in group)
        scene.append({"name": o["name"], "group": o.get("group") or "Core", "start": start, "count": count,
                      "center": [round(float(v), 2) for v in body.bounds.mean(0)]})
        start += count
        meshes += group
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    trimesh.util.concatenate(meshes).export(str(out))
    return {"path": str(out), "scene": scene, "notes": notes}


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "-", str(text)).strip("-")[:40] or "object"


def center_on_grid(meshes):
    lo = np.min([m.bounds[0] for m in meshes], axis=0)
    hi = np.max([m.bounds[1] for m in meshes], axis=0)
    shift = [BED_CENTER[0] - (lo[0] + hi[0]) / 2, BED_CENTER[1] - (lo[1] + hi[1]) / 2, -lo[2]]
    for m in meshes:
        m.apply_translation(shift)
    return shift


def build_plan(plan, root, out_dir, prefix, only="", clearance=0.25):
    """Write each object with its joints attached, centered on the grid."""
    if is_assembly(plan):
        import joint_assembly
        return joint_assembly.write_assembly(plan, root, out_dir, prefix, only)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, notes, frames = [], [], {}
    for o in plan["objects"]:
        if only and o["name"] not in ([only] if isinstance(only, str) else only):
            continue
        entries = [e for e in plan["joints"] if e["object"] == o["name"] and e["kind"] != "note"]
        if not entries and not only:
            continue
        if o.get("file"):
            mesh, solid = load(Path(root) / o["file"]), None
        else:
            solid = segment(o)
            mesh = to_mesh(solid)
        body, mates, extra = attach(mesh, entries, clearance, solid)
        notes += extra
        group = [body] + mates
        shift = center_on_grid(group)
        path = out_dir / f"{prefix}-{slug(o['name'])}.stl"
        trimesh.util.concatenate(group).export(str(path))
        files.append(str(path))
        frames[str(path)] = {"object": o["name"], "shift": [round(float(v), 3) for v in shift]}
    if not files:
        raise ValueError("No joints to build")
    return {"files": files, "notes": sorted(set(notes)), "frames": frames}


def add_to_file(src, out, kind, cardinal="", vertical=None, size=None, clearance=0.25):
    mesh = load(src)
    entry = {"name": kind, "kind": "joint", "joint": resolve_joint(kind), "cardinal": cardinal, "vertical": vertical, "size_mm": size}
    body, mates, notes = attach(mesh, [entry], clearance)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    body.export(str(out))
    written = [str(out)]
    for i, m in enumerate(mates, 1):
        p = out.with_name(f"{out.stem}-mate{i}.stl")
        m.export(str(p))
        written.append(str(p))
    return {"path": str(out), "files": written, "joint": entry["joint"], "placement": describe_placement(cardinal, vertical),
            "size_mm": size or auto_size(mesh.extents), "notes": notes + ["Prototype geometry. Print a fit coupon first."]}


def export_coupon(kind, out, size=10.0, clearance=0.25):
    j = build_joint(kind, size, clearance)
    base = M.cube((size * 1.8, size * 1.8, size), True).translate((0, 0, -size / 2))
    if j["cut"] is not None:
        base = base - j["cut"]
    if j["male"] is not None:
        base = base + j["male"]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    trimesh.util.concatenate([to_mesh(p) for p in [base, *j["mates"]]]).export(str(out))
    return {"path": str(out), "joint": resolve_joint(kind), "name": JOINT_BY_ID[resolve_joint(kind)]["name"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job", help="JSON job file")
    job = json.loads(Path(ap.parse_args().job).read_text())
    try:
        op = job["op"]
        if op == "measure":
            res = {"bounds": {f: measure(Path(job["root"]) / f) for f in job["files"]}}
        elif op == "prepare":
            import joint_assembly
            parts = job["parts"]
            if job.get("split"):
                target = next(p for p in parts if p["name"] == job["split"])
                parts = [p for p in parts if p is not target] + joint_assembly.split_part(target["path"], job["out"], job["prefix"], target["name"])
            infos, notes = joint_assembly.prepare(parts, job["out"], job["prefix"], job.get("turn", False))
            res = {**joint_assembly.survey_parts(infos), "notes": notes}
        elif op == "render":
            res = render_draft(job["plan"], job["root"], job["out"])
        elif op == "build":
            res = build_plan(job["plan"], job["root"], job["out"], job["prefix"], job.get("only", ""))
        elif op == "coupon":
            res = export_coupon(job["joint"], job["out"], job.get("size") or 10.0)
        else:
            raise ValueError("unknown op")
    except Exception as exc:
        res = {"error": str(exc)[:500]}
    print(json.dumps(res))
