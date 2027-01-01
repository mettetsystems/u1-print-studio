"""Commit viewer operations to immutable draft geometry in assembly millimetres."""
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.spatial.transform import Rotation

import joint_build as jb
import joint_catalog as jc


def vector(value):
    v = np.asarray(value, float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Expected three finite coordinates")
    return v


def unit(value):
    v = vector(value)
    if np.linalg.norm(v) < 1e-8:
        raise ValueError("A plane needs a nonzero normal")
    return v / np.linalg.norm(v)


def matrix(edit, pivot):
    move = vector(edit.get("move", [0]*3))
    scale = vector(edit.get("scale", [1]*3))
    if min(scale) < .01 or max(scale) > 100:
        raise ValueError("Scale must be between 0.01 and 100")
    rotation = Rotation.from_euler("xyz", vector(edit.get("degrees", [0]*3)), degrees=True).as_matrix()
    result = np.eye(4)
    result[:3, :3] = rotation @ np.diag(scale)
    result[:3, 3] = move + pivot - result[:3, :3] @ pivot
    return result, rotation


def reflection(edit):
    n = unit(edit.get("mirror_normal", [1, 0, 0]))
    origin = vector(edit.get("mirror_point", [0]*3))
    h = np.eye(4)
    h[:3, :3] -= 2*np.outer(n, n)
    h[:3, 3] = 2*n*np.dot(n, origin)
    return h


def point(m, p):
    return (m[:3, :3] @ vector(p) + m[:3, 3]).tolist()


def anchor(entry, site, mesh):
    pos = site.get("pin_mm") or site.get("contact_mm")
    if pos is None:
        pos = jb.surface_anchor(mesh, entry["cardinal"], entry["vertical"])
    return vector(pos)


def move_site(entry, site, mesh, m, rotation):
    pos = anchor(entry, site, mesh)
    axis = site.get("axis") or jc.direction_vector(entry["cardinal"], entry["vertical"])
    basis = rotation @ jb.frame(pos, axis, site.get("x_axis"))[:, :3]
    site["contact_mm" if entry.get("child") else "pin_mm"] = point(m, pos)
    site.update(axis=basis[:, 2].tolist(), x_axis=basis[:, 0].tolist(), adjusted=True)
    if site is entry:
        entry["cardinal"], entry["vertical"] = jc._heading(site["axis"])
    entry["source"] = "user"


def store_mesh(obj, mesh, root, folder):
    dest = folder / (uuid4().hex + ".stl")
    mesh.export(dest)
    obj.update(edited_mesh=True, file=str(dest.relative_to(root)), center=mesh.bounds.mean(0).tolist(), size=mesh.extents.tolist())


def split(plan, obj, mesh, spec, root, folder):
    """Partition sites as well as geometry. Never discard unmatched small shells."""
    name = obj["name"]
    if spec["op"] == "split":
        pieces = list(mesh.split(only_watertight=False))
        if len(pieces) > 64:
            raise ValueError("Too many loose fragments. Repair a copy before separating pieces.")
        if len(pieces) < 2:
            raise ValueError("Part is already connected. Use the cutting plane.")
        pieces.sort(key=lambda m: tuple(m.bounds.mean(0)))
        def side(p):
            return min(range(len(pieces)), key=lambda i: np.linalg.norm(p-np.clip(p, *pieces[i].bounds)))
    else:
        n, origin = unit(spec["normal"]), vector(spec["point"])
        solid = jb.to_solid(mesh)
        if solid is None or not mesh.is_volume:
            raise ValueError("Plane cuts require a closed solid. Repair a copy first.")
        halves = solid.split_by_plane(n, float(n @ origin))
        if any(h.is_empty() or h.volume() < 1e-5 for h in halves):
            raise ValueError("Move the plane through the interior of the part")
        pieces = [jb.to_mesh(h) for h in halves]
        if not all(m.is_volume for m in pieces):
            raise ValueError("Cut would leave an open shell")
        def side(p):
            return int(n @ (p-origin) < 0)
    children = []
    for i, piece in enumerate(pieces):
        label = f"{name} {i+1}"
        while any(o["name"] == label for o in plan["objects"]):
            label += "a"
        child = dict(name=label, id=uuid4().hex, part=uuid4().hex, group=obj["group"],
                     shape="mesh", paired=False, pieces=1)
        store_mesh(child, piece, root, folder)
        children.append(child)
    if len(children) == 2 and obj.get("paired") and spec["op"] == "split":
        for i, child in enumerate(children):
            child["partner"] = children[1-i]["id"]
    plan["objects"].remove(obj)
    plan["objects"].extend(children)
    for e in list(plan["joints"]):
        if name not in (e["object"], e.get("child")):
            continue
        key = "object" if e["object"] == name else "child"
        mirrors = e.pop("mirror", [])
        base = deepcopy(e)
        for i, site in enumerate([e, *mirrors]):
            p = anchor(base, site, mesh)
            if i:
                # A secondary site has its own heading and may have no roll override.
                base.pop("x_axis", None)
                row = {**base, **site, "id": f"j{jc.next_index(plan)}", "name": base["name"]+f" {i+1}"}
                row["cardinal"], row["vertical"] = jc._heading(row["axis"])
                plan["joints"].append(row)
            else:
                row = e
            row[key] = children[side(p)]["name"]
            if not row.get("child"):
                row["pin_mm"] = p.tolist()
    if spec.get("connector") and spec["op"] == "plane":
        e = jc.make_entry(jc.next_index(plan), name+" cut", children[1]["name"], spec["connector"],
                          *jc._heading(n), child=children[0]["name"], source="user")
        e.update(contact_mm=origin.tolist(), axis=n.tolist(), auto_mm=jb.auto_size(mesh.extents))
        plan["joints"].append(e)


def apply(job):
    plan, spec = job["plan"], job["edit"]
    root, folder = Path(job["root"]), Path(job["out"])
    op = spec["op"]
    objs = {o["id"]: o for o in plan["objects"] if o.get("file") and not o.get("separate")}
    def load(o):
        return jb.load(root / o["file"])
    if op == "joint_transform":
        e = next((j for j in plan["joints"] if j["id"] == spec["id"] and j["kind"] == "joint"), None)
        if e is None:
            raise ValueError("Select a draft joint")
        obj = next(o for o in objs.values() if o["name"] == e["object"])
        mesh = load(obj)
        sites = [e, *e.get("mirror", [])]
        index = int(spec.get("side", 0))
        if not 0 <= index < len(sites):
            raise ValueError("Unknown joint side")
        pivot = vector(spec.get("pivot", anchor(e, sites[index], mesh)))
        m, rotation = matrix(spec, pivot)
        if "size_mm" in spec and jc._size(spec["size_mm"]) is None:
            raise ValueError("Choose a size from 3 to 60 mm")
        if "scale" in spec:
            raise ValueError("Set joint diameter in millimetres")
        if spec.get("parent_id") and spec["parent_id"] not in objs:
            raise ValueError("Select an existing parent")
        if spec.get("parent_id"):
            parent = objs[spec["parent_id"]]["name"]
            if parent != e["object"]:
                seen = {e.get("child")}
                for _ in plan["objects"]:
                    seen.update(j["child"] for j in plan["joints"] if j.get("child") and j["object"] in seen)
                if parent in seen:
                    raise ValueError("This parent would create a cycle")
                e["object"] = parent
                e.pop("review", None)
        old_size = e.get("size_mm") or e.get("auto_mm")
        for i, current in enumerate(sites):
            if i != index and not spec.get("mirror"):
                if i and "size_mm" in spec:
                    current.setdefault("size_mm", old_size)
                continue
            h = reflection(spec) if i != index else np.eye(4)
            move_site(e, current, mesh, h @ m @ h, h[:3,:3] @ rotation @ h[:3,:3])
            if "size_mm" in spec:
                current["size_mm"] = jc._size(spec["size_mm"])
        return plan
    obj = objs.get(spec.get("id"))
    if obj is None:
        raise ValueError("Select a body in a parts draft")
    if op == "frame":
        from torso_frame import generate
        return generate(load(obj), spec, root, folder)
    targets = [(obj, np.eye(4))]
    if spec.get("mirror"):
        other = objs.get(spec.get("partner"))
        if not other or other == obj:
            raise ValueError("Separate paired bodies first and choose a different partner")
        targets.append((other, reflection(spec)))
        obj["partner"], other["partner"] = other["id"], obj["id"]
    m, rotation = matrix(spec, vector(spec.get("pivot", obj["center"])))
    moved = set()
    for target, h in targets:
        mesh = load(target)
        if op in ("plane", "split"):
            cut = dict(spec)
            if op == "plane":
                cut.update(point=point(h, spec["point"]), normal=h[:3,:3] @ unit(spec["normal"]))
            split(plan, target, mesh, cut, root, folder)
            continue
        if op != "transform":
            raise ValueError("Unknown geometry operation")
        transform = h @ m @ h
        for e in plan["joints"]:
            if target["name"] not in (e["object"], e.get("child")) or e["id"] in moved:
                continue
            for site in [e, *e.get("mirror", [])]:
                move_site(e, site, mesh, transform, h[:3,:3] @ rotation @ h[:3,:3])
            moved.add(e["id"])
        target.setdefault("original_file", target["file"])
        cumulative = transform @ np.array(target.get("transform", np.eye(4)))
        target["transform"] = cumulative.tolist()
        original = jb.load(root / target["original_file"])
        store_mesh(target, original.apply_transform(cumulative), root, folder)
    plan["frames"] = {}
    return plan
