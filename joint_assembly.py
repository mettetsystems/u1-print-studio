"""Fit matched joint halves between the separate parts of an assembly."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

import joint_build as jb
from joint_build import M, cyl, place, to_mesh, to_solid, union

# Which mating piece belongs to the child part. Others stay loose hardware.
CHILD_PIECE = {"double_ball": 1, "ball_hinge": 2, "ball_chain": 2, "swivel_hinge": 1, "butterfly": 2,
               "double_hinge": 1, "drop_hip": 2, "universal": 1, "four_bar": 2}
# Moving joints get a little air around the seam so the parts can swing.
SWING = {"ball", "double_ball", "ball_hinge", "ball_chain", "hinge", "double_hinge", "disc_hinge", "swivel_hinge",
         "butterfly", "rocker", "ratchet", "drop_hip", "universal", "saddle", "four_bar"}


def upright(points):
    """Y-up to Z-up, matching the PartCrafter export."""
    p = np.asarray(points, float)
    return np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])


def _sample(path, n=8000, turn=False):
    data = Path(path).read_bytes()
    count = int.from_bytes(data[80:84], "little") if len(data) >= 84 else 0
    if count and 84 + 50 * count == len(data):
        rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), offset=84, count=count)
        tri = rec["v"].astype(float)
    else:
        tri = np.asarray(jb.load(path).triangles, float)
    flat = tri.reshape(-1, 3)
    lo, hi = flat.min(0), flat.max(0)
    rng = np.random.default_rng(0)
    if len(tri) > 200000:
        tri = tri[rng.choice(len(tri), 200000, replace=False)]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = tri[rng.choice(len(tri), n, p=area / area.sum())]
    u, v = rng.random((2, n, 1))
    flip = (u + v) > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = pick[:, 0] + u * (pick[:, 1] - pick[:, 0]) + v * (pick[:, 2] - pick[:, 0])
    bounds = np.array([lo, hi])
    if turn:
        pts, bounds = upright(pts), upright(bounds)
        bounds = np.array([bounds.min(0), bounds.max(0)])
    return pts, bounds, float(area.sum() / 2)


def _overlap(a, b):
    inter = np.clip(np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]), 0, None).prod()
    small = min(np.maximum(a[1] - a[0], 0.1).prod(), np.maximum(b[1] - b[0], 0.1).prod())
    return inter / small


def _pieces(mesh):
    """Spatially separate pieces inside one part, largest first. Returns (pieces, debris_only)."""
    comps = sorted(mesh.split(only_watertight=False), key=lambda c: -c.area)
    if len(comps) > 8 and comps[0].area < 0.15 * mesh.area:
        return [mesh], True
    groups = []
    for c in comps:
        if c.area < 0.12 * mesh.area:
            break
        home = next((g for g in groups if _overlap(g["b"], c.bounds) > 0.3), None)
        if home:
            home["m"].append(c)
            home["b"] = np.array([np.minimum(home["b"][0], c.bounds[0]), np.maximum(home["b"][1], c.bounds[1])])
        else:
            groups.append({"m": [c], "b": c.bounds.copy()})
    used = sum(len(g["m"]) for g in groups)
    for c in comps[used:]:
        if c.area < 0.01 * mesh.area:
            break
        home = max(groups, key=lambda g: _overlap(g["b"], c.bounds))
        if _overlap(home["b"], c.bounds) > 0.3:
            home["m"].append(c)
    return [trimesh.util.concatenate(g["m"]) for g in groups], False


def _mirrored(a, b, span):
    """Axis across which two pieces mirror each other, or None."""
    if min(a.area, b.area) / max(a.area, b.area) < 0.6:
        return None
    delta = np.abs(a.bounds.mean(0) - b.bounds.mean(0))
    axis = int(np.argmax(delta[:2]))
    others = [i for i in range(3) if i != axis]
    if delta[axis] > 0.05 * span and delta[others].max() < 0.08 * span and np.abs(a.extents - b.extents).max() < 0.12 * span:
        return axis
    return None


def prepare(parts, out_dir, prefix, turn=False):
    """Copy parts into the draft, keeping each PartCrafter part whole.

    Mirrored pairs stay one part; their two sides are recorded so one joint entry fits both.
    """
    loaded = []
    for part in parts:
        mesh = jb.load(part["path"])
        if turn:
            mesh.vertices = upright(mesh.vertices)
        loaded.append((part, mesh))
    span = float(np.ptp(np.vstack([m.bounds for _, m in loaded]), axis=0).max())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result, notes = [], []
    for part, mesh in loaded:
        pieces, debris = _pieces(mesh)
        clean = trimesh.util.concatenate(pieces)
        path = out_dir / f"{prefix}-{part['name']}.stl"
        clean.export(str(path))
        info = {"name": part["name"], "path": str(path), "pieces": len(pieces), "debris": debris}
        if len(pieces) == 2 and _mirrored(*pieces, span) is not None:
            axis = _mirrored(*pieces, span)
            pieces.sort(key=lambda m: m.bounds.mean(0)[axis])
            info["mirror"] = axis
            info["sides"] = []
            for i, m in enumerate(pieces):
                side = out_dir / f".{prefix}-{part['name']}-{i}.stl"
                m.export(str(side))
                info["sides"].append(str(side))
        elif debris:
            notes.append(f"{part['name']} is only loose fragments, so it has no joint")
        result.append(info)
    return result, notes


def split_part(path, out_dir, prefix, name):
    pieces, _ = _pieces(jb.load(path))
    if len(pieces) < 2:
        raise ValueError(f"{name} is one connected piece")
    pieces.sort(key=lambda m: tuple(-m.bounds.mean(0)[[2, 0]]))
    out = []
    for i, m in enumerate(pieces):
        dest = Path(out_dir) / f"{prefix}-{name}{chr(97 + i)}.stl"
        m.export(str(dest))
        out.append({"name": f"{name}{chr(97 + i)}", "path": str(dest)})
    return out


def survey_parts(infos):
    """Survey parts, measuring each side of a mirrored pair separately."""
    clouds = {}
    for info in infos:
        if info.get("debris"):
            continue
        for i, side in enumerate(info.get("sides") or [info["path"]]):
            clouds[f"{info['path']}#{i}"] = side
    found = survey(clouds) if clouds else {"parts": {}, "seams": []}
    for info in infos:
        own = [found["parts"][k] for k in clouds if k.rsplit("#", 1)[0] == info["path"]]
        if not own:
            own = [_describe(info["path"])]
        info["units"] = own
        info["lo"] = np.min([u["lo"] for u in own], axis=0).tolist()
        info["hi"] = np.max([u["hi"] for u in own], axis=0).tolist()
        for side in info.pop("sides", None) or []:
            Path(side).unlink(missing_ok=True)
    return {"parts": infos, "contacts": found["seams"]}


def _describe(path):
    pts, b, area = _sample(path, 2000)
    return {"lo": b[0].round(3).tolist(), "hi": b[1].round(3).tolist(), "centroid": pts.mean(0).round(3).tolist(), "area": round(area, 1)}


def survey(paths, turn=False):
    """Measure parts and find the seam between every pair."""
    clouds, info = {}, {}
    for key, path in paths.items():
        pts, b, area = _sample(path, turn=turn)
        clouds[key] = pts
        info[key] = {"lo": b[0].round(3).tolist(), "hi": b[1].round(3).tolist(),
                     "centroid": pts.mean(0).round(3).tolist(), "area": round(area, 1)}
    span = max(np.ptp(np.vstack(list(clouds.values())), axis=0))
    trees = {k: cKDTree(v) for k, v in clouds.items()}
    keys, seams = list(clouds), []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            dist, idx = trees[b].query(clouds[a])
            gap = float(dist.min())
            if gap > span * 0.25:
                seams.append({"a": a, "b": b, "gap": gap, "width": 0.0, "touch": 0.0,
                              "point": ((clouds[a][dist.argmin()] + clouds[b][idx[dist.argmin()]]) / 2).round(2).tolist(),
                              "axis": _unit(np.subtract(info[b]["centroid"], info[a]["centroid"])).round(3).tolist()})
                continue
            near = dist <= gap + max(1.0, span * 0.015)
            mid = (clouds[a][near] + clouds[b][idx[near]]) / 2
            center = np.median(mid, axis=0)
            # Keep the seam on real material when the contact patch is curved or split.
            if np.linalg.norm(mid - center, axis=1).min() > span * 0.02:
                center = mid[np.linalg.norm(mid - center, axis=1).argmin()]
            reach = max(span * 0.12, 6.0)
            la = clouds[a][np.linalg.norm(clouds[a] - center, axis=1) < reach]
            lb = clouds[b][np.linalg.norm(clouds[b] - center, axis=1) < reach]
            whole = _unit(np.subtract(info[b]["centroid"], info[a]["centroid"]))
            local = _unit(lb.mean(0) - la.mean(0)) if len(la) > 5 and len(lb) > 5 else whole
            axis = _unit(local + 0.6 * whole)
            rel = mid - center
            radial = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
            width = 2 * float(np.percentile(radial, 80))
            # Thickness of each side just behind the seam limits the joint size.
            for cloud, sign in ((clouds[a], -1), (clouds[b], 1)):
                r = cloud - center
                along = (r @ axis) * sign
                band = r[(along > 1) & (along < max(4.0, span * 0.05))]
                if len(band) > 10:
                    off = band - np.outer(band @ axis, axis)
                    off = off[np.linalg.norm(off, axis=1) < reach * 1.5]
                    if len(off) > 10:
                        ext = np.linalg.svd(off - off.mean(0), compute_uv=False) / np.sqrt(len(off))
                        width = min(width, 3.2 * float(ext[1])) if width > 0 else 3.2 * float(ext[1])
            seams.append({"a": a, "b": b, "gap": round(gap, 3), "width": round(width, 2),
                          "touch": round(float(near.mean()), 4), "point": center.round(2).tolist(),
                          "axis": axis.round(3).tolist()})
    return {"parts": info, "seams": seams}


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])


def part_solid(path, turn=False, target=60000):
    """Closed, simplified solid for one part, cached between drafts."""
    st = Path(path).stat()
    key = hashlib.sha1(f"v2:{Path(path).resolve()}:{st.st_size}:{st.st_mtime_ns}:{turn}:{target}".encode()).hexdigest()
    cache = Path(tempfile.gettempdir()) / "u1-joint-cache" / f"{key}.npz"
    if cache.is_file():
        d = np.load(cache)
        return M(jb.md.Mesh(d["v"], d["f"]))
    mesh = jb.load(path)
    if turn:
        mesh.vertices = upright(mesh.vertices)
    solid = to_solid(mesh)
    if solid is None:
        mesh.merge_vertices()
        trimesh.repair.fix_normals(mesh)
        trimesh.repair.fill_holes(mesh)
        solid = to_solid(mesh)
    if solid is None:
        return None
    pieces = solid.decompose()
    if len(pieces) > 1:
        # Drop specks left by reconstruction.
        biggest = max(p.volume() for p in pieces)
        keep = [p for p in pieces if p.volume() > biggest * 0.02]
        if len(keep) < len(pieces):
            solid = union(*keep)
    if solid.num_tri() > target:
        tol = float(max(mesh.extents)) / 1500
        simple = solid
        for _ in range(8):
            simple = solid.simplify(tol)
            if simple.num_tri() <= target:
                break
            tol *= 1.8
        solid = simple
    m = solid.to_mesh()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, v=np.asarray(m.vert_properties[:, :3], "float32"), f=np.asarray(m.tri_verts, "uint32"))
    return solid


def _grow(solid, c):
    """Cheap outward offset of a convex-ish piece for clearance."""
    shifts = [(c, 0, 0), (-c, 0, 0), (0, c, 0), (0, -c, 0), (0, 0, c), (0, 0, -c)]
    return union(solid, *[solid.translate(s) for s in shifts])


def _zrange(solid):
    b = solid.bounding_box()
    return b[2], b[5]


def fit_joint(parent, child, kind, point, axis, size, clearance=0.25):
    """Return (parent, child, loose_hardware) with the joint seated across the seam."""
    j = jb.build_joint(kind, size, clearance)
    mates = list(j["mates"])
    s = size / 10.0
    pieces = [p for p in [j["male"], *mates] if p is not None]
    top = max(_zrange(p)[1] for p in pieces)
    low = min([0.0] + [_zrange(p)[0] for p in mates])
    child_piece = mates.pop(CHILD_PIECE.get(kind, 0)) if mates else None
    # Center the working length of the joint on the seam.
    work_top = _zrange(child_piece)[0] + 0.45 * (_zrange(child_piece)[1] - _zrange(child_piece)[0]) if child_piece is not None else top * 0.6
    if kind in ("disc_hinge", "t_crotch", "c_clip", "living_hinge", "magnet"):
        work_top = {"disc_hinge": 9, "t_crotch": 4, "c_clip": 10, "living_hinge": 5, "magnet": 0}[kind] * s
    offset = -(max(low, -2 * s) + work_top) / 2 if kind != "magnet" else 0.0
    axis = _unit(axis)
    origin = np.asarray(point, float) + axis * offset
    put = lambda m: place(m, origin, axis)
    radius = size * 0.75

    # Open a pocket across the seam for the hardware.
    if kind in SWING:
        z0, z1 = 0.0, max(work_top * 0.8, 2 * s)
        pocket = put(cyl(radius, z0, z1))
        parent, child = parent - pocket, child - pocket
        # Solid bosses guarantee material on both sides of the pocket.
        parent = parent + put(cyl(size * 0.42, -3.5 * s, 0.0))
        child = child + put(cyl(size * 0.42, z1, z1 + 3.5 * s))
    else:
        parent = parent - put(cyl(radius, 0.0, top + 2 * s)) if kind != "magnet" else parent
        child = child - put(cyl(radius, -4 * s, clearance)) if kind != "magnet" else child
        parent = parent + put(cyl(size * 0.5, -3 * s, 0.0))
        child = child + put(cyl(size * 0.5, clearance, clearance + 3 * s))

    hardware = [p for p in [j["male"], *mates] if p is not None]
    if j["cut"] is not None:
        parent = parent - put(j["cut"])
    if j["male"] is not None:
        parent = parent + put(j["male"])
    if child_piece is not None:
        # Clear the child's material wherever the parent's hardware and loose links travel.
        blocker = union(*[_grow(p, clearance) for p in hardware]) if hardware else None
        if blocker is not None:
            child = child - put(blocker)
        if kind == "disc_hinge":
            child = child - put(cyl(radius, 0, 7 * s))
        child = child + put(child_piece)
        if kind in ("double_ball", "swivel_hinge"):
            parent = parent - put(_grow(mates[0], clearance))
        parent = parent - put(_grow(child_piece, clearance))
    elif kind == "living_hinge":
        child = child + put(j["male"])
    loose = [put(m) for m in mates]
    return _main(parent), _main(child), loose


def _main(solid):
    pieces = solid.decompose()
    if len(pieces) <= 1:
        return solid
    vols = [p.volume() for p in pieces]
    keep = [p for p, v in zip(pieces, vols) if v > max(vols) * 0.05]
    return keep[0] if len(keep) == 1 else union(*keep)


def assemble(plan, root, clearance=0.25, target=60000):
    """Build every part of the plan with its joints. Returns ({name: mesh}, {name: [hardware]}, notes)."""
    objs = {o["name"]: o for o in plan["objects"] if o.get("file")}
    solids, open_meshes, hardware, notes = {}, {}, {n: [] for n in objs}, []
    for n, o in objs.items():
        path = Path(root) / o["file"]
        solid = part_solid(path, target=target)
        if solid is None:
            open_meshes[n] = jb.load(path)
            notes.append(f"{n} is not a closed solid, so its joints were left off")
        else:
            solids[n] = solid
    for e in plan["joints"]:
        a, b = e["object"], e.get("child")
        if a not in solids or e["kind"] == "note":
            continue
        size = e.get("size_mm") or e.get("auto_mm") or jb.auto_size(objs[a]["size"])
        if e.get("contact_mm") and b in solids and e["kind"] == "joint":
            axis = e.get("axis") or jb.direction_vector(e["cardinal"], e["vertical"])
            for at, heading in [(e["contact_mm"], axis)] + [(m["contact_mm"], m["axis"]) for m in e.get("mirror") or []]:
                try:
                    pa, pb, loose = fit_joint(solids[a], solids[b], e["joint"], at, heading, size, clearance)
                    if pa.is_empty() or pb.is_empty():
                        raise ValueError("empty result")
                    solids[a], solids[b] = pa, pb
                    hardware[a] += [to_mesh(m) for m in loose]
                except Exception as exc:
                    notes.append(f"{e['name']}: could not fit this joint ({str(exc)[:80]})")
            continue
        mesh = to_mesh(solids[a])
        d = jb.direction_vector(e["cardinal"], e["vertical"])
        at = np.asarray(e["pin_mm"], float) if e.get("pin_mm") else jb.surface_anchor(mesh, e["cardinal"], e["vertical"])
        if e["kind"] == "object":
            solids[a] = solids[a] + place(jb.accessory(e.get("add", ""), size), at, d)
            continue
        j = jb.build_joint(e["joint"], size, clearance)
        if j["cut"] is not None:
            solids[a] = solids[a] - place(j["cut"], at, d)
        if j["male"] is not None:
            solids[a] = solids[a] + place(j["male"], at, d)
        hardware[a] += [to_mesh(place(m, at, d)) for m in j["mates"]]
    bodies = {n: to_mesh(s) for n, s in solids.items()}
    bodies.update(open_meshes)
    return bodies, hardware, notes


def write_assembly(plan, root, out_dir, prefix, only=""):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bodies, hardware, notes = assemble(plan, root)
    wanted = [only] if isinstance(only, str) and only else list(only or [])
    files, frames, whole = [], {}, []
    shared = {o["name"] for o in plan["objects"] if not o.get("separate")}
    for o in plan["objects"]:
        n = o["name"]
        if n not in bodies:
            continue
        group = [bodies[n]] + hardware.get(n, [])
        if n in shared:
            whole += group
        if wanted and n not in wanted:
            continue
        copies = [m.copy() for m in group]
        shift = jb.center_on_grid(copies)
        path = out_dir / f"{prefix}-{jb.slug(n)}.stl"
        trimesh.util.concatenate(copies).export(str(path))
        files.append(str(path))
        frames[str(path)] = {"object": n, "shift": [round(float(v), 3) for v in shift]}
    if not files:
        raise ValueError("No joints to build")
    if not wanted and len(shared) > 1:
        path = out_dir / f"{prefix}-assembly.stl"
        trimesh.util.concatenate(whole).export(str(path))
        files.insert(0, str(path))
        frames[str(path)] = {"object": "", "shift": [0, 0, 0]}
    return {"files": files, "notes": sorted(set(notes)), "frames": frames}
