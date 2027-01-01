"""PyBullet fit check for built joint assemblies.

Role
----
After joint_plan.build writes part STLs, this module poses each seam joint
through its catalog motion, asks PyBullet for nearby bodies and measures
solid gaps with Manifold3D. Automatic sites can be revised and rebuilt.
The revision budget is the figure's current part count.

How it connects
---------------
pod/joint_plan.py calls check_build after each build and revise after a
failed report. joint_catalog supplies joint ids and degrees of freedom.
Clearance is millimetres. Reports land next to the build STLs.
"""
from __future__ import annotations

import json
from pathlib import Path
from collections import OrderedDict
from copy import deepcopy
import hashlib
import threading

import numpy as np
import trimesh

import joint_catalog as jc

# Hinge-like joints swing on one axis. Balls and saddles get a few tilt poses.
HINGE = {"hinge", "double_hinge", "disc_hinge", "butterfly", "rocker", "ratchet", "living_hinge"}
BALL = {"ball", "double_ball", "ball_hinge", "ball_chain", "drop_hip", "saddle", "universal", "t_crotch"}
SPIN = {"swivel", "swivel_hinge", "wheel_axle", "screw"}
SLIDE = {"slider", "dovetail"}


def part_budget(plan):
    """Revision limit: current shared parts, or every object on a template draft."""
    shared = [o for o in plan.get("objects") or [] if not o.get("separate")]
    return max(1, len(shared) or len(plan.get("objects") or []))


def _joint_info(kind):
    key = jc.resolve_joint(kind) if kind else ""
    return jc.JOINT_BY_ID.get(key) or {"id": key, "dof": 1, "group": ""}


def motion_poses(kind):
    """Sample poses for one catalog joint. Angles are degrees; slides are mm."""
    info = _joint_info(kind)
    key = info.get("id") or kind
    if info.get("dof", 1) == 0 or info.get("group") == "Fixed":
        return [("rest", 0.0, None)]
    if key == "living_hinge":
        return [("rest", 0., None)]
    if key in SLIDE:
        return [("slide", 0.0, d) for d in (0.0, 1.0, 2.0)]
    if key == "swivel_hinge":
        return [("spin", a, None) for a in (0., 90., 180., 270.)] + [
            ("hinge", a, None) for a in (20., 40., 60., 90.)]
    if key in SPIN:
        return [("spin", a, None) for a in (0.0, 90.0, 180.0, 270.0)]
    if key in BALL or info.get("dof", 1) >= 3:
        return [("tilt", a, axis) for a in (0., -25., 25., -45., 45.) for axis in ("x", "y") if a or axis == "x"]
    return [("hinge", a, None) for a in (0.0, 30.0, 60.0, 90.0, 120.0)]


def _load_parts(result):
    """Return {object: mesh} in the shared assembled frame."""
    frames = result.get("frames") or {}
    parts = {}
    for path in result.get("files") or []:
        frame = frames.get(path) or frames.get(str(path)) or {}
        name = frame.get("object") or ""
        if not name:
            continue
        source = result.get("body_files", {}).get(name, path)
        if not Path(source).is_file():
            continue
        mesh = trimesh.load(source, force="mesh")
        shift = frame.get("shift") or [0, 0, 0]
        mesh.apply_translation([-float(v) for v in shift])
        parts[name] = mesh
    return parts


def _pose_transform(contact, axis, pose):
    """Apply a common rigid motion to the whole child chain."""
    kind, amount, extra = pose
    origin = np.asarray(contact, float)
    direction = np.asarray(axis, float)
    direction = direction / np.linalg.norm(direction)
    if kind == "slide":
        return trimesh.transformations.translation_matrix(direction * float(extra))
    if kind == "tilt" and extra in {"x", "y"}:
        helper = np.array([1.0, 0.0, 0.0] if extra == "x" else [0.0, 1.0, 0.0])
        if abs(np.dot(helper, direction)) > 0.9:
            helper = np.array([0.0, 0.0, 1.0])
        direction = np.cross(direction, helper)
        direction = direction / np.linalg.norm(direction)
    if amount:
        return trimesh.transformations.rotation_matrix(np.radians(amount), direction, origin)
    return np.eye(4)


def _bullet():
    try:
        import pybullet as p
    except ImportError as exc:
        raise RuntimeError("Joint fit checks need PyBullet. Run make setup.") from exc
    return p


def _mesh_body(p, client, mesh, tmp, name):
    path = tmp / f"{name}.stl"
    mesh.export(str(path))
    shape = p.createCollisionShape(p.GEOM_MESH, fileName=str(path), physicsClientId=client)
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=shape, physicsClientId=client)


def _assembly_graph(plan, parts):
    """Map mirrored sites to individual rigid bodies without changing any exports."""
    pairs = {}
    unresolved = set()
    for obj in plan.get("objects", []):
        name = obj["name"]
        if not obj.get("paired") or name not in parts:
            continue
        pieces = parts[name].split(only_watertight=False, repair=False)
        if len(pieces) != 2 or not all(piece.is_volume for piece in pieces):
            unresolved.add(name)
            continue
        del parts[name]
        pairs[name] = [f"{name} [{i+1}]" for i in range(2)]
        parts.update(zip(pairs[name], pieces))

    def nearest(name, point):
        if name not in pairs or not _valid_frame(point, [0, 0, 1]):
            return name
        def distance(key):
            lo, hi = parts[key].bounds
            return np.linalg.norm(point-np.clip(point, lo, hi))
        a, b = pairs[name]
        if abs(distance(a)-distance(b)) < 1e-5:
            return name
        return min((a, b), key=distance)

    links = {}
    children = {}
    for entry in plan.get("joints", []):
        if entry.get("kind") != "joint":
            continue
        seen = set()
        for side, site in enumerate([entry, *entry.get("mirror", [])]):
            point = site.get("contact_mm")
            a, b = (nearest(entry.get(key), point) for key in ("object", "child"))
            if (a, b) in seen and (entry.get("object") in pairs or entry.get("child") in pairs):
                unresolved.add(b)
            seen.add((a, b))
            links[entry["id"], side] = a, b
            if b:
                children.setdefault(a, set()).add(b)
    return links, children, unresolved


def _descendants(children, child):
    moving, pending = set(), [child]
    while pending:
        node = pending.pop()
        if node not in moving:
            moving.add(node)
            pending.extend(children.get(node, ()))
    return moving


def _valid_frame(point, axis):
    try:
        values = np.asarray([point, axis], float)
        return values.shape == (2, 3) and np.isfinite(values).all() and np.linalg.norm(values[1]) > 1e-8
    except (ValueError, TypeError):
        return False


def _measure(p, client, bodies, solids, fixed, moving, transform, distance):
    """Use Bullet's convex envelopes for screening and original solids for close pairs."""
    hits = p.getClosestPoints(bodies[fixed], bodies[moving], distance=distance, physicsClientId=client)
    if not hits:
        return None
    a = solids[fixed]
    b = solids[moving].transform(transform[:3].tolist())
    gap = a.min_gap(b, distance)
    if gap >= distance:
        return None
    if gap < 1e-6 and (a ^ b).volume() > 1e-7:
        return "overlap"
    return gap


def _sample(row, entry, point, axis, moving, fixed, p, client, bodies, solids):
    parent, child = row["parent"], row["child"]
    limit = row["clearance_mm"]
    reach = max(10., limit*8)
    size = entry.get("size_mm") or entry.get("auto_mm") or 10
    worst = None
    problems = row["issues"]
    collisions = row["collisions"]
    poses = motion_poses(entry["joint"])
    row["combined_pose"] = poses[min(len(poses)-1, 1)]
    if entry["joint"] == "living_hinge":
        # One continuous web. Test anchors and relief instead of rigid-body bending.
        web = row["placement"]
        row["samples"] = 1
        row["flexure_review"] = "Check fatigue and flex angle with a printed coupon."
        if min(web.get("anchors_mm3") or [0]) <= 0:
            problems.append("web_detached")
        if web.get("blocked"):
            problems.append("web_blocked")
        return
    for index, pose in enumerate(poses):
        direction = row["placement"].get("hinge_axis", axis) if pose[0] == "hinge" else axis
        transform = _pose_transform(point, direction, pose)
        # PyBullet uses quaternion order XYZW, trimesh uses WXYZ.
        quat = np.roll(trimesh.transformations.quaternion_from_matrix(transform), -1)
        row["samples"] += 1
        for name in sorted(moving):
            p.resetBasePositionAndOrientation(bodies[name], transform[:3, 3], quat, physicsClientId=client)
            for other in sorted(fixed):
                pair = name == child and other == parent
                gap = _measure(p, client, bodies, solids, other, name, transform, reach if pair else 0.01)
                if gap == "overlap":
                    if pair:
                        problems.append("interference")
                        if row["bind_deg"] is None and pose[0] != "slide":
                            row["bind_deg"] = pose[1]
                    else:
                        problems.append("assembly_collision")
                    collisions.append({"moving": name, "fixed": other, "pose": list(pose)})
                elif pair:
                    if index == 0 and (gap is None or gap > max(2*limit, size*0.25)):
                        problems.append("detached_at_rest")
                    if gap is not None:
                        worst = gap if worst is None else min(gap, worst)
                        if gap < limit - 1e-5:
                            problems.append("below_clearance")
                    elif index:
                        problems.append("lost_proximity")
        # Report the first binding pose, including the other parts involved.
        if collisions:
            break
    for name in moving:
        p.resetBasePositionAndOrientation(bodies[name], [0, 0, 0], [0, 0, 0, 1], physicsClientId=client)
    if "interference" in problems:
        worst = 0.0
    row["gap_mm"] = None if worst is None else round(worst, 5)


_reports = OrderedDict()
_lock = threading.Lock()


def cached_check_build(plan, result, clearance, density, capacity):
    """Reuse identical analyses within this process, excluding build directory names."""
    placements = deepcopy(result.get('placements', {}))
    for sites in placements.values():
        for site in sites:
            site.pop('cached', None)
    key = hashlib.sha256(json.dumps([plan.get('objects'), plan['joints'], placements,
                                     clearance, density, capacity], sort_keys=True).encode())
    for path in result['files']:
        frame = result.get('frames', {}).get(path, {})
        if frame.get('object'):
            key.update(json.dumps(frame, sort_keys=True).encode())
            source = Path(result.get('body_files', {}).get(frame['object'], path))
            if not source.is_file():
                return check_build(plan, result, clearance, density, capacity)
            with source.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    key.update(block)
    digest = key.digest()
    with _lock:
        if digest in _reports:
            report = deepcopy(_reports[digest])
            for row in report['joints']:
                sites = result.get('placements', {}).get(row['id'], [])
                if row['side'] < len(sites):
                    row['placement'] = sites[row['side']]
            report['cached'] = True
            return report
    report = check_build(plan, result, clearance, density, capacity)
    with _lock:
        _reports[digest] = deepcopy(report)
        if len(_reports) > 24:
            _reports.popitem(last=False)
    return report


def check_build(plan, result, clearance=0.25, density=1.24, capacity=0):
    """Check every declared joint site. Missing information never counts as a pass."""
    import tempfile
    from joint_build import to_solid
    p = _bullet()
    parts = _load_parts(result)
    isolated = {o["name"] for o in plan.get("objects", []) if o.get("separate")}
    parts = {name: mesh for name, mesh in parts.items() if name not in isolated}
    expected = {o["name"] for o in plan.get("objects", []) if not o.get("separate")}
    missing = sorted(expected - parts.keys())
    links, children, unresolved = _assembly_graph(plan, parts)
    shared = set(parts)
    solids = {name: to_solid(parts[name]) for name in shared}
    invalid = sorted(name for name, solid in solids.items() if solid is None)
    rows = []
    client = p.connect(p.DIRECT)
    try:
        with tempfile.TemporaryDirectory() as folder:
            bodies = {name: _mesh_body(p, client, parts[name], Path(folder), str(i))
                      for i, name in enumerate(sorted(shared)) if name not in invalid}
            for entry in plan.get("joints", []):
                if entry.get("kind") != "joint":
                    continue
                records = result.get("placements", {}).get(entry["id"], [])
                for side, site in enumerate([entry, *entry.get("mirror", [])]):
                    parent, child = links[entry["id"], side]
                    record = records[side] if side < len(records) else {}
                    issues = list(record.get("issues", []))
                    point = record.get("pivot_mm", site.get("contact_mm") or site.get("pin_mm"))
                    axis = record.get("motion_axis", site.get("axis"))
                    row = {"id": entry["id"], "side": side, "joint": entry["joint"],
                           "parent": parent, "child": child, "placement": record,
                           "contact_mm": record.get("contact_mm", site.get("contact_mm")), "previous_contact_mm": site.get("previous_contact_mm"),
                           "size_mm": record.get("size_mm") or entry.get("size_mm") or entry.get("auto_mm"),
                           "built_clearance_mm": max(clearance, entry.get("fit_clearance", clearance)),
                           "pinned": bool(entry.get("pin_mm") or site.get("pin_mm")),
                           "pivot_mm": point, "motion_axis": axis, "issues": issues,
                           "clearance_mm": clearance, "gap_mm": None, "bind_deg": None,
                           "samples": 0, "collisions": []}
                    rows.append(row)
                    if not child:
                        issues.append("no_mating_part")
                    elif parent not in bodies or child not in bodies:
                        issues.append("missing_or_invalid_solid")
                    elif "placements" in result and not record:
                        issues.append("missing_placement")
                    elif not _valid_frame(point, axis):
                        issues.append("invalid_frame")
                    elif "build_failed" not in issues:
                        from plate_tools import walls
                        row["wall_mm"] = [walls(parts[k], solids[k], point, 1.5*(row["size_mm"] or 10))
                                          for k in (parent, child)]
                        row["wall_review"] = any(w is None or w < .8 for w in row["wall_mm"])
                        moving = _descendants(children, child)
                        if unresolved.intersection(moving | {parent}):
                            issues.append("ambiguous_pair")
                        elif parent in moving:
                            issues.append("cyclic_linkage")
                        elif not moving <= bodies.keys():
                            issues.append("incomplete_chain")
                        else:
                            # A small gap elsewhere on the same bodies cannot establish
                            # that the proposed bearing is near both finished parts.
                            distances = [float(trimesh.proximity.closest_point_naive(parts[name], [point])[1][0])
                                         for name in (parent, child)]
                            row["pivot_surface_mm"] = [round(d, 4) for d in distances]
                            if max(distances) > (row["size_mm"] or 10):
                                issues.append("remote_pivot")
                            _sample(row, entry, point, axis, moving, set(bodies)-moving,
                                    p, client, bodies, solids)
                    row["issues"] = sorted(set(issues))
                    row["ok"] = bool(row["samples"] and not issues)
    finally:
        p.disconnect(client)
    import assembly_physics
    physics = {"available": False, "reason": "Missing or invalid bodies."}
    if not missing and not invalid:
        physics = assembly_physics.evaluate(p, parts, solids, rows, density, capacity,
                                            _pose_transform, _descendants, children)
    failed = [r for r in rows if not r["ok"]]
    tested = sum(bool(r["samples"]) for r in rows)
    ok = bool(tested and not failed and not missing and not invalid and not physics.get("collisions"))
    details = [f"{r['id']} side {r['side']+1}: {', '.join(r['issues'])}" for r in failed]
    if physics.get("collisions"):
        details.append("Assembly interference in " + ", ".join(sorted({c["pose"] for c in physics["collisions"]})))
    if missing:
        details.append("missing parts: " + ", ".join(missing))
    if invalid:
        details.append("invalid solids: " + ", ".join(invalid))
    status = "passed" if ok else "failed"
    if not tested or tested < len(rows) or missing or invalid:
        status = "incomplete"
    summary = f"Fit check {status}. Sampled {tested}/{len(rows)} sites at {clearance:.2f} mm requested clearance."
    if details:
        summary += " " + ". ".join(details).replace("_", " ")
    return {"ok": ok, "status": status, "tested": tested, "missing": missing, "invalid": invalid,
            "budget": part_budget(plan), "clearance_mm": clearance, "joints": rows,
            "failed": list(dict.fromkeys(r["id"] for r in failed)), "summary": summary,
            "engine": "pybullet", "geometry": "manifold3d", "physics": physics}


def revise(plan, report, clearance):
    """Apply bounded corrections only to the failed automatic sites."""
    if report.get("missing") or report.get("invalid"):
        return False
    by_id = {e["id"]: e for e in plan.get("joints", [])}
    changed = False
    resized = set()
    for row in report.get("joints", []):
        entry = by_id.get(row["id"])
        if (row.get("ok") or row.get("pinned") or not entry or entry.get("pin_mm")
                or entry.get("source", "draft") != "draft"):
            continue
        site = [entry, *entry.get("mirror", [])][row.get("side", 0)]
        if site.get("pin_mm"):
            continue
        suggestion = row.get("placement", {}).get("suggested_mm")
        if suggestion and not site.get("adjusted"):
            site["previous_contact_mm"] = site["contact_mm"]
            site["contact_mm"] = suggestion
            site["adjusted"] = True
            changed = True
            continue
        issues = set(row.get("issues", ["below_clearance"]))
        if entry["id"] in resized or any(m.get("pin_mm") for m in entry.get("mirror", [])):
            continue
        if not issues <= {"thin_stock", "missing_rim_stock", "below_clearance", "interference"}:
            continue
        resized.add(entry["id"])
        current = max(clearance, entry.get("fit_clearance", clearance))
        if current < 0.6 and not issues.intersection({"thin_stock", "missing_rim_stock"}):
            entry["fit_clearance"] = min(0.6, round(current+0.05, 3))
            changed = True
        else:
            size = entry.get("size_mm") or entry.get("auto_mm")
            if size and size > 4:
                entry["size_mm"] = max(4, round(size-0.5, 2))
                changed = True
    return changed


def write_report(folder, report):
    path = Path(folder) / "fit-report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
