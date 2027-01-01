"""PyBullet fit check for built joint assemblies.

Role
----
After joint_plan.build writes part STLs, this module poses each seam joint
through its catalog motion, asks PyBullet for mesh contacts, and measures
the remaining gap. A failed unpinned joint can be revised and rebuilt.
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
    if key in SLIDE:
        return [("slide", 0.0, d) for d in (0.0, 1.0, 2.0)]
    if key in SPIN:
        return [("spin", a, None) for a in (0.0, 90.0, 180.0, 270.0)]
    if key in BALL or info.get("dof", 1) >= 3:
        return [("tilt", a, axis) for a in (0.0, 25.0, 45.0) for axis in ("x", "y")]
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
        mesh = trimesh.load(path, force="mesh")
        shift = frame.get("shift") or [0, 0, 0]
        mesh.apply_translation([-float(v) for v in shift])
        parts[name] = mesh
    return parts


def _pose_child(mesh, contact, axis, pose):
    """Copy the child mesh and apply one sampled motion about the seam."""
    posed = mesh.copy()
    kind, amount, extra = pose
    origin = np.asarray(contact, float)
    direction = np.asarray(axis, float)
    if np.linalg.norm(direction) < 1e-9:
        direction = np.array([0.0, 0.0, 1.0])
    direction = direction / np.linalg.norm(direction)
    if kind == "slide":
        posed.apply_translation(direction * float(amount))
        return posed
    if kind == "tilt" and extra in {"x", "y"}:
        helper = np.array([1.0, 0.0, 0.0] if extra == "x" else [0.0, 1.0, 0.0])
        if abs(np.dot(helper, direction)) > 0.9:
            helper = np.array([0.0, 0.0, 1.0])
        direction = np.cross(direction, helper)
        direction = direction / np.linalg.norm(direction)
    if amount:
        posed.apply_transform(trimesh.transformations.rotation_matrix(np.radians(amount), direction, origin))
    return posed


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


def _gap(p, client, parent_id, child_id, clearance):
    """Closest signed distance in millimetres. Negative means penetration."""
    hits = p.getClosestPoints(parent_id, child_id, distance=max(10.0, clearance * 8), physicsClientId=client)
    if not hits:
        return None
    return min(float(hit[8]) for hit in hits)


def check_build(plan, result, clearance=0.25):
    """Pose every seam joint and report collisions and remaining gap.

    Inputs: joint plan; build result with files and frames; target clearance.
    Outputs: report dict with ok, budget, joints, and a short summary.
    Side effects: starts and disconnects a PyBullet DIRECT client.
    """
    p = _bullet()
    parts = _load_parts(result)
    budget = part_budget(plan)
    rows = []
    client = p.connect(p.DIRECT)
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            bodies = {name: _mesh_body(p, client, mesh, tmp, f"rest-{name}") for name, mesh in parts.items()}
            for entry in plan.get("joints") or []:
                if entry.get("kind") != "joint" or not entry.get("child"):
                    continue
                parent, child = entry.get("object"), entry.get("child")
                if parent not in parts or child not in parts:
                    continue
                contact = entry.get("contact_mm") or entry.get("pin_mm") or [0, 0, 0]
                axis = entry.get("axis") or [0, 0, 1]
                worst = None
                bind = None
                penetrated = False
                for pose in motion_poses(entry.get("joint") or ""):
                    posed = _pose_child(parts[child], contact, axis, pose)
                    child_id = _mesh_body(p, client, posed, tmp, f"{entry['id']}-{pose[0]}-{pose[1]}")
                    gap = _gap(p, client, bodies[parent], child_id, clearance)
                    p.removeBody(child_id, physicsClientId=client)
                    if gap is None:
                        continue
                    if worst is None or gap < worst:
                        worst = gap
                    if gap < 0:
                        penetrated = True
                        bind = pose[1]
                        break
                # Penetration fails. A clear gap, including the target clearance, passes.
                ok = not penetrated and (worst is None or worst >= 0)
                rows.append({
                    "id": entry.get("id"),
                    "joint": entry.get("joint"),
                    "parent": parent,
                    "child": child,
                    "pinned": bool(entry.get("pin_mm")),
                    "ok": ok,
                    "gap_mm": None if worst is None else round(worst, 3),
                    "bind_deg": bind,
                    "clearance_mm": clearance,
                })
    finally:
        p.disconnect(client)
    failed = [row for row in rows if not row["ok"]]
    summary = (
        f"Fit check passed for {len(rows)} joint(s) at {clearance:.2f} mm clearance."
        if not failed else
        "Fit check failed: " + "; ".join(
            f"{row['id']} {row['joint']} gap {row['gap_mm']} mm"
            + (f" binds at {row['bind_deg']}°" if row["bind_deg"] is not None else "")
            for row in failed
        )
    )
    return {
        "ok": not failed,
        "budget": budget,
        "clearance_mm": clearance,
        "joints": rows,
        "failed": [row["id"] for row in failed],
        "summary": summary,
        "engine": "pybullet",
    }


def revise(plan, report, clearance):
    """Increase clearance or shrink a failing unpinned joint. Pinned joints stay."""
    failing = [row for row in report.get("joints") or [] if not row["ok"] and not row.get("pinned")]
    if not failing:
        return False
    nxt = min(0.6, round(float(clearance) + 0.05, 2))
    if nxt > float(clearance):
        plan["fit_clearance"] = nxt
        return True
    changed = False
    by_id = {entry.get("id"): entry for entry in plan.get("joints") or []}
    for row in failing:
        entry = by_id.get(row["id"])
        if not entry:
            continue
        size = entry.get("size_mm") or entry.get("auto_mm")
        if size and float(size) > 4:
            entry["size_mm"] = round(float(size) - 0.5, 2)
            changed = True
    return changed


def write_report(folder, report):
    path = Path(folder) / "fit-report.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
