"""Rigid-pose screening, in millimetres except the PyBullet gravity scene (SI)."""
import itertools

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from trimesh.transformations import transform_points


def balance(p, parts, masses, transforms):
    """Locked joints. Convex envelope for ground contact, actual volume-weighted COM."""
    centers = np.array([transform_points([mesh.center_mass], transforms[name])[0] for name, mesh in parts.items()])
    center = np.average(centers, axis=0, weights=[masses[k] for k in parts])
    vertices = np.vstack([transform_points(mesh.vertices, transforms[name]) for name, mesh in parts.items()])
    floor = vertices[:, 2].min()
    feet = vertices[vertices[:, 2] <= floor + 0.01, :2]
    try:
        planes = ConvexHull(feet).equations
        margin = float(-(planes[:, :2] @ center[:2] + planes[:, 2]).max())
    except QhullError:
        margin = None
    client = p.connect(p.DIRECT)
    try:
        p.setGravity(0, 0, -9.81, physicsClientId=client)
        p.setTimeStep(1/480, physicsClientId=client)
        ground = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=client)
        p.createMultiBody(0, ground, physicsClientId=client)
        hull = ConvexHull(vertices)
        shape = p.createCollisionShape(p.GEOM_MESH, vertices=((vertices[hull.vertices]-center)/1000).tolist(),
                                       physicsClientId=client)
        body = p.createMultiBody(sum(masses.values())/1000, shape,
                                 basePosition=[0, 0, (center[2]-floor)/1000+0.001], physicsClientId=client)
        for _ in range(480):
            p.stepSimulation(physicsClientId=client)
        _, q = p.getBasePositionAndOrientation(body, physicsClientId=client)
        tilt = np.degrees(np.arccos(np.clip(p.getMatrixFromQuaternion(q)[8], -1, 1)))
    finally:
        p.disconnect(physicsClientId=client)
    return dict(center_mm=center.round(3).tolist(), margin_mm=None if margin is None else round(margin, 3),
                tilt_after_1s_deg=round(float(tilt), 2), review=bool(margin is None or margin <= 0 or tilt > 5))


def evaluate(p, parts, solids, rows, density, capacity, transform, descendants, children):
    """Evaluate forward kinematics in an acyclic assembly, then gravity and self intersections."""
    if not parts or not rows or any(not r["samples"] for r in rows) or any(not m.is_volume for m in parts.values()):
        return {"available": False, "reason": "Requires a full build of closed, mated bodies."}
    masses = {k: float(m.volume)*density/1000 for k, m in parts.items()}
    result = {"available": True, "density_g_cm3": density, "mass_g": round(sum(masses.values()), 3),
              "holding_capacity_nmm": capacity, "poses": [], "collisions": []}
    ordered = sorted(rows, key=lambda r: -len(descendants(children, r["child"])))
    for row in rows:
        row["peak_torque_nmm"] = 0.
    for label, scale in (("rest", 0), ("partial", .5), ("combined", 1)):
        frames = {k: np.eye(4) for k in parts}
        angles = {}
        for row in ordered:
            axis = row["motion_axis"]
            pivot = row["pivot_mm"]
            frame = frames[row["parent"]]
            pose = row["combined_pose"]
            action = (pose[0], pose[1]*scale, pose[2]*scale if pose[0] == "slide" else pose[2])
            local = transform(pivot, axis, action)
            if row["placement"].get("hinge_axis"):
                local = local @ transform(pivot, row["placement"]["hinge_axis"], ("hinge", 40*scale, None))
            for child in descendants(children, row["child"]):
                frames[child] = frame @ local
            angles[f"{row['id']}/{row['side']}"] = list(action)
        for row in rows:
            origin = transform_points([row["pivot_mm"]], frames[row["parent"]])[0]
            torque = np.zeros(3)
            for name in descendants(children, row["child"]):
                arm = transform_points([parts[name].center_mass], frames[name])[0]-origin
                torque += np.cross(arm, [0, 0, -9.81*masses[name]/1000])
            # Total bending moment is conservative for a single constrained axis.
            value = round(float(np.linalg.norm(torque)), 4)
            row["peak_torque_nmm"] = max(value, row["peak_torque_nmm"])
            if capacity and value > capacity and "holding_torque" not in row["issues"]:
                row["issues"].append("holding_torque")
                row["ok"] = False
        placed = {k: s.transform(frames[k][:3].tolist()) for k, s in solids.items()}
        bounds = {k: np.asarray(s.bounding_box()).reshape(2, 3) for k, s in placed.items()}
        for a, b in itertools.combinations(sorted(placed), 2):
            if np.any(np.minimum(bounds[a][1], bounds[b][1]) <= np.maximum(bounds[a][0], bounds[b][0])):
                continue
            if (placed[a] ^ placed[b]).volume() > 1e-6:
                result["collisions"].append({"pose": label, "parts": [a, b]})
        result["poses"].append(dict(pose=label, motions=angles, **balance(p, parts, masses, frames)))
    return result
