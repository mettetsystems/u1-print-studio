"""Probe original solids at a proposed seam before bosses and pockets alter them."""
import numpy as np

from joint_build import frame


def _surface(solid, point, direction, reach):
    # A ray starts outside the entire solid. Pair entry and exit crossings
    # to measure the thickness of the nearest layer facing the other part.
    bounds = np.asarray(solid.bounding_box()).reshape(2, 3)
    length = np.linalg.norm(np.maximum(abs(bounds[0]-point), abs(bounds[1]-point))) + 1
    hits = solid.ray_cast(point-direction*length, point+direction*length)
    start = None
    layers = []
    for hit in hits:
        distance = float(np.dot(hit.position-point, direction))
        cosine = float(np.dot(hit.normal, direction))
        if cosine < -1e-6:
            start = distance
        elif cosine > 1e-6 and start is not None:
            if abs(distance) <= reach:
                layers.append((distance, distance-start, cosine))
            start = None
    return min(layers, key=lambda layer: abs(layer[0]), default=None)


def inspect(parent, child, point, axis, size, clearance, suggest=False, flexure=False):
    """Measure opposing surfaces and axial stock at the center and eight rim points."""
    point, axis = np.asarray(point, float), np.asarray(axis, float)
    if (point.shape != (3,) or axis.shape != (3,) or not np.isfinite([point, axis]).all()
            or np.linalg.norm(axis) < 1e-8):
        return {"issues": ["invalid_frame"]}
    if not hasattr(parent, "ray_cast"):
        return {"issues": ["ray_cast_unavailable"]}
    x, y, z = frame(point, axis)[:, :3].T
    rim = [np.cos(t)*x + np.sin(t)*y for t in np.arange(8)*np.pi/4]
    # A living hinge anchors into a long, narrow pad, not a round boss.
    footprint = [d*.42 for d in rim]
    if flexure:
        footprint = [i*x*.42 + j*y*.14 for i in (-1,0,1) for j in (-1,0,1) if i or j]
    depth = max(1.0, 0.2*size)
    reach = 0.5*size

    def probe(at):
        issues = []
        samples = []
        for p in [at] + [at + d*size for d in footprint]:
            a = _surface(parent, p, z, reach)
            b = _surface(child, p, -z, reach)
            if a is None or b is None:
                if not samples:
                    return {"issues": ["off_seam"]}
                issues.append("missing_rim_stock")
                continue
            samples.append((a, b))
        a, b = samples[0]
        gap = -a[0]-b[0]
        offset = (a[0]-b[0])/2
        if abs(offset) > max(clearance, 0.1*size):
            issues.append("off_center")
        if abs(gap) > max(2*clearance, 0.25*size):
            issues.append("seam_mismatch")
        if min(a[2], b[2]) < 0.5:
            issues.append("oblique_axis")
        stock = [min(pair[i][1] for pair in samples) for i in (0, 1)]
        if min(stock) < depth:
            issues.append("thin_stock")
        return {"issues": sorted(set(issues)), "stock_mm": [round(v, 3) for v in stock],
                "required_stock_mm": depth, "surface_gap_mm": round(gap, 3),
                "offset_mm": round(offset, 3), "axis_cosines": [round(a[2], 3), round(b[2], 3)],
                "samples": len(samples)}

    result = probe(point)
    # A single bounded correction to an automatically surveyed location.
    # Never infer an axis from a failed probe or move a pinned location.
    if suggest and result["issues"]:
        shifts = [d*size*f for f in (0.125, 0.25) for d in rim]
        offset = result.get("offset_mm", 0)
        if 0 < abs(offset) <= size*0.25:
            shifts.insert(0, z*offset)
        options = []
        for delta in shifts:
            candidate = (point + delta).round(4)
            trial = probe(candidate)
            if not trial["issues"]:
                options.append((float(np.linalg.norm(delta)), -min(trial["stock_mm"]), candidate.tolist()))
        result["viable_alternatives"] = len(options)
        if options:
            result["suggested_mm"] = min(options)[2]
    return result
