"""Fit matched joint halves between the separate parts of an assembly."""
# Role: PartCrafter / multi-STL path for Agentic CAD joints. joint_build.py
# calls prepare, survey_parts, split_part, assemble and write_assembly when a
# draft is in parts mode. Geometry primitives and build_joint live in
# joint_build.py; catalog ids and the plan dict live in joint_catalog.py.
# pod/joint_plan.py never imports this module directly: it shells out to
# joint_build.py, which then imports joint_assembly.
#
# Joint plan dict (parts mode), as consumed here:
#   objects: list of {name, file, size, ...}; file is relative to root.
#     separate=True objects are pinned STLs that do not share the draft frame.
#   joints: list of entries. A seam joint has object (parent), child, kind
#     "joint", joint (catalog id), contact_mm [x,y,z], axis [x,y,z], optional
#     size_mm, auto_mm, and optional mirror [{contact_mm, axis}, ...] for the
#     other side of a paired part. Pins have pin_mm and no child seam.
#     kind "note" is skipped. kind "object" unions an accessory onto object.
#
# Coordinate frame: STL millimetres, Z-up after optional upright(). Seam
# point and axis come from the survey; fit_joint maps the unit joint's +Z
# onto that axis.
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

import joint_build as jb
import joint_cache
from joint_build import M, cyl, place, to_mesh, to_solid, union

# Which mating piece belongs to the child part. Others stay loose hardware.
# Index is into build_unit(...)["mates"] after male/cut are handled separately.
# Joints omitted here default to mates[0] as the child piece.
#   double_ball: mates[1] is the far socket; mates[0] is the loose barbell.
#   ball_hinge:  mates[2] is the ball socket; disc and pin stay loose.
#   ball_chain:  mates[2] is the last link; the first two links stay loose.
#   swivel_hinge: mates[1] is the tongue; plug and pin stay loose.
#   butterfly:   mates[2] is the ball socket; block and pin stay loose.
#   double_hinge: mates[1] is the upper fork; capsule link and pins stay loose.
#   drop_hip:    mates[2] is the ball socket; swinging arm and pin stay loose.
#   universal:   mates[1] is the upper fork; spider stays loose (one pin).
#   four_bar:    mates[2] is the top bar; the two side links stay loose.
CHILD_PIECE = {"double_ball": 1, "ball_hinge": 2, "ball_chain": 2, "swivel_hinge": 1, "butterfly": 2,
               "double_hinge": 1, "drop_hip": 2, "universal": 1, "four_bar": 2}
# Moving joints get a little air around the seam so the parts can swing.
SWING = {"ball", "double_ball", "ball_hinge", "ball_chain", "hinge", "double_hinge", "disc_hinge", "swivel_hinge",
         "butterfly", "rocker", "ratchet", "drop_hip", "universal", "saddle", "four_bar"}


# ---------------------------------------------------------------- sampling and axes

def upright(points):
    """Y-up to Z-up, matching the PartCrafter export."""
    # glTF/PartCrafter Y-up (x, y, z) becomes studio Z-up (x, -z, y).
    # Applied to Nx3 point clouds and, separately, to mesh vertices.
    p = np.asarray(points, float)
    return np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])


def _sample(path, n=8000, turn=False):
    """Area-weighted surface samples, bounds and area for one STL.

    Inputs: path, sample count n, turn=True to convert Y-up to Z-up.
    Outputs: (points Nx3, bounds 2x3, area).
    Side effects: reads the file. RNG seed is 0 so surveys are repeatable.
    Binary STLs are read from the 50-byte records; otherwise trimesh loads
    triangles. Meshes over 200000 triangles are randomly thinned first.
    Units: millimetres. Area is the sum of triangle areas (cross/2).
    """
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
    # Uniform barycentric sample: fold the unit square back into the triangle.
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
    """Intersection volume of two AABBs divided by the smaller box volume.

    Used to decide whether two mesh components occupy the same region and
    should be treated as one piece. Degenerate axes are floored at 0.1 mm.
    """
    inter = np.clip(np.minimum(a[1], b[1]) - np.maximum(a[0], b[0]), 0, None).prod()
    small = min(np.maximum(a[1] - a[0], 0.1).prod(), np.maximum(b[1] - b[0], 0.1).prod())
    return inter / small


def _pieces(mesh):
    """Spatially separate pieces inside one part, largest first. Returns (pieces, debris_only)."""
    # Split without requiring watertight shells, then keep components that
    # are at least 12% of the part area as seeds. Smaller bits join a seed
    # when their AABB overlap exceeds 0.3. If there are more than 8 shells
    # and even the largest is under 15% of the area, the part is debris.
    # only_watertight=False keeps open reconstruction shells as separate
    # components. Sorting by descending area lets the 12% seed loop stop
    # at the first undersized shell.
    comps = sorted(mesh.split(only_watertight=False), key=lambda c: -c.area)
    if len(comps) > 8 and comps[0].area < 0.15 * mesh.area:
        # Many tiny shells and no dominant body: treat the whole mesh as
        # debris so prepare can skip jointing it.
        return [mesh], True
    groups = []
    for c in comps:
        if c.area < 0.12 * mesh.area:
            break
        # 0.3 AABB overlap: two shells that occupy the same region, such as
        # a limb and a nearby plate, stay one spatial piece.
        home = next((g for g in groups if _overlap(g["b"], c.bounds) > 0.3), None)
        if home:
            home["m"].append(c)
            home["b"] = np.array([np.minimum(home["b"][0], c.bounds[0]), np.maximum(home["b"][1], c.bounds[1])])
        else:
            groups.append({"m": [c], "b": c.bounds.copy()})
    used = sum(len(g["m"]) for g in groups)
    for c in comps[used:]:
        # Shells under 1% of part area are dropped as specks. Remaining
        # mid-size shells join the seed they overlap most, if overlap > 0.3.
        if c.area < 0.01 * mesh.area:
            break
        home = max(groups, key=lambda g: _overlap(g["b"], c.bounds))
        if _overlap(home["b"], c.bounds) > 0.3:
            home["m"].append(c)
    return [trimesh.util.concatenate(g["m"]) for g in groups], False


def _mirrored(a, b, span):
    """Axis across which two pieces mirror each other, or None."""
    # Require similar area, a clear separation on X or Y, little offset on
    # the other axes, and similar extents. span is the assembly's longest
    # AABB edge so the thresholds scale with the figure.
    # Area ratio 0.6: a left arm and a much smaller plate are not a pair.
    if min(a.area, b.area) / max(a.area, b.area) < 0.6:
        return None
    delta = np.abs(a.bounds.mean(0) - b.bounds.mean(0))
    # Mirror axis is the larger of the X and Y centre separations. Z is
    # excluded because a standing pair of limbs shares height.
    axis = int(np.argmax(delta[:2]))
    others = [i for i in range(3) if i != axis]
    # 0.05 span: centres must be clearly apart on the mirror axis.
    # 0.08 span: the other two axes must stay aligned.
    # 0.12 span: AABB sizes must match within a modest reconstruction error.
    if delta[axis] > 0.05 * span and delta[others].max() < 0.08 * span and np.abs(a.extents - b.extents).max() < 0.12 * span:
        return axis
    return None


# ---------------------------------------------------------------- prepare, split, survey

def prepare(parts, out_dir, prefix, turn=False):
    """Copy parts into the draft, keeping each PartCrafter part whole.

    Mirrored pairs stay one part; their two sides are recorded so one joint entry fits both.
    """
    # Inputs: parts [{name, path}], output folder, filename prefix, turn flag.
    # Outputs: (infos, notes). Each info has name, path, pieces, debris, and
    #   optionally mirror axis plus sides (temporary per-side STLs).
    # Side effects: writes cleaned STLs and hidden side files under out_dir.
    # span is the longest AABB edge of the whole loaded set, so _mirrored
    # thresholds scale with the figure rather than with one part.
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
        # Concatenate kept pieces so the cleaned STL drops specks under 1%
        # area that _pieces discarded, while keeping a mirrored pair whole.
        clean = trimesh.util.concatenate(pieces)
        path = out_dir / f"{prefix}-{part['name']}.stl"
        clean.export(str(path))
        info = {"name": part["name"], "path": str(path), "pieces": len(pieces), "debris": debris}
        if len(pieces) == 2 and _mirrored(*pieces, span) is not None:
            axis = _mirrored(*pieces, span)
            # Sort so side 0 is the lower coordinate on the mirror axis
            # (west if axis is X). survey_parts then names keys path#0/#1.
            pieces.sort(key=lambda m: m.bounds.mean(0)[axis])
            info["mirror"] = axis
            info["sides"] = []
            for i, m in enumerate(pieces):
                # Hidden files so survey can measure each side; deleted later.
                side = out_dir / f".{prefix}-{part['name']}-{i}.stl"
                m.export(str(side))
                info["sides"].append(str(side))
        elif debris:
            notes.append(f"{part['name']} is only loose fragments, so it has no joint")
        result.append(info)
    return result, notes


def split_part(path, out_dir, prefix, name):
    """Write each spatial piece of one part as its own STL.

    Inputs: source path, output folder, prefix, part name.
    Outputs: list of {name, path} with suffixes a, b, c...
    Side effects: writes files. Raises if the part is one connected piece.
    Sort is by descending Z then X of the piece centre so labels are stable.
    """
    pieces, _ = _pieces(jb.load(path))
    if len(pieces) < 2:
        raise ValueError(f"{name} is one connected piece")
    # Sort by descending Z then descending X of the piece centre so the
    # suffixes a, b, c stay stable across repeated splits of the same mesh.
    pieces.sort(key=lambda m: tuple(-m.bounds.mean(0)[[2, 0]]))
    out = []
    for i, m in enumerate(pieces):
        dest = Path(out_dir) / f"{prefix}-{name}{chr(97 + i)}.stl"
        m.export(str(dest))
        out.append({"name": f"{name}{chr(97 + i)}", "path": str(dest)})
    return out


def survey_parts(infos):
    """Survey parts, measuring each side of a mirrored pair separately."""
    # Inputs: prepare() infos. Outputs: {parts: infos with units/lo/hi, contacts: seams}.
    # Side effects: deletes the temporary side STLs after measuring.
    # Debris parts are skipped in the cloud survey and described from the
    # cleaned file only if no unit samples exist.
    # Cloud keys are "path#i" so a mirrored pair contributes two survey
    # units whose seam keys later match attach_parts file#i labels.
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
    """Cheap bounds, centroid and area for a part that was not in the survey clouds."""
    pts, b, area = _sample(path, 2000)
    return {"lo": b[0].round(3).tolist(), "hi": b[1].round(3).tolist(), "centroid": pts.mean(0).round(3).tolist(), "area": round(area, 1)}


def survey(paths, turn=False):
    """Measure parts and find the seam between every pair."""
    # Inputs: mapping of key -> STL path, optional Y-up conversion.
    # Outputs: {parts: {key: {lo, hi, centroid, area}}, seams: [seam dicts]}.
    # Seam dict: a, b, gap mm, width mm, touch fraction, point, axis (unit).
    # Pairs farther than 25% of the assembly span still get a seam record
    # with width 0 so the planner can see they do not touch.
    # Each cloud is 8000 area-weighted surface samples from _sample, seed 0.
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
            # Query every sample of a against b. gap is the closest pair.
            dist, idx = trees[b].query(clouds[a])
            gap = float(dist.min())
            if gap > span * 0.25:
                # Far pair: still record the midpoint of the nearest samples
                # and the centroid-to-centroid axis so _fit_units can cost it.
                seams.append({"a": a, "b": b, "gap": gap, "width": 0.0, "touch": 0.0,
                              "point": ((clouds[a][dist.argmin()] + clouds[b][idx[dist.argmin()]]) / 2).round(2).tolist(),
                              "axis": _unit(np.subtract(info[b]["centroid"], info[a]["centroid"])).round(3).tolist()})
                continue
            # Contact patch: samples within gap plus 1 mm or 1.5% of span.
            near = dist <= gap + max(1.0, span * 0.015)
            mid = (clouds[a][near] + clouds[b][idx[near]]) / 2
            center = np.median(mid, axis=0)
            # Keep the seam on real material when the contact patch is curved or split.
            # If every midpoint is more than 2% of span from the median, snap
            # to the nearest real midpoint so the joint is not placed in air.
            if np.linalg.norm(mid - center, axis=1).min() > span * 0.02:
                center = mid[np.linalg.norm(mid - center, axis=1).argmin()]
            # Local neighbourhood: 12% of span, floored at 6 mm.
            reach = max(span * 0.12, 6.0)
            la = clouds[a][np.linalg.norm(clouds[a] - center, axis=1) < reach]
            lb = clouds[b][np.linalg.norm(clouds[b] - center, axis=1) < reach]
            whole = _unit(np.subtract(info[b]["centroid"], info[a]["centroid"]))
            local = _unit(lb.mean(0) - la.mean(0)) if len(la) > 5 and len(lb) > 5 else whole
            # Blend local contact direction with the whole-part centroid axis.
            # The sum is local + 0.6*whole, so the local patch still leads
            # and the centroid axis only pulls the heading; _unit renormalises.
            axis = _unit(local + 0.6 * whole)
            rel = mid - center
            radial = np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)
            # Width is twice the 80th percentile radial distance of the
            # contact midpoints, a robust diameter of the seam patch.
            width = 2 * float(np.percentile(radial, 80))
            # Thickness of each side just behind the seam limits the joint size.
            for cloud, sign in ((clouds[a], -1), (clouds[b], 1)):
                r = cloud - center
                along = (r @ axis) * sign
                # Band starts 1 mm behind the seam and extends max(4 mm, 5% span).
                band = r[(along > 1) & (along < max(4.0, span * 0.05))]
                if len(band) > 10:
                    off = band - np.outer(band @ axis, axis)
                    off = off[np.linalg.norm(off, axis=1) < reach * 1.5]
                    if len(off) > 10:
                        # SVD singular values of the in-plane offsets, scaled
                        # by 1/sqrt(n), estimate the two principal thicknesses.
                        # 3.2 * the second value caps width so a thin limb
                        # cannot take a joint wider than the material.
                        ext = np.linalg.svd(off - off.mean(0), compute_uv=False) / np.sqrt(len(off))
                        width = min(width, 3.2 * float(ext[1])) if width > 0 else 3.2 * float(ext[1])
            seams.append({"a": a, "b": b, "gap": round(gap, 3), "width": round(width, 2),
                          "touch": round(float(near.mean()), 4), "point": center.round(2).tolist(),
                          "axis": axis.round(3).tolist()})
    return {"parts": info, "seams": seams}


def _unit(v):
    """Unit vector; falls back to +Z if the input is near zero."""
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])


# ---------------------------------------------------------------- solids and fitting

def part_solid(path, turn=False, target=60000):
    """Closed, simplified solid for one part, cached between drafts."""
    # Cache key includes path, size, mtime, turn flag and triangle target so
    # a rewritten STL or a different preview budget rebuilds the solid.
    # Default target 60000 is the assemble() budget; render_draft may pass a
    # smaller per-part target when many parts share the 160000 preview cap.
    # Inputs: STL path, turn, max triangles after simplify.
    # Outputs: Manifold solid, or None if the mesh cannot be closed.
    # Side effects: writes an .npz under the process temp dir.
    # Prefix v2 in the hash invalidates older cache files if the conversion
    # recipe changes. mtime_ns catches a rewritten file of the same size.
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
        # One repair pass: weld, fix winding, fill holes, then try Manifold again.
        mesh.merge_vertices()
        trimesh.repair.fix_normals(mesh)
        trimesh.repair.fill_holes(mesh)
        solid = to_solid(mesh)
    if solid is None:
        return None
    pieces = solid.decompose()
    if target and len(pieces) > 1:
        # Drop specks left by reconstruction.
        # 2% of the largest volume: reconstruction dust, not a second body.
        biggest = max(p.volume() for p in pieces)
        keep = [p for p in pieces if p.volume() > biggest * 0.02]
        if len(keep) < len(pieces):
            solid = union(*keep)
    if target and solid.num_tri() > target:
        # Start tolerance at longest extent / 1500. Each failed pass multiplies
        # by 1.8, up to 8 tries, so a dense scan can still land under target.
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
    # Union of the solid with copies shifted ±c on each axis. Not a true
    # Minkowski offset; good enough to carve running clearance around mates.
    shifts = [(c, 0, 0), (-c, 0, 0), (0, c, 0), (0, -c, 0), (0, 0, c), (0, 0, -c)]
    return union(solid, *[solid.translate(s) for s in shifts])


def _zrange(solid):
    """Min and max Z of a Manifold bounding box (xmin,ymin,zmin,xmax,ymax,zmax)."""
    b = solid.bounding_box()
    return b[2], b[5]


def joint_origin(kind, point, axis, size, clearance=0.25, recessed=False):
    """World origin and axis that seat a catalog joint across a seam."""
    j = jb.build_joint(kind, size, clearance)
    mates = list(j["mates"])
    s = size / 10.0
    pieces = [p for p in [j["male"], *mates] if p is not None]
    if not pieces:
        return np.asarray(point, float), _unit(axis), j
    top = max(_zrange(p)[1] for p in pieces)
    low = min([0.0] + [_zrange(p)[0] for p in mates])
    child_piece = mates[CHILD_PIECE.get(kind, 0)] if mates else None
    work_top = _zrange(child_piece)[0] + 0.45 * (_zrange(child_piece)[1] - _zrange(child_piece)[0]) if child_piece is not None else top * 0.6
    if kind in ("disc_hinge", "t_crotch", "c_clip", "living_hinge", "magnet"):
        work_top = {"disc_hinge": 9, "t_crotch": 4, "c_clip": 10, "living_hinge": 5, "magnet": 0}[kind] * s
    offset = -(max(low, -2 * s) + work_top) / 2 if kind != "magnet" else 0.0
    if recessed:
        offset = -4.5 * s
    axis = _unit(axis)
    return np.asarray(point, float) + axis * offset, axis, j


def placed_pieces(kind, point, axis, size, clearance=0.25, recessed=False, x_hint=None, surface=False):
    """Place every joint piece at the seam without cutting or bonding the parts."""
    if surface:
        joint = jb.build_joint(kind, size, clearance)
        return [to_mesh(place(p, point, axis, x_hint)) for p in [joint["male"], *joint["mates"]] if p is not None]
    if kind == "living_hinge":
        scale = size / 10
        direction = _unit(axis)
        web = place(jb.build_joint(kind, size, clearance)["male"], np.asarray(point) - 2.5 * scale * direction, direction, x_hint)
        return [to_mesh(web)]
    origin, direction, joint = joint_origin(kind, point, axis, size, clearance, recessed)
    return [to_mesh(place(piece, origin, direction, x_hint)) for piece in [joint["male"], *joint["mates"]] if piece is not None]


def fit_joint(parent, child, kind, point, axis, size, clearance=0.25, placement=None, recessed=False, x_hint=None):
    """Return (parent, child, loose_hardware) with the joint seated across the seam."""
    # Inputs: two Manifold solids, catalog id, seam point mm, axis, size mm,
    #   clearance mm. Outputs: updated parent/child solids and loose mates
    #   already placed in world space.
    # Frame: build_joint geometry is Z-up with z=0 on the attachment face;
    #   place() maps that +Z onto axis and the origin onto point+axis*offset.
    # s = size/10 converts unit-frame millimetres (builders assume size 10)
    # into world millimetres after build_joint has already scaled the solids.
    origin, axis, j = joint_origin(kind, point, axis, size, clearance, recessed)
    if kind == "living_hinge":
        # Split the flexure at its midplane for analysis only. Each end
        # must be attached to its own stock. Reunite them for printing.
        scale = size/10
        direction = _unit(axis)
        web = place(j["male"], np.asarray(point)-2.5*scale*direction, direction, x_hint)
        split = float(np.dot(point, direction))
        plus, minus = web.split_by_plane(direction, split)
        pocket = place(jb.box(-6, 6, -4, 4, -1.5, 1.5).scale(scale), point, direction, x_hint)
        a, b = parent-pocket, child-pocket
        if placement is not None:
            placement["flexure"] = True
            placement["blocked"] = a.min_gap(b, clearance) < clearance-1e-6
            placement["web_mm"] = 0.6*scale
            placement["anchors_mm3"] = [float((a ^ minus).volume()), float((b ^ plus).volume())]
        return a + minus, b + plus, []
    mates = list(j["mates"])
    s = size / 10.0
    pieces = [p for p in [j["male"], *mates] if p is not None]
    top = max(_zrange(p)[1] for p in pieces)
    # CHILD_PIECE names which mate is fused to the child. Unlisted kinds
    # fuse mates[0]. living_hinge has an empty mates list, so child_piece
    # stays None and the later branch unions male onto the child instead.
    child_piece = mates.pop(CHILD_PIECE.get(kind, 0)) if mates else None
    # Center the working length of the joint on the seam.
    # 0.45 of the child piece height is the working mid-plane. If there is
    # no child piece, 60% of the overall top is used.
    work_top = _zrange(child_piece)[0] + 0.45 * (_zrange(child_piece)[1] - _zrange(child_piece)[0]) if child_piece is not None else top * 0.6
    if kind in ("disc_hinge", "t_crotch", "c_clip", "living_hinge", "magnet"):
        # These builders have a known working height in the 10 mm frame.
        # Magnet uses 0 so the pockets sit on the mating faces.
        work_top = {"disc_hinge": 9, "t_crotch": 4, "c_clip": 10, "living_hinge": 5, "magnet": 0}[kind] * s
    if placement is not None:
        # Bearing offsets match the unit-frame builders in joint_build.build_unit.
        local = jb.frame(origin, axis, x_hint)
        cross_pin = {"hinge": 4.5, "disc_hinge": 4.5, "rocker": 4, "ratchet": 5}
        if kind in cross_pin:
            placement["motion_axis"] = local[:, 0].tolist()
            placement["pivot_mm"] = (origin + axis * (cross_pin[kind]*s)).tolist()
        elif kind == "ball":
            placement["pivot_mm"] = (origin + axis * (4.5*s)).tolist()
        elif kind == "swivel_hinge":
            placement["hinge_axis"] = local[:, 0].tolist()
            placement["pivot_mm"] = (origin + axis * (5*s)).tolist()
        elif kind == "dovetail":
            placement["motion_axis"] = local[:, 1].tolist()
    put = lambda m: place(m, origin, axis, x_hint)
    # Pocket radius 0.75*size is wider than the hardware so the parts can swing.
    radius = size * 0.75

    # Open a pocket across the seam for the hardware.
    if kind in SWING:
        # SWING joints need air. Pocket runs from z=0 to 80% of work_top,
        # at least 2*s. Bosses of radius 0.42*size and length 3.5*s restore
        # material behind the pocket on both sides.
        z0, z1 = 0.0, max(work_top * 0.8, 2 * s)
        if recessed and kind == "hinge":
            z1 = 8*s + clearance
        pocket = put(cyl(radius, z0, z1))
        parent, child = parent - pocket, child - pocket
        # Solid bosses guarantee material on both sides of the pocket.
        parent = parent + put(cyl(size * 0.42, -3.5 * s, 0.0))
        child = child + put(cyl(size * 0.42, z1, z1 + 3.5 * s))
    else:
        # Fixed connectors cut a longer parent bore and a short child bore,
        # then add thicker 0.5*size bosses. Magnet skips the cylinders and
        # relies on the pocket cuts from build_joint.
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
        # _grow is a six-direction offset by clearance, not a true Minkowski sum.
        blocker = union(*[_grow(p, clearance) for p in hardware]) if hardware else None
        if recessed and kind == "ball":
            blocker = blocker + jb.ball(3.5*s + clearance, z=4.5*s)
        if blocker is not None:
            child = child - put(blocker)
        if kind == "disc_hinge":
            # Extra child bore so the disc peg can enter the slotted housing.
            child = child - put(cyl(radius, 0, 7 * s))
        child = child + put(child_piece)
        if kind in ("double_ball", "swivel_hinge"):
            # Loose barbell or plug also needs running clearance in the parent.
            parent = parent - put(_grow(mates[0], clearance))
        parent = parent - put(_grow(child_piece, clearance))
    if recessed and kind == "hinge":
        # Leave an insertion bore on the pin head side.
        length = sum(np.linalg.norm(np.subtract(m.bounding_box()[3:], m.bounding_box()[:3]))
                     for m in (parent, child))
        bore = put(jb.xcyl(1.92*s + clearance, 3.8*s, length, z=4.5*s))
        parent, child = parent - bore, child - bore
    loose = [put(m) for m in mates]
    return _main(parent), _main(child), loose


def _main(solid):
    """Keep the main body after a Boolean, dropping chips under 5% of the largest volume."""
    pieces = solid.decompose()
    if len(pieces) <= 1:
        return solid
    vols = [p.volume() for p in pieces]
    keep = [p for p, v in zip(pieces, vols) if v > max(vols) * 0.05]
    return keep[0] if len(keep) == 1 else union(*keep)


def assemble(plan, root, clearance=0.25, target=60000, placements=None):
    """Build every part of the plan with its joints. Returns ({name: mesh}, {name: [hardware]}, notes)."""
    # Inputs: plan dict, project root, clearance mm, simplify target.
    # Side effects: may write the part_solid cache. Open meshes are returned
    #   unchanged and noted; their joints are skipped.
    # Objects without a file (template leftovers) are ignored. Hardware is
    # keyed by parent name so write_assembly can concatenate loose mates
    # with that part.
    objs = {o["name"]: o for o in plan["objects"] if o.get("file")}
    solids, open_meshes, hardware, notes = {}, {}, {n: [] for n in objs}, []
    for n, o in objs.items():
        path = Path(root) / o["file"]
        solid = part_solid(path, target=0 if o.get("edited_mesh") else target)
        if solid is None:
            open_meshes[n] = jb.load(path)
            notes.append(f"{n} is not a closed solid, so its joints were left off")
        else:
            solids[n] = solid
    original = solids.copy()
    butterfly_relief = []
    for e in plan["joints"]:
        a, b = e["object"], e.get("child")
        if a not in solids or e["kind"] == "note":
            continue
        # Explicit size_mm wins, then the survey auto_mm, then auto_size of
        # the parent AABB.
        size = e.get("size_mm") or e.get("auto_mm") or jb.auto_size(objs[a]["size"])
        if b and e["kind"] == "joint":
            import joint_placement
            if b not in solids or not e.get("contact_mm"):
                notes.append(f"{e['name']}: missing seam or solid")
                continue
            for side, site in enumerate([e, *e.get("mirror", [])]):
                at, heading = site.get("contact_mm"), site.get("axis")
                record = {}
                if placements is not None:
                    placements.setdefault(e["id"], []).append(record)
                try:
                    size = site.get("size_mm") or e.get("size_mm") or e.get("auto_mm") or jb.auto_size(objs[a]["size"])
                    record["size_mm"] = size
                    if e.get("review"):
                        raise ValueError(e["review"])
                    if jb.torso_joint(e):
                        seat = joint_placement.torso_seat(original[a], original[b], at, heading, size,
                            clearance, bool(e.get("size_mm")), e.get("source") == "user" or site.get("adjusted"))
                        if not seat:
                            raise ValueError("insufficient torso stock")
                        at, size = seat
                        record.update(contact_mm=at, size_mm=size)
                    if placements is not None:
                        auto = (e.get("source") == "draft" and not e.get("pin_mm")
                                and not site.get("pin_mm") and not site.get("adjusted"))
                        record.update(joint_placement.inspect(original[a], original[b], at, heading,
                                                             size, clearance, suggest=auto,
                                                             flexure=e["joint"] == "living_hinge"))
                        if "invalid_frame" in record["issues"]:
                            continue
                    pa, pb, loose = joint_cache.fitted(fit_joint, solids[a], solids[b], e["joint"], at, heading, size,
                                              max(clearance, e.get("fit_clearance", clearance)), record,
                                              recessed=bool(jb.torso_joint(e)), x_hint=site.get("x_axis"))
                    if pa.is_empty() or pb.is_empty():
                        raise ValueError("empty result")
                    solids[a], solids[b] = pa, pb
                    if plan.get("profile") == "humanoid-100" and e["joint"] == "butterfly":
                        # A neighbouring shoulder-disc boss can refill the yoke socket.
                        # Reserve the ball and neck after both operations, in world space.
                        gap = max(clearance,e.get("fit_clearance",clearance))
                        origin,direction,_ = joint_origin("butterfly",at,heading,size,gap)
                        s = size/10
                        seat = jb.ball(3*s+gap,z=7.5*s)+jb.cyl(1.6*s+gap,2.5*s,7.5*s)
                        butterfly_relief.append((b,place(seat,origin,direction,site.get("x_axis"))))
                    hardware[a] += [to_mesh(m) for m in loose]
                except Exception as exc:
                    record.setdefault("issues", []).append("build_failed")
                    notes.append(f"{e['name']} side {side+1}: could not fit this joint ({str(exc)[:80]})")
            continue
        # Pin or accessory on one part: same attach path as a single mesh.
        # pin_mm is already in draft millimetres. Otherwise surface_anchor
        # finds the named face of the current solid mesh.
        mesh = to_mesh(solids[a])
        d = e.get("axis") or jb.direction_vector(e["cardinal"], e["vertical"])
        at = np.asarray(e["pin_mm"], float) if e.get("pin_mm") else jb.surface_anchor(mesh, e["cardinal"], e["vertical"])
        if e["kind"] == "object":
            solids[a] = solids[a] + place(jb.accessory(e.get("add", ""), size), at, d)
            continue
        j = jb.build_joint(e["joint"], size, clearance)
        if j["cut"] is not None:
            solids[a] = solids[a] - place(j["cut"], at, d, e.get("x_axis"))
        if j["male"] is not None:
            solids[a] = solids[a] + place(j["male"], at, d, e.get("x_axis"))
        hardware[a] += [to_mesh(place(m, at, d, e.get("x_axis"))) for m in j["mates"]]
    for name, relief in butterfly_relief:
        solids[name] = solids[name]-relief
    bodies = {n: to_mesh(s) for n, s in solids.items()}
    bodies.update(open_meshes)
    return bodies, hardware, notes


def write_assembly(plan, root, out_dir, prefix, only="", clearance=0.25, target=60000):
    """Write each requested part (and a combined assembly) centered on the U1 grid.

    Inputs: plan, root, output folder, filename prefix, only (name, list, or "").
    Outputs: {files, notes, frames}. frames maps each written path to the
      object name and the XYZ shift applied by center_on_grid.
    Side effects: creates out_dir and writes STLs. When building everything
      and more than one shared part exists, also writes prefix-assembly.stl
      in assembled coordinates (shift 0).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = jb.file_ids(plan)
    placements = {}
    bodies, hardware, notes = assemble(plan, root, clearance, target, placements)
    wanted = [only] if isinstance(only, str) and only else list(only or [])
    print_parts, body_files = [], {}
    files, frames, whole = [], {}, []
    scene, start = [], 0
    # separate objects are pinned STLs in their own frame; they are written
    # if requested but omitted from the combined assembly mesh.
    shared = {o["name"] for o in plan["objects"] if not o.get("separate")}
    for o in plan["objects"]:
        n = o["name"]
        if n not in bodies:
            continue
        group = [bodies[n]] + hardware.get(n, [])
        if n in shared:
            whole += group
            count = sum(len(m.faces) for m in group)
            scene.append(dict(name=n, group=o.get("group") or "Core", start=start, count=count,
                              center=bodies[n].bounds.mean(0).round(2).tolist()))
            start += count
        if wanted and n not in wanted:
            continue
        # Copy before centre_on_grid so the assembly concatenation still
        # uses the original assembled coordinates.
        copies = [m.copy() for m in group]
        shift = jb.center_on_grid(copies)
        path = out_dir / f"{prefix}-{ids[n]}.stl"
        trimesh.util.concatenate(copies).export(str(path))
        separate = jb.export_print_parts(path, copies)
        print_parts.extend(separate)
        files.append(str(path))
        body_files[n] = separate[0]
        frames[str(path)] = {"object": n, "shift": [float(v) for v in shift]}
    if not files:
        raise ValueError("No joints to build")
    # A flexure is a single print, even when several hinges form a chain.
    groups = [{name} for name in body_files]
    for entry in plan["joints"]:
        if entry.get("joint") != "living_hinge" or not entry.get("child"):
            continue
        linked = {entry["object"], entry["child"]}
        if linked & body_files.keys() and not linked <= body_files.keys():
            raise ValueError("Build both sides of a living hinge together.")
        selected = [g for g in groups if g & linked]
        if len(selected) == 2:
            groups = [g for g in groups if g not in selected] + [set.union(*selected)]
    for group in groups:
        if len(group) < 2:
            continue
        combined = union(*(to_solid(bodies[n]) for n in sorted(group)))
        if combined.is_empty() or len(combined.decompose()) != 1:
            raise ValueError("Living hinge did not form a single solid. Check both anchors.")
        for name in group:
            source = Path(body_files[name])
            print_parts.remove(str(source))
            destination = out_dir / source.name
            source.replace(destination)
            body_files[name] = str(destination)
        fused = out_dir / "print-parts" / f"{prefix}-{ids[min(group)]}-flex.stl"
        mesh = to_mesh(combined)
        jb.center_on_grid([mesh])
        mesh.export(fused)
        print_parts.append(str(fused))
    if not wanted and len(shared) > 1:
        path = out_dir / f"{prefix}-assembly.stl"
        trimesh.util.concatenate(whole).export(str(path))
        files.insert(0, str(path))
        frames[str(path)] = {"object": "", "shift": [0, 0, 0]}
    return {"files": files, "notes": sorted(set(notes)), "frames": frames, "print_parts": print_parts,
            "placements": placements, "body_files": body_files, "scene": scene}
