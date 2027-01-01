"""Parametric torso prototype. Z up, front +Y, hinge +X, units mm."""
import json
from pathlib import Path
from shutil import copyfile

import cadquery as cq
import numpy as np
import trimesh

import joint_build as jb

from frame_profiles import LEGACY, SHAPES, dimensions

PRESETS = {**LEGACY, **SHAPES}
NAMES = ("pelvis", "abdomen", "chest")


def core(preset, height, gap, armored=False, studs=True):
    """Three rigid bodies, a removable hinge pin and six pairs of locating studs."""
    k = height / 177.8
    dims = dimensions(preset, armored)
    widths = [v*k for v in dims[:3]]
    depth = dims[3]*k
    def block(w, lo, hi):
        return cq.Workplane("XY").box(2*w, 2*depth, hi-lo).translate((0, 0, (hi+lo)/2))
    def barrel(x, length, radius):
        return cq.Workplane("YZ", origin=(x, 0, 8*k)).circle(radius).extrude(length)
    def waist(radius, length):
        return cq.Workplane("XY", origin=(0,0,-9*k)).circle(radius).extrude(length)
    pelvis = block(widths[0], -24*k, -8*k-gap/2).union(waist(2.3, 6*k))
    abdomen = block(widths[1], -8*k+gap/2, 4*k).cut(waist(2.3+gap, 6*k+gap))
    chest = block(widths[2], 12*k, 24*k)
    pin = barrel(-5*k, 10*k, 1.25)
    bore = barrel(-6*k, 12*k, 1.25+gap)
    def lug(x0, x1, z0, z1):
        stem = cq.Workplane("XY").box(x1-x0, 5*k, z1-z0).translate(((x0+x1)/2,0,(z0+z1)/2))
        return stem.union(barrel(x0, x1-x0, 3*k)).cut(bore)
    abdomen = abdomen.union(lug(-2*k, 2*k, 3*k, 8*k))
    for a,b in ((-5*k,-2*k-gap),(2*k+gap,5*k)):
        chest = chest.union(lug(a,b,8*k,13*k))
    parts = dict(zip(NAMES, [pelvis, abdomen, chest]))
    stations = [-16*k, -1*k, 18*k]
    for name,z in zip(NAMES, stations) if studs else ():
        for x in (-3.5*k,3.5*k):
            stud = cq.Workplane("XZ", origin=(x, depth+2.4, z)).circle(1.3).extrude(2*depth+4.8)
            parts[name] = parts[name].union(stud)
    parts["pin"] = pin
    return parts, widths, depth, stations


def generate(mesh, spec, root, folder):
    preset, height = spec["preset"], float(spec["height"])
    if preset not in PRESETS or not 150 <= height <= 240:
        raise ValueError("Choose a torso preset and a height from 150 to 240 mm")
    center = np.asarray(spec["origin"], float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Invalid abdomen center")
    solid = jb.to_solid(mesh)
    if solid is None or not mesh.is_volume:
        raise ValueError("Use a closed torso mesh")
    k = height/177.8
    gap = .25
    armored = spec.get("armored", False)
    parts, widths, depth, stations = core(preset, height, gap, armored)
    source = solid.translate(tuple(-center))
    assembly = cq.Assembly()
    files, solids, warnings = [], {}, []
    def write(name, body):
        output = folder / (name+".stl")
        surface = jb.to_mesh(body)
        if not surface.is_volume or len(body.decompose()) != 1:
            raise ValueError(name+" is disconnected or open. Check the torso and alignment.")
        surface.apply_translation(center).export(output)
        files.append(output)
        solids[name] = body
    for name, part in parts.items():
        assembly.add(part.translate(tuple(center)), name=name)
        vertices, faces = part.val().tessellate(.03, .12)
        body = jb.to_solid(trimesh.Trimesh([v.toTuple() for v in vertices], faces))
        if body is None:
            raise ValueError("Failed to tessellate the frame")
        write(name, body)
    step = folder / "frame.step"
    assembly.export(str(step))
    files.append(step)
    # Leave a straight withdrawal path in ±Y for each shell. The full
    # cylinder is bored only to the end of the stud plus axial clearance.
    limit = max(abs(mesh.bounds-center).ravel())+1
    bands = [-limit, -8*k, 8*k, limit]
    shell_parts = {}
    for i,name in enumerate(NAMES):
        lo, hi = bands[i]+.55, bands[i+1]-.55
        half = max(widths[i],5*k)+gap
        pocket = jb.box(-half,half,-depth-gap,depth+gap,lo-1,hi+1)
        for x in (-3.5*k,3.5*k):
            pocket += jb.ycyl(1.3+gap,-depth-2.4-gap,depth+2.4+gap,x=x,z=stations[i])
        # Check 1.2 mm cover around both blind sockets including their ends.
        for x in (-3.5*k,3.5*k):
            check = jb.ycyl(1.3+gap+1.2,-depth-3.6-gap,depth+3.6+gap,x=x,z=stations[i])
            if (check-source).volume() > .001:
                warnings.append(name+" lacks socket cover. Recenter or choose a smaller frame.")
                break
        for face,a,b in (("front",gap/2,limit),("back",-limit,-gap/2)):
            shell = (source ^ jb.box(-limit,limit,a,b,lo,hi))-pocket
            if i in (1,2):
                # Equal half-angle relief on both sides of the hinge leaves
                # 30 degrees of travel in either direction.
                for sign in (-1,1):
                    normal = (0, sign*np.sin(np.pi/12), np.cos(np.pi/12))
                    distance = 8*k*normal[2] + (.45 if i==2 else -.45)
                    shell = shell.split_by_plane(normal, distance)[0 if i==2 else 1]
            if shell.is_empty() or len(shell.decompose()) != 1:
                warnings.append(name+" "+face+" shell is missing or disconnected")
            shell_parts[name+"-"+face] = shell
    if not warnings:
        for name, shell in shell_parts.items():
            write(name, shell)
    def group(label):
        return jb.union(*(s for name,s in solids.items() if name.split("-")[0] == label))
    pelvis, abdomen, chest = map(group,NAMES)
    def interference(a,b):
        return round(max(0.,float((a ^ b).volume())),4)
    collisions = {}
    for angle in (-30,-15,0,15,30):
        moved = chest.translate((0,0,-8*k)).rotate((angle,0,0)).translate((0,0,8*k))
        collisions[str(angle)] = {"bend":interference(moved,abdomen+pelvis),
                                  "twist":interference(pelvis.rotate((0,0,angle)),abdomen+chest)}
    if any(any(row.values()) for row in collisions.values()):
        warnings.append("Motion interference detected. Review angle samples before printing.")
    report = dict(preset=preset, armored=armored, height=height, origin=center.tolist(), clearance_mm=gap,
                  carrier_widths_mm=[round(2*w, 4) for w in widths], carrier_depth_mm=round(2*depth, 4),
                  stud_diameter_mm=2.6, stud_projection_mm=2.4, stud_levels_mm=[center[2]+z for z in stations],
                  hinge_axis=[1,0,0],hinge_mm=(center+[0,0,8*k]).tolist(),
                  waist_axis=[0,0,1],waist_mm=(center-[0,0,8*k]).tolist(),
                  overlap_mm3_by_degree=collisions,warnings=warnings, shell_count=len(solids)-4)
    report_file = folder/"frame.json"
    report_file.write_text(json.dumps(report,indent=2))
    script = folder/"torso_frame.py"
    copyfile(Path(__file__),script)
    profiles = folder/"frame_profiles.py"
    copyfile(Path(__file__).with_name(profiles.name), profiles)
    files.extend([report_file,script,profiles])
    preview = folder/"assembly.stl"
    trimesh.util.concatenate([jb.to_mesh(s) for s in solids.values()]).apply_translation(center).export(preview)
    files.insert(0,preview)
    return dict(files=[str(f.relative_to(root)) for f in files], report=report,
                summary=f"{preset} {'armored' if armored else 'standard'} prototype · {len(solids)-4} shells. Sliding sockets and pin retention need physical testing. "+" ".join(warnings))
