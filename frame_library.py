"""Generate the matched U1 torso collection and two print plates per kit."""
from pathlib import Path
import json
import re
import tempfile

import numpy as np
import trimesh

from frame_profiles import SHAPES, dimensions
from plate_tools import project, validate
from supports import orientations
from torso_frame import generate, NAMES


def blank(shape, armored):
    """Loft a closed torso with flat outer panel lands and printable bevels."""
    hip, waist, shoulder, depth = dimensions(shape, armored)
    y = depth + (7 if armored else 5.7)
    # Narrow ends, fullest section at each attachment. The midriff follows
    # the selected silhouette while leaving room around the bearing.
    levels = [(-27,hip-1),(-24,hip),(-17,hip+1),(-13,hip+.5),
              # Level sides at the panel seams avoid knife edges at the hinge relief.
              (-8.5,hip),(-7.5,waist),
              (7.5,waist),(8.5,shoulder-1),
              (15,shoulder),(20,shoulder+1),(24,shoulder),(27,shoulder-2)]
    rings = []
    for z, radius in levels:
        w = radius + (9 if armored else 7)
        # A stepped shoulder and belt lip distinguish the faceted armor.
        if armored and z in (-17, 20):
            w += 1.3
        if armored:
            quarter = [(w,0),(w,.40*y),(w-.31*y,.77*y),(w-.62*y,y)]
        else:
            quarter = [(w,0),(w,.35*y),(w-.21*y,.67*y),
                       (w-.43*y,.88*y),(w-.68*y,y)]
        front = quarter + [(-x,v) for x,v in reversed(quarter)]
        ring = front + [(x,-v) for x,v in reversed(front[1:-1])]
        rings.extend((x,v,z) for x,v in ring)
    n = len(ring)
    faces = []
    for i in range(len(levels)-1):
        for j in range(n):
            a,b = i*n+j,i*n+(j+1)%n
            faces.extend([(a,b,b+n),(a,b+n,a+n)])
    end = len(rings)-n
    for j in range(1,n-1):
        faces.extend([(0,j+1,j),(end,end+j,end+j+1)])
    return trimesh.Trimesh(rings,faces)


def plate(folder, label, names):
    """Keep sockets up and machine axes vertical where practical."""
    placed, ranks = [], {}
    for i,name in enumerate(names):
        mesh = trimesh.load(folder/(name+".stl"))
        if not mesh.is_volume:
            raise ValueError(f"{folder}/{name} is not a closed STL")
        ranks[name] = orientations(mesh.triangles)
        if label == "panels":
            # Flat outside against the bed. Rotate the long direction along Y.
            angles = (-90 if name.endswith("front") else 90, 0, 90)
            x,y = (35,135,235)[i%3], (32,156)[i//3]
        else:
            angles = {"chest": (180,0,0), "pin": (0,-90,0)}.get(name,(0,0,0))
            x,y = (74,196)[i%2], (55,165)[i//2]
        mesh.apply_transform(trimesh.transformations.euler_matrix(*np.radians(angles)))
        if label == "panels":
            y = 14 + mesh.extents[1]/2 if i < 3 else (251 if i%3 != 2 else 180) - mesh.extents[1]/2
        mesh.apply_translation([x-mesh.bounds.mean(0)[0],y-mesh.bounds.mean(0)[1],-mesh.bounds[0,2]])
        placed.append((name,1,mesh))
    report = validate(placed)
    for row in report["parts"]:
        if any(w in row["warnings"] for w in ("Outside print envelope","Tower clearance",
                "Floating shells","Overlapping footprints","Review toolhead clearance","Open or invalid solid")):
            raise ValueError(str(row))
    report["orientation_candidates"] = ranks
    (folder/(label+".json")).write_text(json.dumps(report,indent=2))
    (folder/(label+".3mf")).write_bytes(project(placed))
    return report


def build(root):
    output = root/"outputs"
    output.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="torso-kits-",dir=output))
    print(dest,flush=True)
    kits = {}
    for shape in SHAPES:
        for armor in (False,True):
            name = re.sub(r'[^a-z]+','-',shape.lower())+("-armored" if armor else "-standard")
            folder = dest/name
            folder.mkdir()
            result = generate(blank(shape,armor),dict(preset=shape,height=177.8,origin=[0,0,0],armored=armor),root,folder)
            report = result["report"]
            if report["warnings"] or report["shell_count"] != 6:
                raise ValueError((name,report))
            plate(folder,"core",[*NAMES,"pin"])
            order = sorted(NAMES, key=lambda n: -trimesh.load(folder/(n+"-front.stl")).extents[0])
            plate(folder,"panels",[n+"-"+face for face in ("front","back") for n in order])
            kits[name] = report
            print(name,flush=True)
    (dest/"kits.json").write_text(json.dumps(kits,indent=2))
    return dest


if __name__ == "__main__":
    build(Path.cwd())
