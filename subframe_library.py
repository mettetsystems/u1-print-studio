"""Export dimensioned draft subframes and exploded views for inspection, never slicing."""
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
import trimesh

from detail_draft import prepare
from frame_profiles import SHAPES
import joint_build as jb
import joint_catalog as jc


def export(root):
    output = root/"outputs"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        base = Path(work)
        print("Generating 100 mm draft library",flush=True)
        for name in SHAPES:
            reference = None
            for armored in (False,True):
                folder = base/(jb.slug(name).lower()+("-armored" if armored else "-standard"))
                folder.mkdir()
                plan = prepare(dict(plan=jc.draft_plan("humanoid",size_mm=100),root=base,
                                    height=100,preset=name,armored=armored,subframe=True,out=folder))
                view = folder/"draft.stl"
                drawn = jb.render_draft(plan,base,view)
                scene = drawn["scene"]
                sites = [(e["joint"],e["axis"],e["contact_mm"]) for e in drawn["joints"]]
                if reference is not None and sites != reference:
                    raise ValueError("Armor moved a joint in "+name)
                reference = sites
                if drawn["notes"] or len({p["joint_id"] for p in scene if "joint_id" in p})!=23:
                    raise ValueError((name,drawn["notes"]))
                plan.update(scene=scene,joints=drawn["joints"])
                (folder/"draft.json").write_text(json.dumps(plan,indent=2))
                # Preserve triangle order from the STL scene ranges. This display
                # copy has no influence on the assembled model or the joint sites.
                triangles = trimesh.load(view,process=False).triangles.copy()
                for part in scene:
                    i = part["start"]
                    triangles[i:i+part["count"]] += .6*np.array(part["explode_mm"])
                mesh = trimesh.Trimesh(triangles.reshape(-1,3),np.arange(triangles.size//3).reshape(-1,3),
                                       process=False)
                mesh.export(folder/"exploded.stl")
                print(folder.name,flush=True)
        (base/"README.txt").write_text(
            "100 mm figure subframes | editable draft geometry in mm\n"
            "Inspect draft.stl assembled or exploded.stl separated. The 24 stock solids in each folder "
            "have no joints bonded yet. Hardware in the previews overlaps stock intentionally. "
            "Do not slice these previews. Use Joints > New draft > Detailed subframe with the matching "
            "profile and Build all joints to inspect fit and export parts. Test coupons before printing.\n")
        dest = Path(tempfile.mkdtemp(dir=output,prefix="subframes-"))/"100mm-drafts.zip"
        with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED) as z:
            for path in sorted(base.rglob("*")):
                if path.is_file():
                    z.write(path,path.relative_to(base))
        print(dest)


if __name__=="__main__":
    export(Path.cwd())
