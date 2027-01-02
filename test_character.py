import unittest
import tempfile
from pathlib import Path

import numpy as np
import character_fit as fit
import joint_build as jb


def figure(t_pose=False):
    def oval(p,r):
        return jb.ball(1).scale(r).translate(p)
    body=jb.union(oval((0,0,111),(19,12,31)),oval((0,0,91),(18,12,14)),
                  oval((0,0,129),(22,12,15)),jb.cyl(7,135,157),oval((0,0,162),(13,13,15.8)))
    for s in (-1,1):
        hip=np.array([s*10,0,88])
        foot=np.array([s*13,0,8])
        arm=np.array([s*20,0,132])
        wrist=np.array([s*83,0,132]) if t_pose else np.array([s*38,0,76])
        body+=fit.link(hip,foot,8)+oval(foot,(8,13,8))+fit.link(arm,wrist,7.8)
    return jb.to_mesh(body)


class Character(unittest.TestCase):
    def test_full_conversion(self):
        import sys, os, json, zipfile
        from unittest.mock import patch
        sys.path.insert(0,str(Path(__file__).parent/"pod"))
        import joint_plan
        from memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,U1_ROOT=tmp,
                U1_MEMORY_DB=tmp+"/memory.sqlite",U1_ARTIFACT_DIR=tmp+"/artifacts"):
            root=Path(tmp)
            source=root/"inputs/figure.stl"
            source.parent.mkdir()
            figure(True).export(source)
            data=source.read_bytes()
            job=MemoryStore().create_job("test")
            result=joint_plan.fit_character(job,"inputs/figure.stl")
            report=json.loads((root/result["report"]).read_text())
            self.assertEqual(source.read_bytes(),data)
            self.assertEqual(report["overlap_mm3"],{})
            self.assertEqual(len(report["joints"]),11)
            self.assertEqual(len(report["parts"]),37)
            self.assertFalse(any(max(row["overlap_mm3"].values()) for row in report["joints"]))
            with zipfile.ZipFile(root/result["archive"]) as z:
                self.assertIsNone(z.testzip())
                for name in report["parts"]:
                    self.assertIn(name+".stl",z.namelist())
                    self.assertTrue(jb.load((root/result["report"]).parent/(name+".stl")).is_volume,name)
                if "FreeCAD" in report["tools"]:
                    self.assertIn("native/latches.FCStd",z.namelist())
                if "Blender" in report["tools"]:
                    self.assertIn("character.blend",z.namelist())
            with self.assertRaises(ValueError):
                joint_plan.fit_character(job,"../figure.stl")

    def test_armor_and_y_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            mesh=figure()
            mesh.apply_transform(fit.trimesh.transformations.rotation_matrix(-np.pi/2,[1,0,0]))
            mesh.apply_translation([46,13,38])
            mesh.export(folder/"source.stl")
            r=fit.convert(folder/"source.stl",folder,"Men / Athletic",True)
            self.assertEqual(r["alignment"]["up"],"Y")
            self.assertTrue(r["armored"])
            self.assertEqual(r["overlap_mm3"],{})
            self.assertEqual(len(r["mounts"]),12)

    def test_lock_and_release(self):
        for d in (3.2,4,5.5):
            for sign in (1,-1):
                clip,slot=fit.latch(d,sign)
                stock=jb.box(-5,5,-d,d,-4,4)-slot
                self.assertAlmostEqual((clip^stock).volume(),0)
                self.assertGreater((clip.translate((0,1.3*sign,0))^stock).volume(),.1)

    def test_ambiguous_shape(self):
        with self.assertRaisesRegex(ValueError,"legs"):
            fit.align(fit.trimesh.creation.box([30,25,170]),177.8,"auto",[])

    def test_detail_layout(self):
        import joint_catalog as jc
        plan = jc.draft_plan("100 mm armored action figure")
        self.assertEqual(len(plan["objects"]),24)
        self.assertEqual(len(plan["joints"]),23)
        self.assertEqual(len({e["child"] for e in plan["joints"]}),23)
        for name in ("west","east"):
            chain = {e["name"].split()[-1]: e["joint"] for e in plan["joints"] if e["name"].startswith(name)}
            self.assertEqual(chain,dict(butterfly="butterfly", shoulder="disc_hinge", bicep="swivel",
                elbow="double_hinge", wrist="disc_hinge", hip="ball", thigh="swivel",
                knee="double_hinge", shin="swivel", ankle="rocker"))
        for other in (jc.draft_plan("knight"),jc.draft_plan("100 mm dragon","animorphic"),
                      jc.draft_plan("100 mm mech","mechanical"),jc.draft_plan("human",size_mm=120)):
            self.assertNotIn("profile",other)

    def test_detail_subframes(self):
        import detail_draft, joint_catalog as jc, joint_assembly as ja
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for t in (False,True):
                path=root/"body.stl"
                figure(t).export(path)
                original=path.read_bytes()
                reference=None
                for frame,armor in ((False,False),(True,False),(True,True)):
                    plan=detail_draft.prepare(dict(root=root,out=root,height=100,source=path,
                        plan=jc.draft_plan("humanoid",size_mm=100),subframe=frame,armored=armor))
                    result=jb.render_draft(plan,root,root/"preview.stl")
                    self.assertFalse(result["notes"])
                    self.assertEqual(len({p["joint_id"] for p in result["scene"] if "joint_id" in p}),23)
                    self.assertTrue(all("explode_mm" in p for p in result["scene"]))
                    sites=[(e["axis"],e["contact_mm"]) for e in plan["joints"]]
                    if reference is None:
                        reference=sites
                    else:
                        np.testing.assert_allclose(sites,reference,atol=.01)
                    wrists=[e["x_axis"] for e in plan["joints"] if "wrist" in e["name"]]
                    self.assertEqual(np.dot(*wrists),0)
                self.assertEqual(path.read_bytes(),original)

    def test_detail_shoulder_socket(self):
        import detail_draft, joint_catalog as jc, joint_assembly as ja
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            plan=detail_draft.prepare(dict(root=root,out=root,height=100,subframe=True,
                plan=jc.draft_plan("humanoid",size_mm=100)))
            bodies,loose,notes=ja.assemble(plan,root)
            self.assertEqual(notes,[])
            for side in ("west","east"):
                yoke=jb.to_solid(bodies[side+" shoulder yoke"])
                for piece in loose["chest"]:
                    self.assertLess((yoke ^ jb.to_solid(piece)).volume(),.0001)
