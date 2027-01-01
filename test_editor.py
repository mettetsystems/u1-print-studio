"""Integration checks for editable drafts, immutable outputs and frame prototypes."""
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

import joint_build as jb
import joint_catalog as jc
import joint_assembly as ja
import model_editor as editor

sys.path.insert(0, str(Path(__file__).parent / "pod"))


class Editor(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/"outputs"
        self.out.mkdir()
        self.source = self.out/"original.stl"
        trimesh.creation.box([20, 22, 24]).export(self.source)
        self.plan = jc.draft_plan("human")
        self.plan.update(mode="parts", joints=[], objects=[dict(
            id="a", name="body", file="outputs/original.stl", size=[20,22,24], center=[0,0,0], group="Core")])

    def edit(self, op, **kwargs):
        return editor.apply(dict(plan=self.plan, root=str(self.root), out=str(self.out),
                                 edit=dict(op=op, **kwargs)))

    def test_plane_and_roll(self):
        original = self.source.read_bytes()
        self.edit("plane", id="a", point=[0,0,0], normal=[0,0,1], connector="hinge")
        children = self.plan["objects"]
        self.assertAlmostEqual(sum(jb.load(self.root/o["file"]).volume for o in children), 20*22*24)
        self.edit("joint_transform", id="j1", degrees=[0,0,90], size_mm=8)
        report = {}
        _, _, notes = ja.assemble(self.plan, self.root, placements=report)
        self.assertEqual(notes, [])
        np.testing.assert_allclose(report["j1"][0]["motion_axis"], [0,1,0], atol=1e-7)
        self.assertEqual(self.source.read_bytes(),original)

    def test_angled_cut_and_pin(self):
        self.plan["joints"] = [dict(id="j1", object="body", kind="note", pin_mm=[0,1,3])]
        self.edit("plane", id="a", normal=[1,1,1], point=[0,0,0])
        self.assertEqual(self.plan["joints"][0]["object"],self.plan["objects"][0]["name"])
        self.assertTrue(all(jb.load(self.root/o["file"]).is_volume for o in self.plan["objects"]))

    def test_mirror_and_scale(self):
        self.edit("plane", id="a", point=[0,0,0], normal=[1,0,0])
        a,b=self.plan["objects"]
        self.edit("transform", id=a["id"], mirror=True, partner=b["id"], move=[2,0,0], scale=[1,1.5,1])
        self.assertEqual((a["center"][0],b["center"][0]), (7,-7))
        self.assertEqual(a["size"],[10,33,24])
        self.edit("plane",id=a["id"],mirror=True,partner=b["id"],normal=[1,0,0],point=[6,0,0])
        self.assertEqual(len(self.plan["objects"]),4)

    def test_surface_preview(self):
        e=jc.make_entry(1,"test","body","hinge","north")
        e["pin_mm"]=[0,11,0]
        self.plan["joints"]=[e]
        self.edit("joint_transform", id="j1", degrees=[25,0,35])
        mesh=jb.load(self.source)
        pieces=jb.draft_joint_parts(self.plan,{"body":mesh})
        _, mates, _=jb.attach(mesh,[e])
        np.testing.assert_allclose(pieces[1][1].bounds,mates[0].bounds)

    def test_history_and_failed_cut(self):
        import joint_plan
        from memory import MemoryStore
        with patch.dict(os.environ, U1_ROOT=str(self.root), U1_MEMORY_DB=str(self.root/"memory.sqlite"),
                        U1_ARTIFACT_DIR=str(self.root/"artifacts")):
            job=MemoryStore().create_job("test")
            joint_plan.save_plan(job,self.plan)
            def run(op,**kw):
                return joint_plan.edit_plan(job,dict(op=op,**kw))[0]
            with self.assertRaises(ValueError):
                run("plane",id="a",normal=[1,0,0],point=[100,0,0])
            self.assertEqual(joint_plan.load_plan(job)["revision"],1)
            self.assertEqual(run("transform",id="a",move=[4,0,0])["objects"][0]["center"][0],4)
            with self.assertRaises(ValueError):
                run("transform",id="a",revision=1)
            self.assertEqual(run("undo")["objects"][0]["center"][0],0)
            self.assertEqual(run("redo")["objects"][0]["center"][0],4)

    def test_prototype(self):
        import torso_frame
        torso=trimesh.creation.box([40,24,58])
        for preset in torso_frame.PRESETS:
            with self.subTest(preset=preset):
                result=torso_frame.generate(torso,dict(height=177.8,preset=preset,origin=[0,0,0]),self.root,self.out)
                self.assertEqual(result["report"]["warnings"],[])
                self.assertEqual(result["report"]["shell_count"],6)
                self.assertTrue(all((self.root/p).is_file() for p in result["files"]))

    def test_reinforced_frames(self):
        from frame_profiles import catalog
        from torso_frame import core
        profiles = catalog()
        self.assertEqual(len(profiles), 8)
        for preset, sizes in profiles.items():
            with self.subTest(preset=preset):
                self.assertTrue(all(a>b for a,b in zip(sizes["armored"],sizes["standard"])))
                base, _, _, levels = core(preset,177.8,.25)
                armor, _, _, reinforced_levels = core(preset,177.8,.25,True)
                self.assertEqual(levels, reinforced_levels)
                for name in ("pelvis","abdomen","chest"):
                    self.assertGreater(armor[name].val().Volume(),base[name].val().Volume())
                self.assertEqual(armor["pin"].val().BoundingBox().zmin,base["pin"].val().BoundingBox().zmin)

    def test_adaptive_schedule(self):
        from slice_frames import schedule
        for armor in (False, True):
            for label, height in (("core",21),("panels",10)):
                values = list(map(float,schedule(label,armor,height).split(";")))
                self.assertTrue(all(a<b for a,b in zip(values[::2],values[2::2])))
                self.assertEqual(max(values[1::2]), .24 if label=="core" else .16)
                self.assertEqual(min(values[1::2]), .12 if label=="core" else .10)
