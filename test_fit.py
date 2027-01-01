"""CPU fit-check tests for PyBullet joint posing and the revision budget."""
import tempfile
import unittest
from pathlib import Path

import trimesh

import joint_fit


def _box(path, extents, center):
    mesh = trimesh.creation.box(extents=extents)
    mesh.apply_translation(center)
    mesh.export(path)
    return mesh


class FitCheck(unittest.TestCase):
    def pair(self, gap=0.25):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        files, frames = [], {}
        for name, x in [("base", 0), ("arm", 10+gap)]:
            path = root / f"{name}.stl"
            _box(path, (10, 10, 10), (x+100, 0, 0))
            files.append(str(path))
            frames[str(path)] = {"object": name, "shift": [100, 0, 0]}
        entry = {"id": "j1", "kind": "joint", "joint": "peg", "object": "base",
                 "child": "arm", "contact_mm": [5, 0, 0], "axis": [1, 0, 0]}
        return {"joints": [entry]}, {"files": files, "frames": frames}

    def test_recessed_template_torso(self):
        import joint_build as jb
        import joint_catalog as jc
        for height in (120, 177.8, 240):
            plan = jc.draft_plan("human figure", size_mm=height)
            notes = []
            bodies, hardware, seams = jb._template_torso(plan, .25, notes)
            self.assertEqual(notes, [])
            self.assertEqual(len(seams), 2)
            pin, = hardware["abdomen"]
            for name, solid in bodies.items():
                self.assertEqual(len(solid.decompose()), 1)
                mesh = jb.to_mesh(solid)
                self.assertTrue(mesh.is_volume)
                for dim in (0, 2):
                    self.assertGreater(pin.bounds[0, dim], mesh.bounds[0, dim])
                    self.assertLess(pin.bounds[1, dim], mesh.bounds[1, dim])
            for other in ("chest", "pelvis"):
                self.assertGreater(bodies["abdomen"].min_gap(bodies[other], 1), .2)

    def test_sculpted_torso_seams(self):
        import joint_catalog as jc
        import joint_assembly as ja
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = jc.draft_plan("human figure")
            parts = []
            for i, (x, w, bottom, top) in enumerate([
                    (0,20,90,135), (0,14,76,90), (0,17,60,76),
                    (0,10,135,158), (-10,7,0,60), (10,7,0,60)]):
                path = root / f"{i}.stl"
                mesh = _box(path, (2*w, 20, top-bottom), (x,0,(bottom+top)/2))
                lo, hi = mesh.bounds.tolist()
                parts.append(dict(name=str(i), file=path.name, lo=lo, hi=hi))
            jc.attach_parts(plan, parts)
            plan["joints"] = [e for e in plan["joints"] if e["name"] in ("torso", "waist")]
            self.assertEqual([e["joint"] for e in plan["joints"]], ["hinge", "ball"])
            for e in plan["joints"]:
                e["contact_mm"][:2] = [13, 9]
            records = {}
            bodies, hardware, notes = ja.assemble(plan, root, placements=records)
            self.assertEqual(notes, [])
            for e in plan["joints"]:
                record, = records[e["id"]]
                self.assertEqual(record["issues"], [])
                self.assertEqual(record["pivot_mm"][:2], [0, 0])
                self.assertLess(record["size_mm"], 8)
            self.assertEqual(len(hardware["torso"]), 1)
            self.assertTrue(bodies["abdomen"].is_volume)

    def test_no_external_fallback_for_oversize_torso(self):
        import joint_build as jb
        import joint_catalog as jc
        plan = jc.draft_plan("human figure")
        for entry in plan["joints"]:
            if jb.torso_joint(entry):
                entry["size_mm"] = 30
        notes = []
        bodies, hardware = jb.template_bodies(plan, notes)
        self.assertEqual(len(notes), 2)
        self.assertFalse(hardware["abdomen"])

    def test_continuous_flexure(self):
        import joint_assembly
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            objects = []
            for name, center in [('a', -8), ('b', 8)]:
                _box(root/(name+'.stl'), (10,7,16), (0,0,center))
                objects.append(dict(name=name, file=name+'.stl', size=[10,7,16]))
            entry = dict(id='flex', name='flex', kind='joint', joint='living_hinge', object='a',
                         child='b', size_mm=10, contact_mm=[0,0,0], axis=[0,0,1])
            plan = dict(objects=objects, joints=[entry])
            result = joint_assembly.write_assembly(plan, root, root/'build', 'test')
            self.assertEqual(len(result['print_parts']), 1)
            self.assertTrue(trimesh.load(result['print_parts'][0]).is_volume)
            report = joint_fit.check_build(plan, result)
            self.assertTrue(report['ok'], report)
            self.assertIn('flexure_review', report['joints'][0])

    def test_physics_and_cache(self):
        plan, result = self.pair()
        check = joint_fit.cached_check_build
        report = check(plan, result, .25, 1.24, 0)
        self.assertEqual(len(report["physics"]["poses"]), 3)
        self.assertEqual(report["physics"]["mass_g"], 2.48)
        self.assertEqual(report["joints"][0]["wall_mm"], [10., 10.])
        self.assertTrue(check(plan, result, .25, 1.24, 0)["cached"])
        self.assertIn("holding_torque", check(plan, result, .25, 1.24, .01)["joints"][0]["issues"])
        _box(result["files"][1], (10,10,10), (110.05,0,0))
        self.assertFalse(check(plan, result, .25, 1.24, 0)["ok"])

    def test_clearance_boundary_and_missing_engagement(self):
        for gap, expected in [(0.15, "below_clearance"), (0.25, None), (25, "detached_at_rest")]:
            with self.subTest(gap=gap):
                report = joint_fit.check_build(*self.pair(gap))
                self.assertEqual(report["ok"], expected is None, report)
                if expected:
                    self.assertIn(expected, report["joints"][0]["issues"])

    def test_no_tests_and_partial_build_are_incomplete(self):
        plan, result = self.pair()
        for joints in [[], [{"id": "pin", "kind": "joint", "joint": "ball", "object": "base"}]]:
            report = joint_fit.check_build({"joints": joints}, result)
            self.assertFalse(report["ok"])
            self.assertEqual((report["tested"], report["status"]), (0, "incomplete"))
        result["files"].pop()
        self.assertFalse(joint_fit.check_build(plan, result)["ok"])

    def test_mirrored_placement_and_invalid_axis(self):
        plan, result = self.pair()
        plan["joints"][0]["mirror"] = [{"contact_mm": [5, 1, 0], "axis": [0, 0, 0]}]
        report = joint_fit.check_build(plan, result)
        self.assertEqual(report["status"], "incomplete")
        self.assertEqual(report["tested"], 1)
        self.assertIn("invalid_frame", report["joints"][1]["issues"])
        plan["joints"][0]["mirror"][0]["axis"] = [1, 0, 0]
        result["placements"] = {"j1": [{"issues": []}, {"issues": ["build_failed"]}]}
        self.assertEqual(joint_fit.check_build(plan, result)["failed"], ["j1"])

    def test_two_mirrored_bodies_are_sampled_independently(self):
        plan, result = self.pair()
        plan["objects"] = [{"name": "base"}, {"name": "arm", "paired": True}]
        plan["joints"][0]["mirror"] = [{"contact_mm": [-5, 0, 0], "axis": [-1, 0, 0]}]
        right = trimesh.load(result["files"][1])
        left = right.copy().apply_translation([-20.5, 0, 0])
        trimesh.util.concatenate([left, right]).export(result["files"][1])
        report = joint_fit.check_build(plan, result)
        self.assertTrue(report["ok"], report)
        self.assertEqual(len({row["child"] for row in report["joints"]}), 2)
        plan["joints"][0]["mirror"][0]["contact_mm"] = [-100, 0, 0]
        report = joint_fit.check_build(plan, result)
        self.assertIn("remote_pivot", report["joints"][1]["issues"])

    def test_slider_moves_descendant_into_obstacle(self):
        plan, result = self.pair()
        plan["joints"][0]["joint"] = "slider"
        plan["joints"].append({"id": "j2", "kind": "joint", "joint": "peg", "object": "arm",
                               "child": "tip", "contact_mm": [15.25, 0, 0], "axis": [1, 0, 0]})
        for name, x in [("tip", 16.5), ("stop", 20)]:
            path = Path(result["files"][0]).with_name(name + ".stl")
            _box(path, (2, 2, 2), (x, 0, 0))
            result["files"].append(str(path))
            result["frames"][str(path)] = {"object": name}
        report = joint_fit.check_build(plan, result)
        row = report["joints"][0]
        self.assertEqual(row["issues"], ["assembly_collision"])
        self.assertEqual(row["collisions"], [{"moving": "tip", "fixed": "stop", "pose": ["slide", 0.0, 2.0]}])
        self.assertTrue(report["joints"][1]["ok"])

    def test_stock_alignment_and_bounded_correction(self):
        import manifold3d as md
        import joint_placement
        base = md.Manifold.cube([20]*3, True)
        arm = base.translate([0, 0, 20])
        def probe(x, axis=(0, 0, 1), child=arm):
            return joint_placement.inspect(base, child, [x, 0, 10], axis, 10, 0.25, suggest=True)
        self.assertEqual(probe(0)["stock_mm"], [20., 20.])
        self.assertIn("off_seam", probe(0, (0, 0, -1))["issues"])
        self.assertIn("oblique_axis", probe(0, (1, 0, 0.4))["issues"])
        thin = md.Manifold.cube([20, 20, 1], True).translate([0, 0, 10.5])
        self.assertIn("thin_stock", probe(0, child=thin)["issues"])
        edge = probe(7)
        self.assertIn("missing_rim_stock", edge["issues"])
        self.assertFalse(probe(edge["suggested_mm"][0])["issues"])
        entry = {"id": "j1", "source": "draft", "contact_mm": [7, 0, 10]}
        report = {"joints": [{"id": "j1", "placement": edge, "issues": edge["issues"]}]}
        self.assertTrue(joint_fit.revise({"joints": [entry]}, report, 0.25))
        self.assertEqual(entry["contact_mm"], edge["suggested_mm"])
        self.assertFalse(joint_fit.revise({"joints": [entry]}, report, 0.25))

    def test_revisions_leave_other_joints_and_target_unchanged(self):
        plan = {"joints": [{"id": "a", "pin_mm": [0, 0, 0]}, {"id": "b"}, {"id": "c", "source": "user"}]}
        rows = [{"id": name, "issues": ["below_clearance"]} for name in "abc"]
        self.assertTrue(joint_fit.revise(plan, {"joints": rows}, 0.25))
        self.assertNotIn("fit_clearance", plan)
        self.assertEqual([e.get("fit_clearance") for e in plan["joints"]], [None, 0.3, None])

    def test_budget_follows_part_count(self):
        plan = {"objects": [{"name": "a"}, {"name": "b"}, {"name": "c", "separate": True}]}
        self.assertEqual(joint_fit.part_budget(plan), 2)

    def test_separated_parts_pass_and_overlap_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = root / "left.stl"
            right = root / "right.stl"
            _box(left, (10, 10, 10), (0, 0, 0))
            _box(right, (10, 10, 10), (12, 0, 0))
            plan = {
                "objects": [{"name": "left"}, {"name": "right"}],
                "joints": [{"id": "j1", "kind": "joint", "joint": "peg", "object": "left",
                            "child": "right", "contact_mm": [5, 0, 0], "axis": [0, 0, 1]}],
            }
            clear = {
                "files": [str(left), str(right)],
                "frames": {str(left): {"object": "left", "shift": [0, 0, 0]},
                           str(right): {"object": "right", "shift": [0, 0, 0]}},
            }
            report = joint_fit.check_build(plan, clear, 0.25)
            self.assertTrue(report["ok"], report)
            _box(right, (10, 10, 10), (8, 0, 0))
            plan["joints"][0]["joint"] = "hinge"
            hit = joint_fit.check_build(plan, clear, 0.25)
            self.assertFalse(hit["ok"], hit)
            self.assertEqual(hit["failed"], ["j1"])

    def test_revise_skips_pinned_joints(self):
        plan = {"fit_clearance": 0.25, "joints": [{"id": "j1", "pin_mm": [1, 2, 3], "size_mm": 10}]}
        report = {"joints": [{"id": "j1", "ok": False, "pinned": True}]}
        self.assertFalse(joint_fit.revise(plan, report, 0.25))
        self.assertEqual(plan["fit_clearance"], 0.25)

    def test_revise_raises_clearance(self):
        plan = {"joints": [{"id": "j1", "size_mm": 10}]}
        report = {"joints": [{"id": "j1", "ok": False, "pinned": False}]}
        self.assertTrue(joint_fit.revise(plan, report, 0.25))
        self.assertEqual(plan["joints"][0]["fit_clearance"], 0.3)


if __name__ == "__main__":
    unittest.main()
