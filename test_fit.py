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
        self.assertEqual(plan["fit_clearance"], 0.3)


if __name__ == "__main__":
    unittest.main()
