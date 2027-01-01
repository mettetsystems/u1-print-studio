# ---------------------------------------------------------------------------
# Role
# ---------------------------------------------------------------------------
# make test-cad joint tests. Covers orientation language, catalog icons and
# geometry, draft families, written guidance, project draft flow, pins,
# fitting every catalog joint between two cubes, and mirrored PartCrafter
# pairs.
#
# How it connects
# ---------------
# joint_catalog, joint_build, joint_icons, joint_assembly. pod/ is on
# sys.path for joint_plan, artifacts, memory. Temporary U1_ROOT / memory /
# artifact dirs isolate each project-flow test. Units: millimetres.
# ---------------------------------------------------------------------------
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import trimesh

import joint_build as jb
import joint_catalog as jc
from joint_icons import ICONS, icon_svg

sys.path.insert(0, str(Path(__file__).resolve().parent / "pod"))


class Orientation(unittest.TestCase):
    def test_directions(self):
        """Protects north +Y, east +X, 90 = +Z, 180 = -Z, rejection of 45,
        locate() on a 10 mm cube, and grid_offset that centres the cube on
        the 270 mm bed (135 - 5 = 130) with Z sitting on 0.
        """
        self.assertEqual(jc.direction_vector("northern"), (0, 1, 0))
        self.assertEqual(jc.direction_vector("Eastern"), (1, 0, 0))
        self.assertEqual(jc.direction_vector("", 90), (0, 0, 1))
        self.assertEqual(jc.direction_vector("north", "180°"), (0, 0, -1))
        with self.assertRaises(ValueError):
            jc.direction_vector("", 45)
        self.assertEqual(jc.locate([0, 0, 0], [10, 10, 10], [5, 10, 5])["cardinal"], "north")
        self.assertEqual(jc.locate([0, 0, 0], [10, 10, 10], [5, 5, 0])["vertical"], 180)
        self.assertEqual(jc.object_frame([0, 0, 0], [10, 10, 10])["grid_offset_mm"], [130, 130, 0])


class Catalog(unittest.TestCase):
    def test_every_joint_has_icon_and_geometry(self):
        """Protects a 1:1 icon map, SVG output, name resolution, non-empty
        solids at size 12 mm, single-component mates, and male/mate overlap
        volume under 0.5 mm^3.
        """
        self.assertEqual(set(ICONS), set(jc.JOINT_BY_ID))
        for joint in jc.JOINTS:
            self.assertIn("<svg", icon_svg(joint["id"]))
            self.assertEqual(jc.resolve_joint(joint["name"]), joint["id"])
            built = jb.build_joint(joint["id"], 12)
            pieces = [p for p in [built["male"], built["cut"], *built["mates"]] if p is not None]
            self.assertTrue(pieces)
            for piece in pieces:
                self.assertFalse(piece.is_empty(), joint["id"])
            for mate in built["mates"]:
                self.assertEqual(len(mate.decompose()), 1, joint["id"])
                if built["male"] is not None:
                    self.assertLess((built["male"] ^ mate).volume(), 0.5, joint["id"])

    def test_add_joint_lands_on_named_end(self):
        """Protects add_to_file placing a 10 mm ball on north, west, +Z, -Z
        of a 30 x 40 x 20 box so the mesh grows more than 3 mm past the
        original half-extent on that axis.
        """
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "box.stl"
            trimesh.creation.box(extents=[30, 40, 20]).export(str(src))
            for cardinal, vertical, axis, sign in (("north", None, 1, 1), ("west", None, 0, -1), ("", 90, 2, 1), ("", 180, 2, -1)):
                out = Path(tmp) / f"{cardinal}{vertical}.stl"
                jb.add_to_file(src, out, "ball", cardinal, vertical, 10)
                bounds = trimesh.load(str(out)).bounds
                half = [15, 20, 10][axis]
                self.assertGreater(bounds[1][axis] if sign > 0 else -bounds[0][axis], half + 3)


class Drafting(unittest.TestCase):
    def test_families(self):
        """Protects classify/body_plan mapping of sample phrases, and that
        every drafted joint names objects that exist in the plan.
        """
        cases = {"armored knight": "biped", "robotic arm": "arm", "a wolf": "quadruped", "an eagle": "bird",
                 "snake": "serpent", "tank": "vehicle", "t-rex": "theropod", "cat girl warrior": "biped"}
        for text, plan in cases.items():
            draft = jc.draft_plan(text)
            self.assertEqual(draft["body_plan"], plan, text)
            names = {o["name"] for o in draft["objects"]}
            for e in draft["joints"]:
                self.assertIn(e["object"], names)
                self.assertIn(e["child"], names)

    def test_guidance(self):
        """Protects apply_guidance: two clauses add a north swivel and an
        east horn on the head; knees become ratchet; west ankle is removed;
        a magnet at 180 degrees is stored; unrelated text is returned missed.
        """
        plan = jc.draft_plan("knight")
        changes, missed = jc.apply_guidance(plan, "The north end of the head needs a swivel joint, while the eastern side needs a horn added.")
        self.assertEqual(missed, [])
        self.assertEqual(len(changes), 2)
        self.assertEqual((plan["joints"][-2]["object"], plan["joints"][-2]["joint"], plan["joints"][-2]["cardinal"]), ("head", "swivel", "north"))
        self.assertEqual((plan["joints"][-1]["object"], plan["joints"][-1]["add"], plan["joints"][-1]["cardinal"]), ("head", "horn", "east"))
        jc.apply_guidance(plan, "change the knees to ratchet")
        self.assertEqual({e["joint"] for e in plan["joints"] if "knee" in e["name"]}, {"ratchet"})
        jc.apply_guidance(plan, "remove the west ankle")
        self.assertNotIn("west ankle", [e["name"] for e in plan["joints"]])
        jc.apply_guidance(plan, "add a magnet to the pelvis at 180 degrees")
        self.assertEqual(plan["joints"][-1]["vertical"], 180)
        self.assertEqual(jc.apply_guidance(plan, "make it cooler")[1], ["make it cooler"])

    def test_project_flow(self):
        """Protects ensure_draft skipping non-articulation text, creating an
        animorphic dragon preview, ignoring a second request, applying a
        fake model edit, building the head near bed centre 135 mm, then
        switching to a 3-part draft with 2 joints after record_parts.
        """
        import joint_plan
        from artifacts import record_parts
        from memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {"U1_ROOT": tmp, "U1_MEMORY_DB": str(root / "m.sqlite"), "U1_ARTIFACT_DIR": str(root / "a")}
            with patch.dict(os.environ, env):
                job = MemoryStore().create_job("Dragon")
                self.assertIsNone(joint_plan.ensure_draft(job, "make a box"))
                plan = joint_plan.ensure_draft(job, "an articulated dragon")
                self.assertEqual(plan["family"], "animorphic")
                self.assertTrue((root / plan["preview"]).is_file())
                self.assertIsNone(joint_plan.ensure_draft(job, "more joints"))
                fake = lambda _: '[{"op":"update","id":"j1","joint":"universal"}]'
                plan, changes, missed = joint_plan.guide(job, "looser up front", complete=fake)
                self.assertEqual((plan["joints"][0]["joint"], missed), ("universal", []))
                built = joint_plan.build(job, "head")
                center = trimesh.load(str(root / built["files"][0])).bounds.mean(0)
                self.assertAlmostEqual(center[0], 135, 1)
                self.assertAlmostEqual(center[1], 135, 1)

                files = []
                for i in range(3):
                    mesh = trimesh.creation.box(extents=[20, 20, 20])
                    mesh.apply_translation([0, i * 20, 10])
                    rel = f"outputs/Dragon/run/Dragon-01-part_{i:02d}-384.stl"
                    (root / rel).parent.mkdir(parents=True, exist_ok=True)
                    mesh.export(str(root / rel))
                    files.append(rel)
                record_parts(job, files)
                plan = joint_plan.create_draft(job)
                self.assertEqual((plan["mode"], len(plan["joints"])), ("parts", 2))
                self.assertIn("Joint draft", joint_plan.context(job))

    def test_pins(self):
        """Protects add_pin requiring a parseable joint note, recording a
        10 mm east ball, growing the built mesh on +X, updating the same
        pin id to a hinge at 90, and apply_edit to west clearing vertical.
        """
        import joint_plan
        from memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs").mkdir()
            trimesh.creation.box(extents=[40, 40, 20]).export(str(root / "inputs/block.stl"))
            env = {"U1_ROOT": tmp, "U1_MEMORY_DB": str(root / "m.sqlite"), "U1_ARTIFACT_DIR": str(root / "a")}
            with patch.dict(os.environ, env):
                job = MemoryStore().create_job("Pins")
                with self.assertRaises(ValueError):
                    joint_plan.add_pin(job, {"file": "inputs/block.stl", "point": [20, 5, 0], "note": "something"})
                self.assertIsNone(joint_plan.load_plan(job))
                plan, _, pin = joint_plan.add_pin(job, {"file": "inputs/block.stl", "point": [20, 5, 0],
                                                        "note": "ball joint facing east, 10 mm", })
                self.assertEqual((pin["joint"], pin["cardinal"], pin["size_mm"], len(plan["joints"])), ("ball", "east", 10, 1))
                self.assertIn("facing east", joint_plan.context(job))
                built = joint_plan.build(job)
                out = built["files"][0]
                printable = built["plan"]["print_parts"]
                self.assertEqual(len(printable), 2)
                self.assertTrue(all((root / f).is_file() for f in printable))
                self.assertEqual(sum(len(trimesh.load(root / f).faces) for f in printable),
                                 len(trimesh.load(root / out).faces))
                shift = built["plan"]["frames"][out]["shift"]
                mesh = trimesh.load(str(root / out))
                self.assertGreater(mesh.bounds[1][0], 20 + shift[0] + 5)
                moved = [v + s for v, s in zip([0, 0, 10], shift)]
                plan, _, again = joint_plan.add_pin(job, {"id": pin["id"], "file": out, "point": moved, "joint": "hinge", "vertical": 90})
                self.assertEqual((again["id"], again["pin_mm"], again["vertical"], len(plan["joints"])), (pin["id"], [0, 0, 10], 90, 1))
                jc.apply_edit(plan, {"op": "update", "id": pin["id"], "cardinal": "west"})
                self.assertEqual((plan["joints"][0]["cardinal"], plan["joints"][0]["vertical"]), ("west", None))
                jc.apply_edit(plan, {"op": "update", "id": pin["id"], "size_mm": 8})
                jc.apply_edit(plan, {"op": "update", "id": pin["id"], "size_mm": 12})
                self.assertEqual(plan["joints"][0]["size_mm"], 12)
                jc.apply_edit(plan, {"op": "update", "id": pin["id"], "size_mm": None})
                self.assertIsNone(plan["joints"][0]["size_mm"])
                jc.apply_edit(plan, {"op": "update", "id": pin["id"], "position_mm": [2, 4, 11]})
                self.assertEqual(plan["joints"][0]["pin_mm"], [2, 4, 11])


def figure(folder):
    """A blocky figure whose limbs come in mirrored pairs, as PartCrafter often makes them."""
    # Inputs: folder Path. Outputs: list of STL basenames.
    # Side effects: writes seven STLs. Pair meshes concatenate two boxes
    # mirrored across X so attach_parts can keep one joint for both sides.
    # Units: millimetres. Heights place torso, head, pelvis, legs, arms.
    def block(size, at):
        m = trimesh.creation.box(extents=size)
        m.apply_translation(at)
        return m
    pair = lambda size, x, z: trimesh.util.concatenate([block(size, [-x, 0, z]), block(size, [x, 0, z])])
    parts = [block([40, 24, 50], [0, 0, 115]), block([20, 20, 22], [0, 0, 151]), block([36, 22, 20], [0, 0, 80]),
             pair([14, 16, 40], 10, 50), pair([12, 14, 30], 10, 15), pair([12, 14, 30], 26, 122), pair([11, 12, 28], 26, 93)]
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i, m in enumerate(parts):
        m.export(str(folder / f"Hero-01-part_{i:02d}.stl"))
        out.append(f"Hero-01-part_{i:02d}.stl")
    return out


class Assembly(unittest.TestCase):
    def test_every_joint_fits_between_two_parts(self):
        """Protects fit_joint for every catalog id on two 30 mm cubes
        stacked on Z. Each returned half must keep volume above 10000 mm^3
        so the pocket did not destroy the parent or child.
        """
        import joint_assembly as ja
        lower = jb.M.cube((30, 30, 30), True).translate((0, 0, -15))
        upper = jb.M.cube((30, 30, 30), True).translate((0, 0, 15))
        for kind in jc.JOINT_BY_ID:
            a, b, _ = ja.fit_joint(lower, upper, kind, [0, 0, 0], [0, 0, 1], 10)
            self.assertGreater(a.volume(), 10000, kind)
            self.assertGreater(b.volume(), 10000, kind)

    def test_first_draft_keeps_pairs_and_applies_pins_together(self):
        """Protects draft_for_parts on the 7-part figure: 7 objects, 4
        mirrored joints, apply_pins all-or-nothing, note pins, split of a
        pair to 8 objects, two pin_mm entries, assembly STL plus 8 parts.
        """
        import joint_plan
        from artifacts import record_parts
        from memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {"U1_ROOT": tmp, "U1_MEMORY_DB": str(root / "m.sqlite"), "U1_ARTIFACT_DIR": str(root / "a")}
            with patch.dict(os.environ, env):
                job = MemoryStore().create_job("Hero knight")
                names = figure(root / "outputs/Hero-knight/Hero-knight-01")
                record_parts(job, [f"outputs/Hero-knight/Hero-knight-01/{n}" for n in names])
                plan = joint_plan.draft_for_parts(job)
                self.assertIsNone(joint_plan.draft_for_parts(job))
                self.assertEqual(len(plan["objects"]), 7)
                self.assertGreater(len(plan["scene"]), 7)
                self.assertEqual([part["name"] for part in plan["scene"][:7]], [obj["name"] for obj in plan["objects"]])
                self.assertTrue(all(part["group"] == "Hardware" for part in plan["scene"][7:]))
                self.assertEqual(sum(1 for e in plan["joints"] if e.get("mirror")), 4)
                self.assertIn("head", [o["name"] for o in plan["objects"]])
                self.assertGreater(len({o["group"] for o in plan["objects"]}), 2)
                view = plan["preview"]
                with self.assertRaises(ValueError):
                    joint_plan.apply_pins(job, [{"file": view, "point": [0, -12, 115], "joint": "ball"},
                                                {"file": view, "point": [0, 0, 162], "joint": "note"}])
                self.assertEqual(len(joint_plan.load_plan(job)["joints"]), 6)
                plan, changes, pins = joint_plan.apply_pins(job, [
                    {"file": view, "point": [0, -12, 115], "object": "torso", "joint": "magnet", "cardinal": "south"},
                    {"file": view, "point": [0, 0, 162], "object": "head", "joint": "note", "note": "flatten the crown"}])
                self.assertEqual([p["kind"] for p in pins], ["joint", "note"])
                self.assertIn("flatten the crown", joint_plan.context(job))
                paired = next(o["name"] for o in plan["objects"] if o["paired"])
                plan, changes, _ = joint_plan.guide(job, f"split {paired}")
                self.assertEqual(len(plan["objects"]), 8)
                self.assertEqual(sum(1 for e in plan["joints"] if e.get("pin_mm")), 2)
                built = joint_plan.build(job)
                self.assertEqual(built["plan"]["preview"], built["files"][0])
                self.assertTrue(built["files"][0].endswith("-assembly.stl"))
                self.assertEqual(len(built["files"]), 9)
                report = built["fit"]
                self.assertTrue((root / report["path"]).is_file())
                self.assertEqual(len(report["joints"]), sum(1 + len(e.get("mirror", []))
                                 for e in plan["joints"] if e["kind"] == "joint"))
                self.assertTrue(any(row["placement"].get("stock_mm") for row in report["joints"]))
                self.assertGreater(report["tested"], 0)
                parts = built["plan"]["print_parts"]
                self.assertEqual(sum(f.endswith("-body.stl") for f in parts), 8)
                self.assertTrue(all("/print-parts/" in f and (root / f).is_file() for f in parts))


class AgentSettings(unittest.TestCase):
    def test_turns_and_sampling_reach_the_agent(self):
        import asyncio
        import agent
        import gen_settings
        from memory import MemoryStore
        sent = []

        def fake(_endpoint, payload):
            sent.append({**payload, "system": payload["messages"][0]["content"]})
            return {"choices": [{"message": {"tool_calls": [{"id": "1", "function": {"name": "memory_read", "arguments": "{}"}}]}}]}

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"U1_SETTINGS": tmp + "/s.json"}), \
                patch.object(agent, "gpu_session"), patch.object(agent, "post_chat", fake), patch.object(agent, "build_system", return_value="sys"):
            gen_settings.save({"llm": {"max_turns": 3, "temperature": 0.7, "system_extra": "Be terse."}})
            store = MemoryStore(Path(tmp) / "m.sqlite")
            job = store.create_job("t")
            out = asyncio.run(agent._chat_turns({"model": "m"}, store, job, "q", [{"role": "system"}, {"role": "user"}], [], [], True, []))
        self.assertEqual(len(sent), 3)
        self.assertEqual(sent[0]["temperature"], 0.7)
        self.assertIn("Be terse.", sent[0]["system"])
        self.assertIn("limit of 3", out["reply"])


if __name__ == "__main__":
    unittest.main()
