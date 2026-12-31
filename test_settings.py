"""Checks for the shared generation settings and their use by each backend."""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import gen_settings as gs
import image_service
import mini_pipeline


class Settings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        env = patch.dict(os.environ, {"U1_SETTINGS": str(self.dir / "s.json")})
        env.start()
        self.addCleanup(env.stop)

    def test_defaults_leave_behavior_alone(self):
        self.assertEqual(gs.llm_params(), {"temperature": 0.2})
        self.assertEqual(gs.llm_params("brief"), {"temperature": 0.3})
        self.assertEqual(gs.pick_seed("image", "seed"), 42)
        self.assertEqual(gs.pick_seed("image", "seed", 42, advance=True), 43)
        self.assertEqual(image_service.flux_options()["steps"], 4)
        self.assertEqual(image_service.flux_options(img2img=True)["steps"], 10)
        self.assertIsNone(image_service.flux_options(img2img=True)["denoise"])
        self.assertEqual(image_service.flux_options(img2img=True)["denoise_default"], 0.4)
        self.assertEqual(image_service.flux_options()["guidance"], {})
        self.assertEqual(mini_pipeline.triposr_grid(384), 384)

    def test_validation_and_presets(self):
        for bad in ({"llm": {"temperature": 9}}, {"llm": {"nope": 1}}, {"x": {}}, {"image": {"width": 500}}, {"llm": {"max_turns": "nan"}}):
            with self.assertRaises(ValueError):
                gs.save(bad)
        for preset in gs.PRESETS.values():
            gs.save(preset, replace=True)
        gs.save({"llm": {"temperature": 0.2}}, replace=True)
        self.assertEqual(gs.overrides("llm"), {})
        gs.path().write_text("{broken")
        self.assertEqual(gs.get("llm", "max_turns"), 10)

    def test_llm_params(self):
        gs.save({"llm": {"temperature": 0.9, "top_k": 20, "max_tokens": 512, "llm_seed": 7}})
        self.assertEqual(gs.llm_params(), {"temperature": 0.9, "top_k": 20, "max_tokens": 512, "seed": 7})
        self.assertNotIn("top_k", gs.llm_params(remote=True))

    def test_seeds_and_3d(self):
        gs.save({"image": {"seed": 5, "seed_mode": "fixed"}, "recon": {"triposr_resolution": 448},
                 "parts": {"steps": 20, "cfg": 5, "tokens": 512, "octree": 1024, "seed": 9}})
        self.assertEqual(gs.pick_seed("image", "seed", 8, advance=True), 5)
        self.assertEqual(mini_pipeline.triposr_grid(256), 448)
        self.assertEqual(mini_pipeline.partcrafter_args(256), {"num_tokens": 512, "dense_octree_depth": 9,
                         "hierarchical_octree_depth": 10, "num_inference_steps": 20, "guidance_scale": 5.0, "seed": 9})

    def test_flux_receives_settings(self):
        calls = []

        class Gen:
            def __init__(self, _): pass
            def manual_seed(self, s): return s

        def pipe(prompt, **kw):
            calls.append(kw)
            return types.SimpleNamespace(images=[types.SimpleNamespace(save=lambda _: None)])

        gs.save({"image": {"width": 768, "height": 512, "steps": 6, "cfg": 2.5, "negative": "blurry"}})
        with patch.dict(sys.modules, {"torch": types.SimpleNamespace(Generator=Gen)}), \
                patch.object(image_service, "txt2img_pipeline", return_value=pipe):
            image_service.generate_diffusers("owl", self.dir / "a.png")
        kw = calls[0]
        self.assertEqual((kw["width"], kw["height"], kw["num_inference_steps"], kw["true_cfg_scale"], kw["negative_prompt"]),
                         (768, 512, 6, 2.5, "blurry"))


if __name__ == "__main__":
    unittest.main()
