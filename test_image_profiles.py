"""Offline tests for per-project generation and telemetry."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from PIL import Image

import image_profiles as profiles
import image_service as service
import mini_pipeline


class Profiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.dict(service.STATE, model=profiles.SCHNELL, profile="auto", size=None, loaded=False))
        self.enterContext(patch.dict(service.PROGRESS))
        self.enterContext(patch.object(profiles, "installed", return_value=True))
        self.unload = self.enterContext(patch.object(service, "unload"))

    def test_switch_and_reuse(self):
        with patch.object(service.gen_settings, "overrides", return_value={"width": 768, "height": 512}):
            for profile, model, side in [("fast", profiles.KLEIN, 512), ("balanced", profiles.KLEIN, 1024),
                                         ("quality", profiles.QUALITY, 1024), ("legacy", profiles.SCHNELL, 1024)]:
                service.select_profile(profile)
                self.assertEqual(service.STATE["model"], model)
                opts = service.flux_options()
                self.assertEqual((opts["width"], opts["height"]), (side, side))
                self.assertEqual(service.generation_backend(), "diffusers")
            self.assertEqual(self.unload.call_count, 3)
            service.select_profile("auto")
            self.assertEqual(service.flux_options()["height"], 512)
            with self.assertRaises(ValueError):
                service.select_profile("../../untrusted")
            profiles.installed.return_value = False
            with self.assertRaisesRegex(RuntimeError, "PROFILE=quality"):
                service.select_profile("quality")

    def test_klein_draft_and_edit(self):
        torch, pipe = MagicMock(), MagicMock()
        torch.cuda.max_memory_allocated.return_value = 1234 * 2**20
        source = self.root / "source.png"
        Image.new("RGB", (32, 32)).save(source)
        with (patch.dict(sys.modules, torch=torch), patch.object(service, "PIPE", pipe),
              patch.object(service, "load"), patch.object(service, "reclaim_cuda"),
              patch.object(service, "ensure_bf16"), patch.object(service, "ensure_memory"),
              patch.object(service, "ensure_rss"), patch("gpu_coord.claim"), patch("gpu_coord.release"),
              patch.object(service, "resolve_source_image", side_effect=[None, source]),
              patch.object(service.gen_settings, "overrides", return_value={})):
            for edit in [False, True]:
                result = service.generate("spacer", self.root / "test.png", image_profile="fast")
                args = pipe.call_args.kwargs
                self.assertEqual(args["image"] is not None, edit)
                self.assertEqual((args["width"], args["guidance_scale"], args["num_inference_steps"]), (512, 1, 4))
                self.assertNotIn("strength", args)
                self.assertEqual(result["metrics"]["peak_vram_mib"], 1234)
                self.assertGreaterEqual(result["metrics"]["generation_seconds"], 0)
                self.assertIn("load_seconds", result["metrics"])
            self.assertEqual(torch.cuda.reset_peak_memory_stats.call_count, 2)

    def test_draft_report_retains_metrics(self):
        python = self.root / ".text/bin/python"
        python.parent.mkdir(parents=True)
        python.touch()
        with (patch.object(mini_pipeline, "ROOT", self.root), patch.object(mini_pipeline, "assign", return_value={"image": {}}),
              patch.object(mini_pipeline, "project_outputs", return_value=self.root), patch("urllib.request.urlopen") as request):
            request.return_value.__enter__.return_value.read.return_value = json.dumps({
                "file": "spacer.png", "profile": "balanced", "metrics": {"load_seconds": 2}}).encode()
            report = mini_pipeline.draft_reference("spacer", count=2, image_profile="balanced")
            self.assertEqual(json.loads(request.call_args.args[0].data)["image_profile"], "balanced")
            samples = report["stages"]["image"]["samples"]
            self.assertEqual([s["metrics"]["load_seconds"] for s in samples], [2, 2])
