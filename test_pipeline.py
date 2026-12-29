import os
import unittest
from unittest.mock import patch

from gpu_assign import assign, find_5090, route, sufficient
from mini_pipeline import propose_joints, status
from prompts import catalog, chat_system, image_prompt
import image_service


class Tests(unittest.TestCase):
    def test_assign_prefers_larger_gpu_for_image_and_parts(self):
        gpus = [
            {"index": "0", "name": "NVIDIA GeForce RTX 2070", "uuid": "GPU-2070", "memory_mb": 8192},
            {"index": "1", "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-5090", "memory_mb": 32607},
        ]
        chosen = assign(gpus)
        self.assertEqual(chosen["image"]["name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(chosen["parts"]["name"], "NVIDIA GeForce RTX 5090")
        self.assertEqual(chosen["recon"]["name"], "NVIDIA GeForce RTX 2070")
        self.assertTrue(sufficient(gpus))
        self.assertTrue(route(gpus, ready=True)["path"] == "text-image-3d")
        self.assertTrue(route(gpus, ready=False)["path"] == "code-3d")

    def test_small_gpu_uses_code_3d(self):
        gpus = [{"index": "0", "name": "NVIDIA GeForce RTX 2070", "uuid": "GPU-2070", "memory_mb": 8192}]
        self.assertFalse(sufficient(gpus))
        self.assertEqual(route(gpus, ready=True)["path"], "code-3d")
        self.assertEqual(route([], ready=True)["path"], "code-3d")
        self.assertIsNone(find_5090(gpus))
        self.assertEqual(find_5090([
            {"index": "0", "name": "NVIDIA GeForce RTX 2070", "uuid": "GPU-2070", "memory_mb": 8192},
            {"index": "1", "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-5090", "memory_mb": 32607},
        ])["uuid"], "GPU-5090")
        self.assertIsNone(find_5090([
            {"index": "1", "name": "NVIDIA GeForce RTX 5090", "uuid": "GPU-5090", "memory_mb": 8192},
        ]))

    def test_status_reports_setup_flags(self):
        report = status()
        self.assertIn("text_env", report)
        self.assertIn("partcrafter_env", report)
        self.assertIn("trellis_env", report)
        self.assertIn("recon_backends", report)
        self.assertIn("gpus", report)

    def test_joint_proposal_needs_nearby_parts(self):
        import trimesh
        left = trimesh.creation.box(extents=[20, 20, 20])
        right = trimesh.creation.box(extents=[20, 20, 20])
        right.apply_translation([18, 0, 0])
        far = trimesh.creation.box(extents=[10, 10, 10])
        far.apply_translation([80, 0, 0])
        joints = propose_joints([left, right, far], "pivot")
        pairs = {tuple(item["parts"]) for item in joints}
        self.assertIn((0, 1), pairs)
        self.assertNotIn((0, 2), pairs)

    def test_default_prompts_target_printable_models(self):
        prompts = catalog()
        self.assertIn("printable 3D model", prompts["chat"])
        self.assertIn("Flux draft", prompts["chat"])
        self.assertIn("reconstruction-ready", prompts["image"])
        text = image_prompt("a small owl figurine")
        self.assertIn("Subject: a small owl figurine", text)
        self.assertIn("millimeters", chat_system("skill body"))

    def test_gpu_coordinator_hands_off_qwen_and_flux(self):
        import gpu_coord
        calls = []

        def fake_switch(role):
            calls.append(role)
            return {"owner": role}

        with patch.object(gpu_coord, "_switch", side_effect=fake_switch), \
                patch.object(gpu_coord, "_acquire_file_lock"), \
                patch.object(gpu_coord, "_release_file_lock"), \
                patch.object(gpu_coord, "status", side_effect=lambda: {"owner": gpu_coord._ROLE or "idle"}):
            gpu_coord._DEPTH = 0
            gpu_coord._ROLE = ""
            with gpu_coord.occupy("flux"):
                self.assertEqual(gpu_coord._ROLE, "flux")
            self.assertEqual(calls, ["flux", "qwen"])
            self.assertEqual(gpu_coord._DEPTH, 0)

    def test_image_endpoint_starts_offloaded(self):
        report = image_service.status()
        self.assertTrue(report["service"])
        self.assertFalse(report["loaded"])
        self.assertIn(report["backend"], {"vllm", "diffusers"})
        self.assertIn("loras", report)

    def test_developer_mode_uses_smaller_drafts(self):
        from u1_dev import chat_alias, draft_count, enabled, image_size
        with patch.dict(os.environ, {"U1_DEV": "1"}, clear=False):
            self.assertTrue(enabled())
            self.assertEqual(chat_alias(), "Qwen2.5-7B-Instruct")
            self.assertEqual(image_size(), 512)
            self.assertEqual(draft_count(), 1)
        with patch.dict(os.environ, {"U1_DEV": "0"}, clear=False):
            self.assertFalse(enabled())
            self.assertEqual(chat_alias(), "Qwen3-32B-Q4_K_M")
            self.assertEqual(image_size(), 896)
            self.assertEqual(draft_count(), 3)

    def test_source_image_stays_in_project_folders(self):
        from image_service import resolve_source_image
        try:
            resolve_source_image("../README.md")
            raise AssertionError("accepted a source image outside the project")
        except ValueError:
            pass
        try:
            resolve_source_image("pod/index.html")
            raise AssertionError("accepted a non-image source")
        except ValueError:
            pass

    def test_lora_names_stay_local(self):
        from lora import resolve_lora, safe_lora_name
        self.assertEqual(safe_lora_name("../Genre Style.safetensors"), "Genre_Style.safetensors")
        try:
            safe_lora_name("notes.txt")
            raise AssertionError("accepted a non-LoRA file")
        except ValueError:
            pass
        try:
            resolve_lora("../secret.safetensors")
            raise AssertionError("resolved a LoRA outside the library")
        except (ValueError, FileNotFoundError):
            pass


if __name__ == "__main__":
    unittest.main()
