import unittest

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
        self.assertIn("reconstruction-ready", prompts["image"])
        text = image_prompt("a small owl figurine")
        self.assertIn("Subject: a small owl figurine", text)
        self.assertIn("millimeters", chat_system("skill body"))

    def test_image_endpoint_starts_offloaded(self):
        report = image_service.status()
        self.assertTrue(report["service"])
        self.assertFalse(report["loaded"])
        self.assertIn(report["backend"], {"vllm", "diffusers"})


if __name__ == "__main__":
    unittest.main()
