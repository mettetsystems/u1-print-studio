import os
import unittest
from unittest.mock import patch

from gpu_assign import assign, find_5090, route, sufficient
from mini_pipeline import craft_pipeline, status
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

    def test_partcrafter_writes_plain_upright_parts(self):
        import tempfile
        from pathlib import Path
        import trimesh
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "kit"
            src.mkdir()
            trimesh.creation.box(extents=[1, 3, 1]).export(str(src / "part_00.glb"))
            head = trimesh.creation.box(extents=[1, 1, 1])
            head.apply_translation([0, 2, 0])
            head.export(str(src / "part_01.glb"))
            image, recon = root / "a.png", root / "a.stl"
            image.write_bytes(b"png")
            recon.write_bytes(b"stl")
            with patch.dict(os.environ, {"U1_ROOT": tmp}):
                folder, n = __import__("asset_names").next_generation_folder("job", "Knight")
                report = {"folder": str(folder), "generation": n, "job_id": "job", "project_name": "Knight",
                          "stages": {"image": {"file": str(image)}, "recon": {"file": str(recon)}}}
                with patch("mini_pipeline.status", return_value={"route": {"path": "text-image-3d"}}), \
                        patch("mini_pipeline.assign", return_value={"parts": {}}), \
                        patch("mini_pipeline.craft_parts", return_value=src):
                    first = craft_pipeline(report, 100, 2)
                    second = craft_pipeline(first, 100, 2)
            parts = first["stages"]["parts"]
            self.assertNotIn("joints", parts)
            self.assertNotIn("cuts", parts)
            self.assertEqual([Path(p).name for p in parts["files"]], ["Knight-01-part_00.stl", "Knight-01-part_01.stl"])
            self.assertGreater(trimesh.load(parts["files"][1]).bounds[0][2], 70)
            self.assertEqual(second["generation"], 2)
            self.assertTrue(Path(parts["files"][0]).is_file())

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
        self.assertIn("progress", report)
        self.assertEqual(report["progress"]["phase"], "idle")
        self.assertIn("hold", __import__("inspect").signature(image_service.generate).parameters)
        self.assertIn("drafts", __import__("inspect").signature(image_service.generate).parameters)
        self.assertIn("elapsed", image_service.live_progress())
        source = __import__("inspect").getsource(image_service)
        self.assertNotIn("from_pipe", source)
        self.assertIn("FluxImg2ImgPipeline(", __import__("inspect").getsource(image_service.img2img_pipeline))
        self.assertIn("transformer=PIPE.transformer", source)

    def test_flux_refuses_to_start_when_host_memory_is_low(self):
        with patch.object(image_service, "host_memory", return_value={"available_mb": 512, "swap_free_mb": 0}):
            try:
                image_service.ensure_memory(need_load=True)
                raise AssertionError("loaded Flux with too little system memory")
            except RuntimeError as exc:
                self.assertIn("Not enough system memory for Flux", str(exc))
        with patch.object(image_service, "host_memory", return_value={"available_mb": 1024, "swap_free_mb": 0}):
            try:
                image_service.ensure_memory(need_load=False)
                raise AssertionError("started a Flux draft with too little system memory")
            except RuntimeError as exc:
                self.assertIn("Not enough system memory for Flux", str(exc))

    def test_flux_unloads_when_weights_leave_bf16_or_rss_is_high(self):
        class FakeWeight:
            dtype = "float32"

        class FakeModule:
            def parameters(self):
                yield FakeWeight()

        class FakePipe:
            transformer = FakeModule()

        try:
            image_service.ensure_bf16(FakePipe())
            raise AssertionError("kept float32 Flux weights")
        except RuntimeError as exc:
            self.assertIn("cast to", str(exc))
        with patch.object(image_service, "process_rss_mb", return_value=50000):
            try:
                image_service.ensure_rss()
                raise AssertionError("kept Flux after RSS exceeded the limit")
            except RuntimeError as exc:
                self.assertIn("system memory", str(exc))

    def test_developer_mode_uses_smaller_drafts(self):
        from u1_dev import chat_alias, draft_count, enabled, image_size
        with patch.dict(os.environ, {"U1_DEV": "1", "U1_DRAFT_COUNT": ""}, clear=False):
            self.assertTrue(enabled())
            self.assertEqual(chat_alias(), "Qwen2.5-7B-Instruct")
            self.assertEqual(image_size(), 512)
            self.assertEqual(draft_count(), 3)
        with patch.dict(os.environ, {"U1_DEV": "0", "U1_DRAFT_COUNT": ""}, clear=False):
            self.assertFalse(enabled())
            self.assertEqual(chat_alias(), "Qwen3-32B-Q4_K_M")
            self.assertEqual(image_size(), 896)
            self.assertEqual(draft_count(), 3)
        from u1_dev import clamp_draft_count, clamp_mesh_detail
        self.assertEqual(clamp_draft_count(0), 1)
        self.assertEqual(clamp_draft_count(9), 6)
        self.assertEqual(clamp_mesh_detail(100), 128)
        self.assertEqual(clamp_mesh_detail(400), 384)
        self.assertEqual(clamp_mesh_detail(512), 512)
        from mini_pipeline import partcrafter_detail
        self.assertEqual(partcrafter_detail(384)["num_tokens"], 2048)
        self.assertEqual(partcrafter_detail(512)["hierarchical_octree_depth"], 10)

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

    def test_interrupted_pipeline_jobs_are_failed_on_restart(self):
        from pipeline_service import repair_interrupted_jobs
        jobs = {
            "a": {"state": "drafting"},
            "b": {"state": "awaiting_approval"},
            "c": {"state": "running"},
            "d": {"state": "awaiting_mesh"},
            "e": {"state": "reconstructing"},
            "f": {"state": "crafting"},
        }
        self.assertTrue(repair_interrupted_jobs(jobs))
        self.assertEqual(jobs["a"]["state"], "failed")
        self.assertEqual(jobs["b"]["state"], "awaiting_approval")
        self.assertEqual(jobs["c"]["error"], "Interrupted by service shutdown")
        self.assertEqual(jobs["d"]["state"], "awaiting_mesh")
        self.assertEqual(jobs["e"]["state"], "failed")
        self.assertEqual(jobs["f"]["state"], "failed")

    def test_partcrafter_launch_includes_vendor_src(self):
        source = __import__("inspect").getsource(__import__("mini_pipeline").craft_parts)
        self.assertIn('merged_env["PYTHONPATH"]', source)
        self.assertIn("str(vendor)", source)
        finish = __import__("inspect").getsource(__import__("mini_pipeline").finish_pipeline)
        self.assertIn("reconstruct_pipeline", finish)
        self.assertIn("craft_pipeline", finish)
        recon = __import__("inspect").getsource(__import__("mini_pipeline").reconstruct_pipeline)
        self.assertNotIn("craft_parts", recon)
        parts = __import__("inspect").getsource(__import__("mini_pipeline").craft_pipeline)
        self.assertIn("Review the reconstructed mesh before PartCrafter", parts)
        self.assertIn("num_parts=9", parts)
        self.assertIn("Use 1 to 16 parts", parts)

    def test_project_assets_use_name_and_generation_count(self):
        import tempfile
        from pathlib import Path
        from asset_names import next_generation_folder, project_folder, project_slug
        self.assertEqual(project_slug("Owl figurine"), "Owl-figurine")
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"U1_ROOT": tmp}):
                folder = project_folder("job1", "Owl figurine")
                self.assertEqual(folder, Path(tmp) / "outputs" / "Owl-figurine")
                first, n1 = next_generation_folder("job1", "Owl figurine")
                second, n2 = next_generation_folder("job1", "Owl figurine")
                self.assertEqual(n1, 1)
                self.assertEqual(n2, 2)
                self.assertEqual(first.name, "Owl-figurine-01")
                self.assertEqual(second.name, "Owl-figurine-02")
                other = project_folder("job2", "Owl figurine")
                self.assertEqual(other.name, "Owl-figurine-2")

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
