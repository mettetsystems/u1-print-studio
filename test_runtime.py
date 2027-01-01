"""CPU-only failure injection for job scheduling, GPU handoffs and dashboard polling."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, patch

import gpu_coord
import image_service
import mini_pipeline
import pipeline_service as service
from stage_runtime import run_stage


class RuntimeCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "jobs.sqlite3"

    def scheduler(self):
        store = service.JobStore(self.path)
        self.addCleanup(store.db.close)
        pool = ThreadPoolExecutor(1)
        self.addCleanup(pool.shutdown)
        return service.Scheduler(store, pool)


class Recovery(RuntimeCase):
    def test_full_success_and_failure_survive_restart(self):
        scheduler = self.scheduler()
        with patch.object(service, "run_pipeline", side_effect=[{"file": "mesh"}, ValueError("invalid")]):
            a, b = [scheduler.submit("", "new", {"filename": "sample.png"})[0]["id"] for _ in range(2)]
            scheduler.pool.shutdown()
        reopened = self.scheduler().store
        self.assertEqual(reopened.get(a)["state"], "done")
        self.assertEqual(reopened.get(a)["report"]["file"], "mesh")
        self.assertEqual(reopened.get(b)["error"], "invalid")

    def test_legacy_recovery_once(self):
        legacy = self.path.with_suffix(".json")
        legacy.write_text(json.dumps({"a": {"id": "a", "state": "crafting"},
                                      "b": {"id": "b", "state": "awaiting_mesh"}}))
        store = self.scheduler().store
        self.assertEqual(store.get("a")["state"], "failed")
        self.assertEqual(store.get("b")["state"], "awaiting_mesh")
        store.save(dict(id="a", state="done"))
        self.assertEqual(self.scheduler().store.get("a")["state"], "done")
        self.assertIn("crafting", legacy.read_text())

    def test_invalid_legacy_preserved(self):
        legacy = self.path.with_suffix(".json")
        legacy.write_text("{")
        with self.assertRaises(ValueError):
            service.JobStore(self.path)
        self.assertEqual(legacy.read_text(), "{")

    def test_cancel_and_retry(self):
        scheduler = self.scheduler()
        gate = threading.Event()
        scheduler.pool.submit(gate.wait, 5)
        key = scheduler.submit("", "new", {"prompt": "test"})[0]["id"]
        self.assertEqual(scheduler.submit(key, "cancel", {})[1], 202)
        gate.set()
        scheduler.pool.submit(lambda: None).result(timeout=5)
        self.assertEqual(scheduler.store.get(key)["state"], "cancelled")
        with patch.object(service, "draft_reference", return_value={}):
            scheduler.submit(key, "retry", {})
            scheduler.pool.shutdown()
        job = scheduler.store.get(key)
        self.assertEqual((job["state"], job["retries"]), ("awaiting_approval", 1))

    def test_warm_worker_reuses_and_recovers(self):
        import model_worker
        from stage_runtime import run_model
        root = self.path.parent
        (root / "tsr").mkdir()
        (root / "tsr/system.py").write_text("""
class TSR:
    @classmethod
    def from_pretrained(cls):
        with open("loads", "a") as file:
            file.write("x")
        return cls()
    def to(self, device):
        assert device == "cpu"
""")
        (root / "torch.py").write_text("class cuda:\n    def empty_cache(): pass")
        (root / "run.py").write_text("from tsr.system import TSR\nTSR.from_pretrained()")
        self.addCleanup(model_worker.shutdown)
        with patch.dict(os.environ, U1_WARM_WORKERS="1", U1_WORKER_FREE_MB="0", U1_WORKER_RSS_MB="1000"), \
                (root / "log").open("a") as log:
            def run():
                return run_model("recon", [sys.executable, "run.py"], cwd=root, stdout=log, env=os.environ.copy())
            run()
            run()
            self.assertEqual((root / "loads").read_text(), "x")
            (root / "run.py").write_text("raise RuntimeError('bad stage')")
            with self.assertRaises(RuntimeError):
                run()
            (root / "run.py").write_text("from tsr.system import TSR\nTSR.from_pretrained()")
            run()
            self.assertEqual((root / "loads").read_text(), "xx")

    def test_timeout_then_next_process(self):
        with patch.dict(os.environ, U1_RECON_TIMEOUT="1"):
            with self.assertRaises(TimeoutError):
                run_stage("recon", [sys.executable, "-c", "import time; time.sleep(60)"])
            run_stage("recon", [sys.executable, "-c", "pass"]).check_returncode()

    def test_flux_cleanup_with_hosted_chat(self):
        with (patch.object(gpu_coord, "_DEPTH", 1), patch.object(gpu_coord, "_ROLE", "flux"),
              patch.object(gpu_coord, "LLAMA_META") as meta, patch.object(gpu_coord, "_reachable", return_value=False),
              patch.object(gpu_coord, "wake_qwen") as wake, patch.object(gpu_coord, "status"),
              patch.object(gpu_coord, "_write_state") as write):
            meta.is_file.return_value = False
            gpu_coord.release("qwen", already_offloaded=True)
            wake.assert_not_called()
            write.assert_called_once_with(owner="idle")

    @patch.object(gpu_coord, "_reachable", return_value=True)
    def test_flux_cleanup_does_not_call_itself(self, reachable):
        with patch.object(gpu_coord, "_DEPTH", 1), patch.object(gpu_coord, "_ROLE", "flux"), \
                patch.object(gpu_coord, "wake_qwen") as wake, patch.object(gpu_coord, "status"), \
                patch.object(gpu_coord, "_write_state"), patch.object(gpu_coord, "unload_flux") as unload:
            gpu_coord.release("qwen", already_offloaded=True)
            unload.assert_not_called()
            wake.assert_called_once()
            self.assertEqual(gpu_coord._DEPTH, 0)

    def test_load_failure_releases_claim(self):
        with patch.object(gpu_coord, "claim"), patch.object(gpu_coord, "release") as release, \
                patch.object(image_service, "ensure_memory", side_effect=RuntimeError("test error")), \
                patch.object(image_service, "unload"), patch.object(image_service, "PROGRESS", {}):
            with self.assertRaisesRegex(RuntimeError, "test error"):
                image_service.generate("test", self.path.parent / "test.png", system="test")
            release.assert_called_once()

    def test_bad_claim_never_runs_inference(self):
        with patch.object(gpu_coord, "http_json", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError), gpu_coord.remote_occupy("qwen"):
                self.fail("ran without a claim")

    def test_failed_renewals_mark_the_lease_lost(self):
        def fake(url, payload=None, timeout=8):
            if url.endswith("/claim"):
                return {"token": "abc"}
            if url.endswith("/renew"):
                raise TimeoutError("coordinator unavailable")
            return {}

        with patch.object(gpu_coord, "http_json", side_effect=fake), \
                patch.object(gpu_coord, "_renew_lease", side_effect=TimeoutError("coordinator unavailable")), \
                patch.object(gpu_coord, "LEASE_SECONDS", 0.3):
            with self.assertRaisesRegex(RuntimeError, "GPU claim expired"):
                with gpu_coord.remote_occupy("flux"):
                    time.sleep(0.6)
                    self.assertTrue(gpu_coord.lease_lost())

    def test_occupy_surfaces_restore_failure(self):
        with patch.object(gpu_coord, "claim", return_value={}), \
                patch.object(gpu_coord, "release", side_effect=RuntimeError("wake failed")):
            with self.assertRaisesRegex(RuntimeError, "wake failed"):
                with gpu_coord.occupy("flux"):
                    pass

    def test_approve_rejects_escaped_image(self):
        job = {
            "action": "approve",
            "request": {"image": "../secret.png"},
            "report": {"stages": {"image": {"file": "draft.png"}}},
        }
        with self.assertRaises(ValueError):
            service.perform(job)

    def test_token_cannot_release_another_claim(self):
        with patch.object(gpu_coord, "claim", return_value={}), patch.object(gpu_coord, "release") as release:
            lease = gpu_coord.lease_action("/claim", {"role": "qwen"})
            with self.assertRaises(ValueError):
                gpu_coord.lease_action("/release", {"token": "invalid"})
            release.assert_not_called()
            gpu_coord.lease_action("/release", lease)
            release.assert_called_once()

    def test_low_resolution_on_shared_and_dedicated_cards(self):
        for secondary in ("primary", "secondary"):
            cards = {"image": {"uuid": "primary"}, "recon": {"uuid": secondary}}
            with patch.object(mini_pipeline, "status", return_value={"route": {"path": "text-image-3d"}}), \
                    patch.object(mini_pipeline, "assign", return_value=cards), \
                    patch.object(mini_pipeline, "approved_image", return_value="test.png"), \
                    patch.object(mini_pipeline, "stage_folder", return_value=self.path.parent), \
                    patch.object(mini_pipeline, "triposr_grid", return_value=128), \
                    patch.object(mini_pipeline, "reconstruct", return_value={}), \
                    patch.object(gpu_coord, "occupy") as occupy:
                mini_pipeline.reconstruct_pipeline({}, resolution=128)
                self.assertEqual(occupy.call_count, int(secondary == "primary"))


class Stress(RuntimeCase):
    def test_concurrent_writes_and_duplicate_approvals(self):
        scheduler = self.scheduler()
        gate = threading.Event()
        scheduler.pool.submit(gate.wait, 10)
        scheduler.store.save(dict(id="existing", state="awaiting_approval", spec={},
                                  report={"stages": {"image": {"file": "a.png"}}}))
        with patch.object(service, "perform", return_value={"report": {}}):
            with ThreadPoolExecutor(16) as requests:
                codes = list(requests.map(lambda _: scheduler.submit("existing", "approve", {})[1], range(64)))
                keys = list(requests.map(lambda _: scheduler.submit("", "new", {"prompt": "test"})[0]["id"], range(200)))
            gate.set()
            scheduler.pool.shutdown()
        self.assertEqual(codes.count(202), 1)
        self.assertEqual(codes.count(409), 63)
        self.assertEqual(len(set(keys)), 200)
        self.assertTrue(all(scheduler.store.get(k)["state"] == "awaiting_approval" for k in keys))

    def test_coalesced_discovery(self):
        with patch.object(sys, "path", [str(Path(__file__).parent / "pod"), *sys.path]):
            import agent

        async def check():
            snapshot = agent.Snapshot(300)
            fetch = AsyncMock(side_effect=lambda: ["ready"])
            results = await asyncio.gather(*(snapshot.get(fetch) for _ in range(100)))
            self.assertEqual(results, [["ready"]] * 100)
            fetch.assert_awaited_once()
            snapshot.until = 0
            await snapshot.get(fetch)
            self.assertEqual(fetch.await_count, 2)
        asyncio.run(check())
