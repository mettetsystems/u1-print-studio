import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pod"))
sys.path.insert(0, str(ROOT))

from discover import discover, local_host, normalize_base, probe  # noqa: E402


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in {"/v1/models", "/models"}:
            body = json.dumps({"data": [{"id": "local-test"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def log_message(self, *_args):
        return


class Tests(unittest.TestCase):
    def test_rejects_remote_endpoints(self):
        self.assertFalse(local_host("example.com"))
        with self.assertRaises(ValueError):
            normalize_base("https://api.openai.com/v1")

    def test_accepts_loopback(self):
        self.assertTrue(local_host("127.0.0.1"))
        self.assertEqual(normalize_base("http://127.0.0.1:8080/v1"), "http://127.0.0.1:8080")

    def test_probe_local_openai_server(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            hit = probe(base, "test")
            self.assertIsNotNone(hit)
            self.assertEqual(hit["model"], "local-test")
        finally:
            server.shutdown()

    def test_skill_and_mcp_manifest(self):
        skill = (ROOT / ".agents/skills/u1-design-local/SKILL.md").read_text(encoding="utf-8")
        self.assertIn("u1-design-local", skill)
        self.assertIn("This pod is the sandbox", skill)
        self.assertIn("frontier model", skill)
        self.assertIn("HUMANOID", skill)
        manifest = json.loads((ROOT / "pod/mcp.json").read_text(encoding="utf-8"))
        names = {item["name"] for item in manifest["servers"]}
        self.assertEqual(names, {"u1-cad", "u1-workspace", "blender", "freecad", "orca", "u1-photo"})
        self.assertTrue((ROOT / "pod/Containerfile").is_file())
        self.assertTrue((ROOT / ".agents/skills/u1-design/humanoid.md").is_file())
        install = (ROOT / "pod/install.sh").read_text(encoding="utf-8")
        self.assertIn("install wizard", install)
        self.assertIn("Install GPU components", install)
        self.assertTrue((ROOT / "setup-gpu-stack.sh").is_file())
        boot = (ROOT / "pod/model_boot.py").read_text(encoding="utf-8")
        self.assertIn("Qwen3-32B-Q4_K_M", boot)
        self.assertIn("Frontier API key", boot)
        run = (ROOT / "pod/run.sh").read_text(encoding="utf-8")
        self.assertIn("model_boot.py", run)
        self.assertIn("sandbox", run)
        app = (ROOT / "pod/app.py").read_text(encoding="utf-8")
        self.assertIn("/download.zip", app)
        self.assertIn("Download all outputs", (ROOT / "pod/index.html").read_text(encoding="utf-8"))
        self.assertIn("inspect_stl", skill)
        self.assertIn("/api/upload", app)
        self.assertTrue((ROOT / "inspect_stl.py").is_file())
        self.assertIn("Project memory", skill)
        self.assertIn("memory_read", skill)
        self.assertTrue((ROOT / "pod/memory.py").is_file())
        self.assertTrue((ROOT / "pod/graph.py").is_file())
        self.assertIn("Job graph", skill)
        self.assertIn("langgraph", (ROOT / "pod/Containerfile").read_text(encoding="utf-8"))

    def test_inspect_and_adjust_stl(self):
        import trimesh
        from inspect_stl import adjust_file, inspect_file
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "cube.stl"
            trimesh.creation.box(extents=[10, 20, 30]).export(str(source))
            report = inspect_file(source)
            self.assertEqual(report["dimensions_mm"], [10.0, 20.0, 30.0])
            self.assertTrue(report["watertight"])
            dest = Path(tmp) / "scaled.stl"
            scaled = adjust_file(source, dest, scale=2, sit_on_bed=True)
            self.assertEqual(scaled["dimensions_mm"], [20.0, 40.0, 60.0])
            self.assertTrue(source.is_file())

    def test_download_paths_stay_in_project_folders(self):
        from files import safe_download, safe_upload_name
        self.assertEqual(safe_upload_name("Bracket Part.stl"), "Bracket_Part.stl")
        with self.assertRaises(ValueError):
            safe_upload_name("notes.txt")
        with self.assertRaises(ValueError):
            safe_download("../README.md")
        with self.assertRaises(ValueError):
            safe_download("pod/app.py")

    def test_memory_job_dimension_isolation_and_restart(self):
        from memory import MemoryStore, extract_facts, record_facts
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "u1-memory.sqlite"
            store = MemoryStore(db)
            job_a = store.create_job("spacer")
            job_b = store.create_job("hinge")
            self.assertTrue(store.get_job(job_a))
            record_facts(store, job_a, extract_facts("Make a spacer 24 mm across with a 6 mm bore."))
            summary = store.summary(job_a, query="spacer")
            self.assertIn("24 mm", summary)
            self.assertIn("6 mm", summary)
            self.assertNotIn("24 mm", store.summary(job_b))
            store.write(job_b, "dimension", "width", "40 mm", exact=True)
            restarted = MemoryStore(db)
            again = restarted.summary(job_a)
            self.assertIn("24 mm", again)
            self.assertIn("6 mm", again)
            self.assertIn("40 mm", restarted.summary(job_b))
            self.assertNotIn("40 mm", restarted.summary(job_a))
            restarted.forget(job_a, key="latest_request")
            self.assertFalse(any(row["key"] == "latest_request" for row in restarted.read(job_a)))
            self.assertIsNone(restarted.write(job_a, "note", "token", "api_key=abcd"))
            self.assertIsNone(restarted.write(job_a, "file", "secret", "/etc/passwd"))

    def test_graph_routes_checkpoints_and_resumes(self):
        import asyncio
        from unittest.mock import patch
        import graph
        with tempfile.TemporaryDirectory() as tmp:
            memory_db = Path(tmp) / "u1-memory.sqlite"
            graph_db = Path(tmp) / "u1-graph.sqlite"
            with patch.dict(os.environ, {"U1_MEMORY_DB": str(memory_db), "U1_GRAPH_DB": str(graph_db)}), \
                    patch.object(graph, "GRAPH_DB", graph_db), \
                    patch.object(graph, "current_route", return_value={"path": "code-3d", "reason": "test"}):
                asked = asyncio.run(graph.run_job(
                    [{"role": "user", "content": "Make a mechanical arm kit."}],
                ))
                self.assertEqual(asked["stage"], "ask")
                self.assertIn("millimeters", asked["reply"])
                resumed = graph.checkpoint_stage(asked["job_id"])
                self.assertEqual(resumed["stage"], "ask")

                async def fake_code(state):
                    return {"stage": "inspect", "reply": "CAD spacer ready", "files": ["outputs/spacer.stl"], "error": ""}

                with patch.object(graph, "run_code_3d", fake_code):
                    done = asyncio.run(graph.run_job(
                        [{"role": "user", "content": "The spacer is 24 mm across with a 6 mm bore."}],
                        job_id=asked["job_id"],
                    ))
                self.assertEqual(done["job_id"], asked["job_id"])
                self.assertEqual(done["route"], "code-3d")
                self.assertEqual(done["stage"], "done")
                self.assertIn("24 mm", done["memory"])

    def test_memory_retrieved_on_the_next_turn(self):
        from memory import MemoryStore, extract_facts, record_facts
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "u1-memory.sqlite"
            first = MemoryStore(db)
            job_id = first.create_job("spacer")
            record_facts(first, job_id, extract_facts("Make a spacer 24 mm across."))
            second = MemoryStore(db)
            summary = second.summary(job_id, query="Continue the same spacer.")
            self.assertIn("24 mm", summary)
            self.assertIn(job_id, summary)

    def test_discover_records_local_only(self):
        report = discover()
        for item in report["endpoints"]:
            self.assertTrue(item["base_url"].startswith("http://127.") or "localhost" in item["base_url"]
                            or "host." in item["base_url"])


if __name__ == "__main__":
    unittest.main()
