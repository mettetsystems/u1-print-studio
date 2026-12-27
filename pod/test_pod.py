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

    def test_discover_records_local_only(self):
        report = discover()
        for item in report["endpoints"]:
            self.assertTrue(item["base_url"].startswith("http://127.") or "localhost" in item["base_url"]
                            or "host." in item["base_url"])


if __name__ == "__main__":
    unittest.main()
