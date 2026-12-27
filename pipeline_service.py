"""Loopback pipeline service for image, 3D and PartCrafter joint jobs."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

from mini_pipeline import run_pipeline, status

HOST = "127.0.0.1"
PORT = int(os.environ.get("U1_PIPELINE_PORT", "47833"))
ROOT = Path(__file__).resolve().parent
pool = ThreadPoolExecutor(max_workers=1)
jobs = {}


def run_job(key, spec):
    jobs[key]["state"] = "running"
    try:
        report = run_pipeline(
            spec.get("prompt", ""),
            longest_mm=float(spec.get("longest_mm", 100)),
            resolution=int(spec.get("resolution", 256)),
            num_parts=int(spec.get("num_parts", 3)),
            joint=spec.get("joint", "ball"),
            filename=spec.get("filename", ""),
        )
        jobs[key].update(state="done", report=report)
    except Exception as exc:
        jobs[key].update(state="failed", error=str(exc)[:600])


class Handler(BaseHTTPRequestHandler):
    def _send(self, payload, status=200, content_type="application/json"):
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/status":
            self._send(status())
            return
        if path.startswith("/jobs/"):
            key = path.split("/")[2]
            data = jobs.get(key)
            if not data:
                self._send({"error": "Unknown job"}, 404)
                return
            if path.endswith("/image") and data.get("report"):
                image = Path(data["report"]["stages"]["image"]["file"])
                self._send(image.read_bytes(), content_type="image/png")
                return
            self._send(data)
            return
        if path.startswith("/files/"):
            target = (ROOT / path[len("/files/"):]).resolve()
            try:
                target.relative_to(ROOT)
            except ValueError:
                self._send({"error": "Invalid path"}, 400)
                return
            if not target.is_file():
                self._send({"error": "Missing file"}, 404)
                return
            kind = "model/stl" if target.suffix == ".stl" else "application/octet-stream"
            self._send(target.read_bytes(), content_type=kind)
            return
        self._send({"error": "Not found"}, 404)

    def do_POST(self):
        if urlparse(self.path).path != "/jobs":
            self._send({"error": "Not found"}, 404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        spec = json.loads(self.rfile.read(length) or b"{}")
        if not spec.get("prompt") and not spec.get("filename"):
            self._send({"error": "Send a prompt or an inputs/ filename"}, 422)
            return
        key = uuid4().hex
        jobs[key] = {"state": "queued"}
        pool.submit(run_job, key, spec)
        self._send({"id": key}, 202)

    def log_message(self, *_args):
        return


if __name__ == "__main__":
    print(f"U1 mini pipeline http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
