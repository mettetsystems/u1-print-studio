"""Loopback pipeline service for image, 3D and PartCrafter joint jobs."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

from mini_pipeline import craft_pipeline, draft_reference, reconstruct_pipeline, run_pipeline, status
from pathlib import Path as _Path

JOBS_PATH = _Path(__file__).resolve().parent / "data" / "u1-pipeline-jobs.json"

HOST = "127.0.0.1"
PORT = int(os.environ.get("U1_PIPELINE_PORT", "47833"))
ROOT = Path(__file__).resolve().parent
pool = ThreadPoolExecutor(max_workers=1)
def load_jobs():
    if JOBS_PATH.is_file():
        try:
            return json.loads(JOBS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_jobs():
    JOBS_PATH.parent.mkdir(parents=True, exist_ok=True)
    JOBS_PATH.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")


def repair_interrupted_jobs(store):
    changed = False
    for job in store.values():
        if job.get("state") in {"queued", "drafting", "running", "reconstructing", "crafting"}:
            job["state"] = "failed"
            job["error"] = "Interrupted by service shutdown"
            changed = True
    return changed


jobs = load_jobs()
if repair_interrupted_jobs(jobs):
    save_jobs()


def run_draft(key, spec):
    jobs[key]["state"] = "drafting"
    try:
        brief = spec.get("brief") or spec.get("prompt") or ""
        seed = int(spec.get("seed") or 42)
        report = draft_reference(
            brief,
            seed=seed,
            count=spec.get("count") or spec.get("draft_count"),
            lora=spec.get("lora") or "",
            lora_scale=spec.get("lora_scale", 1.0),
            lora_trigger=spec.get("lora_trigger") or "",
            job_id=spec.get("job_id") or "",
            image=spec.get("image") or spec.get("source_image") or "",
            strength=spec.get("strength", 0.62),
            hold=bool(spec.get("hold", True)),
            project_name=spec.get("project_name") or "",
        )
        jobs[key].update(state="awaiting_approval", report=report, brief=brief, seed=seed, error="")
        save_jobs()
    except Exception as exc:
        jobs[key].update(state="failed", error=str(exc)[:600])
        save_jobs()


def _report_with_image(key, spec):
    report = dict(jobs[key].get("report") or {})
    for field in ("job_id", "project_name"):
        if spec.get(field):
            report[field] = spec[field]
    image = spec.get("image")
    if image:
        path = Path(image)
        if not path.is_absolute():
            path = ROOT / image
        report.setdefault("stages", {}).setdefault("image", {})["file"] = str(path)
    return report


def run_reconstruct(key, spec):
    jobs[key]["state"] = "reconstructing"
    save_jobs()
    try:
        report = reconstruct_pipeline(
            _report_with_image(key, spec),
            longest_mm=float(spec.get("longest_mm", 100)),
            resolution=int(spec.get("resolution", 384)),
            recon_backend=spec.get("recon_backend") or spec.get("recon") or "triposr",
        )
        jobs[key].update(state="awaiting_mesh", report=report, error="")
        save_jobs()
    except Exception as exc:
        jobs[key].update(state="failed", error=str(exc)[:600])
        save_jobs()


def run_parts(key, spec):
    jobs[key]["state"] = "crafting"
    save_jobs()
    try:
        report = craft_pipeline(
            _report_with_image(key, {k: v for k, v in spec.items() if k != "image"}),
            longest_mm=float(spec.get("longest_mm", 100)),
            num_parts=int(spec.get("num_parts", 9)),
            resolution=int(spec.get("resolution", 384)),
        )
        jobs[key].update(state="done", report=report, error="")
        save_jobs()
    except Exception as exc:
        jobs[key].update(state="failed", error=str(exc)[:600])
        save_jobs()


def run_full(key, spec):
    jobs[key]["state"] = "running"
    try:
        report = run_pipeline(
            spec.get("prompt", ""),
            longest_mm=float(spec.get("longest_mm", 100)),
            resolution=int(spec.get("resolution", 384)),
            num_parts=int(spec.get("num_parts", 9)),
            filename=spec.get("filename", ""),
            job_id=spec.get("job_id") or "",
            project_name=spec.get("project_name") or "",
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

    def _job(self, key):
        data = jobs.get(key)
        if not data:
            self._send({"error": "Unknown job"}, 404)
            return None
        return data

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/status":
            self._send(status())
            return
        if path.startswith("/jobs/"):
            parts = path.split("/")
            key = parts[2]
            data = self._job(key)
            if data is None:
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
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        spec = json.loads(self.rfile.read(length) or b"{}")
        if path == "/jobs":
            if not spec.get("prompt") and not spec.get("brief") and not spec.get("filename"):
                self._send({"error": "Send a prompt or an inputs/ filename"}, 422)
                return
            key = uuid4().hex
            jobs[key] = {"id": key, "state": "queued", "spec": spec}
            save_jobs()
            if spec.get("filename"):
                pool.submit(run_full, key, spec)
            else:
                pool.submit(run_draft, key, spec)
            self._send({"id": key, "state": "queued"}, 202)
            return
        if path.startswith("/jobs/") and path.endswith("/redraft"):
            key = path.split("/")[2]
            data = self._job(key)
            if data is None:
                return
            if data.get("state") not in {"awaiting_approval", "awaiting_mesh", "done", "failed"}:
                self._send({"error": "Wait for the current Flux draft before redrafting"}, 409)
                return
            brief = spec.get("brief") or spec.get("prompt") or data.get("brief") or ""
            seed = int(data.get("seed") or 42) + 1
            next_spec = {**(data.get("spec") or {}), **spec, "brief": brief, "prompt": brief, "seed": seed}
            if not spec.get("image"):
                next_spec["image"] = ""
                next_spec["source_image"] = ""
            data.update(state="queued", brief=brief, seed=seed, spec=next_spec)
            save_jobs()
            pool.submit(run_draft, key, next_spec)
            self._send({"id": key, "state": "queued"})
            return
        if path.startswith("/jobs/") and path.endswith("/approve"):
            key = path.split("/")[2]
            data = self._job(key)
            if data is None:
                return
            image = (((data.get("report") or {}).get("stages") or {}).get("image") or {}).get("file")
            if data.get("state") not in {"awaiting_approval", "awaiting_mesh", "done", "failed"} or (data.get("state") == "failed" and not image):
                self._send({"error": "Approve a finished Flux draft"}, 409)
                return
            spec = {**(data.get("spec") or {}), **spec}
            data["state"] = "queued"
            save_jobs()
            pool.submit(run_reconstruct, key, spec)
            self._send({"id": key, "state": "queued"})
            return
        if path.startswith("/jobs/") and path.endswith("/parts"):
            key = path.split("/")[2]
            data = self._job(key)
            if data is None:
                return
            recon = (((data.get("report") or {}).get("stages") or {}).get("recon") or {}).get("file")
            if data.get("state") not in {"awaiting_mesh", "done", "failed"} or not recon:
                self._send({"error": "Review the reconstructed mesh before PartCrafter"}, 409)
                return
            spec = {**(data.get("spec") or {}), **spec}
            data["state"] = "queued"
            save_jobs()
            pool.submit(run_parts, key, spec)
            self._send({"id": key, "state": "queued"})
            return
        self._send({"error": "Not found"}, 404)

    def log_message(self, *_args):
        return


if __name__ == "__main__":
    print(f"U1 mini pipeline http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
