"""Loopback pipeline service for image, 3D and PartCrafter joint jobs.

Role
----
HTTP front end for the staged GPU pipeline. Jobs live in
data/u1-pipeline-jobs.sqlite3. A single worker thread runs draft,
reconstruct, parts, or a one-shot full job so two Flux/3D stages never
overlap inside this process.

How it is started
-----------------
`make pipeline` runs `python3 pipeline_service.py`. The pod also starts
it (pod/run.sh) on U1_PIPELINE_PORT (default 47833), loopback only.
The studio polls GET /status and GET /jobs/<id>.

How it connects
---------------
Calls mini_pipeline.draft_reference, reconstruct_pipeline, craft_pipeline,
run_pipeline and status. The image endpoint and GPU coordinator are
reached indirectly through those helpers. Job states:
  queued -> drafting -> awaiting_approval
  queued -> reconstructing -> awaiting_mesh
  queued -> crafting -> done
  queued -> running -> done          (filename one-shot)
Any in-flight state becomes failed on process restart.
"""
import json
import os
import logging
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import gen_settings
from mini_pipeline import craft_pipeline, draft_reference, reconstruct_pipeline, run_pipeline, status
from stage_runtime import cancel_event, check_cancel

HOST = "127.0.0.1"
PORT = int(os.environ.get("U1_PIPELINE_PORT", "47833"))
ROOT = Path(__file__).resolve().parent


def repair_interrupted_jobs(store):
    """Mark in-flight jobs failed after a crash or restart.

    Inputs: store dict (mutated in place).
    Outputs: True if any job changed.
    Side effects: sets state "failed" and a shutdown error on jobs that
    were queued, drafting, running, reconstructing or crafting.
    awaiting_approval, awaiting_mesh, done and failed are left alone so
    a user can still approve a finished draft after restart.
    """
    changed = False
    for job in store.values():
        if job.get("state") in {"queued", "drafting", "running", "reconstructing", "crafting"}:
            job["state"] = "failed"
            job["error"] = "Interrupted by service shutdown"
            changed = True
    return changed


class JobStore:
    """One transaction per job change. Only the bound service owns recovery."""

    def __init__(self, path):
        self.lock = threading.RLock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
        with self.db:
            if not self.db.execute("PRAGMA user_version").fetchone()[0]:
                legacy = path.with_suffix(".json")
                if legacy.exists():
                    # Fail loudly and leave the original intact on malformed input.
                    for key, job in json.loads(legacy.read_text(encoding="utf-8")).items():
                        self._write(key, job)
                self.db.execute("PRAGMA user_version=1")
            for key, body in self.db.execute("SELECT id,body FROM jobs").fetchall():
                job = json.loads(body)
                if repair_interrupted_jobs({key: job}):
                    self._write(key, job)

    def _write(self, key, job):
        self.db.execute("INSERT OR REPLACE INTO jobs VALUES (?,?)", (key, json.dumps(job)))

    def get(self, key):
        with self.lock:
            row = self.db.execute("SELECT body FROM jobs WHERE id=?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def save(self, job):
        with self.lock, self.db:
            self._write(job["id"], job)


STAGES = {"draft": "drafting", "approve": "reconstructing", "parts": "crafting", "full": "running"}
NEXT = {"draft": "awaiting_approval", "approve": "awaiting_mesh", "parts": "done", "full": "done"}


def perform(job):
    spec = job["request"]
    action = job["action"]
    if action == "draft":
        brief = spec.get("brief") or spec.get("prompt") or ""
        seed = int(spec["seed"]) if spec.get("seeded") or spec.get("seed") else gen_settings.pick_seed("image", "seed")
        report = draft_reference(
            brief, seed=seed, image_profile=spec.get("image_profile", "auto"),
            count=spec.get("count") or spec.get("draft_count"),
            lora=spec.get("lora") or "", lora_scale=spec.get("lora_scale", 1.0),
            lora_trigger=spec.get("lora_trigger") or "", job_id=spec.get("job_id") or "",
            image=spec.get("image") or spec.get("source_image") or "",
            strength=spec.get("strength", gen_settings.get("image", "denoise")),
            hold=bool(spec.get("hold", True)), project_name=spec.get("project_name") or "")
        return dict(report=report, brief=brief, seed=seed)
    options = dict(longest_mm=float(spec.get("longest_mm", 100)), resolution=int(spec.get("resolution", 384)))
    if action == "full":
        return dict(report=run_pipeline(spec.get("prompt", ""), **options, num_parts=int(spec.get("num_parts", 9)),
                                        filename=spec["filename"], job_id=spec.get("job_id") or "",
                                        project_name=spec.get("project_name") or ""))
    report = job["report"]
    for field in ("job_id", "project_name"):
        if spec.get(field):
            report[field] = spec[field]
    if action == "approve":
        if spec.get("image"):
            from image_service import resolve_source_image
            report["stages"]["image"]["file"] = str(resolve_source_image(spec["image"]))
        return dict(report=reconstruct_pipeline(report, **options, recon_backend="triposr"))
    return dict(report=craft_pipeline(report, **options, num_parts=int(spec.get("num_parts", 9))))


class Scheduler:
    def __init__(self, store, pool):
        self.store = store
        self.pool = pool
        self.active = {}

    def submit(self, key, action, spec):
        with self.store.lock:
            if action == "new":
                key = uuid4().hex
                if not (spec.get("prompt") or spec.get("brief") or spec.get("filename")):
                    return {"error": "Send a prompt or an inputs/ filename"}, 422
                job = dict(id=key, spec=spec, retries=0)
                action = "full" if spec.get("filename") else "draft"
            else:
                job = self.store.get(key)
                if not job:
                    return {"error": "Unknown job"}, 404
                if action == "cancel" and key in self.active:
                    self.active[key].set()
                    try:
                        from urllib.request import Request, urlopen
                        from mini_pipeline import image_endpoint
                        urlopen(Request(image_endpoint() + "/cancel", data=b"{}", method="POST",
                                        headers={"Content-Type": "application/json"}), timeout=2)
                    except Exception as exc:
                        logging.warning("Image cancel request failed: %s", exc)
                    return {"id": key, "state": "cancelling"}, 202
                if key in self.active:
                    return {"error": "Job already running"}, 409
                stages = (job.get("report") or {}).get("stages", {})
                if action == "retry" and job["state"] in ("failed", "cancelled") and job.get("action"):
                    action, spec = job["action"], job["request"]
                    job["retries"] = job.get("retries", 0) + 1
                elif action == "redraft":
                    brief = spec.get("brief") or spec.get("prompt") or job.get("brief") or job["spec"].get("prompt", "")
                    seed = gen_settings.pick_seed("image", "seed", job.get("seed", 42), advance=True)
                    if not spec.get("image"):
                        spec.update(image="", source_image="")
                    spec = dict(job["spec"], **spec)
                    spec.update(brief=brief, prompt=brief, seed=seed, seeded=True)
                    job.update(spec=spec, brief=brief, seed=seed)
                    action = "draft"
                elif action in ("approve", "parts") and stages.get("image" if action == "approve" else "recon", {}).get("file"):
                    spec = {**job["spec"], **spec}
                else:
                    return {"error": "Action unavailable for this job"}, 409
            event = threading.Event()
            job.update(action=action, request=spec, state="queued", error="", queued_at=time.time())
            self.store.save(job)
            self.active[key] = event
            try:
                self.pool.submit(self.run, key, event)
            except Exception as exc:
                self.active.pop(key)
                job.update(state="failed", error=str(exc))
                self.store.save(job)
                raise
            return {"id": key, "state": "queued"}, 202

    def run(self, key, event):
        token = cancel_event.set(event)
        started = time.monotonic()
        try:
            job = self.store.get(key)
            action = job["action"]
            job.update(state=STAGES[action], started_at=time.time())
            self.store.save(job)
            try:
                check_cancel()
                result = perform(job)
                state, error = NEXT[action], ""
            except Exception as exc:
                result, state, error = {}, "failed", str(exc)[:600]
            with self.store.lock:
                if event.is_set():
                    result, state, error = {}, "cancelled", "Cancelled by user"
                final = self.store.get(key)
                elapsed = round(time.monotonic() - started, 3)
                final.setdefault("seconds", {})[action] = elapsed
                final.update(result, state=state, error=error, finished_at=time.time())
                self.store.save(final)
                self.active.pop(key)
                logging.info(json.dumps(dict(job=key, stage=action, state=state, seconds=elapsed)))
        except Exception:
            logging.exception("Pipeline persistence failure for %s", key)
            with self.store.lock:
                self.active.pop(key, None)
        finally:
            cancel_event.reset(token)


class Handler(BaseHTTPRequestHandler):
    """Loopback JSON API for pipeline jobs and generated files."""

    def _send(self, payload, status=200, content_type="application/json"):
        """Write a JSON or raw-bytes response with no-store caching.

        Inputs: payload (dict/list or bytes); HTTP status; content type.
        Outputs: none.
        Side effects: writes to the client socket.
        """
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _job(self, key):
        """Look up a job or send 404.

        Inputs: key.
        Outputs: job dict, or None after sending {"error": "Unknown job"}.
        Side effects: may write a 404 response.
        """
        data = self.server.scheduler.store.get(key)
        if not data:
            self._send({"error": "Unknown job"}, 404)
            return None
        return data

    def do_GET(self):
        """Serve /status, /jobs/<id>, /jobs/<id>/image, and /files/<path>.

        Inputs: self.path.
        Outputs: JSON, PNG bytes, or STL/octet-stream bytes.
        Side effects: reads job files. /files/ rejects paths that resolve
        outside ROOT.
        """
        path = urlparse(self.path).path
        if path == "/status":
            self._send(dict(status(), active_jobs=len(self.server.scheduler.active)))
            return
        if path.startswith("/jobs/"):
            parts = path.split("/")
            key = parts[2]
            data = self._job(key)
            if data is None:
                return
            if path.endswith("/image") and data.get("report"):
                image = Path(data["report"]["stages"]["image"]["file"])
                if not image.is_file():
                    return self._send({"error": "Missing image"}, 404)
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
        """Create jobs and advance the review state machine.

        POST /jobs: prompt/brief starts a draft; filename runs both 3D stages.
        POST /jobs/<id>/cancel or /retry: cancel work or retry a failed action.
        POST /jobs/<id>/redraft: new Flux drafts; seed increments by 1.
        POST /jobs/<id>/approve: reconstruct.
        POST /jobs/<id>/parts: PartCrafter.
        Busy or out-of-order transitions return 409.
        """
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 4_000_000:
                raise ValueError("Invalid request size")
            spec = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(spec, dict):
                raise ValueError("Expected a JSON object")
            parts = path.split("/")
            if path == "/jobs":
                key, action = "", "new"
            elif len(parts) == 4 and parts[1] == "jobs" and parts[3] in {"approve", "parts", "redraft", "retry", "cancel"}:
                key, action = parts[2:]
            else:
                return self._send({"error": "Not found"}, 404)
            payload, code = self.server.scheduler.submit(key, action, spec)
        except ValueError as exc:
            return self._send({"error": str(exc)}, 400)
        except sqlite3.Error:
            logging.exception("Pipeline database unavailable")
            return self._send({"error": "Pipeline database unavailable"}, 503)
        self._send(payload, code)

    def log_message(self, *_args):
        """Silence the default BaseHTTPRequestHandler access log.

        Inputs: ignored.
        Outputs: none.
        Side effects: none.
        """
        return


if __name__ == "__main__":
    from logging.handlers import RotatingFileHandler
    with ThreadingHTTPServer((HOST, PORT), Handler) as server, ThreadPoolExecutor(max_workers=1) as pool:
        store = JobStore(ROOT / "data/u1-pipeline-jobs.sqlite3")
        logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[
            RotatingFileHandler(ROOT / "data/pipeline.log", maxBytes=2_000_000, backupCount=3)])
        server.scheduler = Scheduler(store, pool)
        print(f"U1 mini pipeline http://{HOST}:{PORT}", flush=True)
        server.serve_forever()
