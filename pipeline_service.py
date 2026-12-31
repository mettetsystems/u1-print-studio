"""Loopback pipeline service for image, 3D and PartCrafter joint jobs.

Role
----
HTTP front end for the staged GPU pipeline. Jobs live in memory and in
data/u1-pipeline-jobs.json. A single worker thread runs draft,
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
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import gen_settings
from mini_pipeline import craft_pipeline, draft_reference, reconstruct_pipeline, run_pipeline, status
from pathlib import Path as _Path

# Persisted job table. Corrupt JSON is treated as an empty store.
JOBS_PATH = _Path(__file__).resolve().parent / "data" / "u1-pipeline-jobs.json"

HOST = "127.0.0.1"
PORT = int(os.environ.get("U1_PIPELINE_PORT", "47833"))
ROOT = Path(__file__).resolve().parent
# One worker: Flux, recon and PartCrafter already serialize on the GPU.
pool = ThreadPoolExecutor(max_workers=1)
def load_jobs():
    """Read the persisted job table.

    Inputs: none.
    Outputs: dict of job id -> job record. {} if missing or invalid JSON.
    Side effects: reads JOBS_PATH.
    """
    if JOBS_PATH.is_file():
        try:
            return json.loads(JOBS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def save_jobs():
    """Write the in-memory jobs dict to JOBS_PATH.

    Inputs: none; uses the module-level jobs dict.
    Outputs: none.
    Side effects: mkdir data/; overwrites the JSON file.
    """
    JOBS_PATH.parent.mkdir(parents=True, exist_ok=True)
    JOBS_PATH.write_text(json.dumps(jobs, indent=2) + "\n", encoding="utf-8")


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


jobs = load_jobs()
if repair_interrupted_jobs(jobs):
    save_jobs()


# ---------------------------------------------------------------------------
# Worker functions (run on the single-thread pool)
# ---------------------------------------------------------------------------

def run_draft(key, spec):
    """Generate Flux drafts and park the job at awaiting_approval.

    Inputs: key (job id); spec dict from POST /jobs or /redraft.
    Outputs: none. Updates jobs[key].
    Side effects: Flux via draft_reference; save_jobs. hold defaults True
    so Flux can stay loaded between drafts in a batch.
    """
    jobs[key]["state"] = "drafting"
    try:
        brief = spec.get("brief") or spec.get("prompt") or ""
        # Redrafts arrive with their seed already advanced by the handler.
        if spec.get("seeded") or spec.get("seed"):
            seed = int(spec["seed"])
        else:
            seed = gen_settings.pick_seed("image", "seed")
        report = draft_reference(
            brief,
            seed=seed,
            count=spec.get("count") or spec.get("draft_count"),
            lora=spec.get("lora") or "",
            lora_scale=spec.get("lora_scale", 1.0),
            lora_trigger=spec.get("lora_trigger") or "",
            job_id=spec.get("job_id") or "",
            image=spec.get("image") or spec.get("source_image") or "",
            strength=spec.get("strength", gen_settings.get("image", "denoise")),
            hold=bool(spec.get("hold", True)),
            project_name=spec.get("project_name") or "",
        )
        jobs[key].update(state="awaiting_approval", report=report, brief=brief, seed=seed, error="")
        save_jobs()
    except Exception as exc:
        jobs[key].update(state="failed", error=str(exc)[:600])
        save_jobs()


def _report_with_image(key, spec):
    """Copy the job report and optionally override the approved image path.

    Inputs: key; spec that may contain job_id, project_name, image.
    Outputs: report dict (shallow copy of the stored report).
    Side effects: none on disk. Relative image paths are resolved under ROOT.
    """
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
    """Reconstruct the approved draft and park at awaiting_mesh.

    Inputs: key; spec with longest_mm, resolution, recon_backend.
    Outputs: none.
    Side effects: reconstruct_pipeline; save_jobs. Default longest_mm is
    100, resolution 384, backend triposr.
    Units: longest_mm millimetres.
    """
    jobs[key]["state"] = "reconstructing"
    save_jobs()
    try:
        report = reconstruct_pipeline(
            _report_with_image(key, spec),
            longest_mm=float(spec.get("longest_mm", 100)),
            resolution=int(spec.get("resolution", 384)),
            recon_backend="triposr",
        )
        jobs[key].update(state="awaiting_mesh", report=report, error="")
        save_jobs()
    except Exception as exc:
        jobs[key].update(state="failed", error=str(exc)[:600])
        save_jobs()


def run_parts(key, spec):
    """Run PartCrafter after mesh review and mark the job done.

    Inputs: key; spec with longest_mm, num_parts (default 9), resolution.
    Outputs: none.
    Side effects: craft_pipeline; save_jobs. The image field is stripped
    so a leftover img2img path cannot replace the approved draft.
    """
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
    """One-shot pipeline used when POST /jobs includes a filename.

    Inputs: key; spec with prompt, longest_mm, resolution, num_parts,
    filename, job_id, project_name.
    Outputs: none.
    Side effects: run_pipeline. Unlike the other workers, this function
    does not call save_jobs() after updating state.
    """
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


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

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
        data = jobs.get(key)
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
        """Create jobs and advance the review state machine.

        POST /jobs: prompt/brief starts a draft; filename starts run_full.
        POST /jobs/<id>/redraft: new Flux drafts; seed increments by 1.
        POST /jobs/<id>/approve: reconstruct.
        POST /jobs/<id>/parts: PartCrafter.
        Busy or out-of-order transitions return 409.
        """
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
            previous = data.get("seed")
            seed = gen_settings.pick_seed("image", "seed", 42 if previous is None else previous, advance=True)
            next_spec = {**(data.get("spec") or {}), **spec, "brief": brief, "prompt": brief, "seed": seed, "seeded": True}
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
            # A failed job may still be approved if a draft PNG exists.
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
        """Silence the default BaseHTTPRequestHandler access log.

        Inputs: ignored.
        Outputs: none.
        Side effects: none.
        """
        return


if __name__ == "__main__":
    print(f"U1 mini pipeline http://{HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
