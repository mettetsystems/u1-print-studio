# ---------------------------------------------------------------------------
# Role
# ---------------------------------------------------------------------------
# make test-pod checks. Mix of live loopback probes, source/HTML/skill
# inventory strings, STL inspect/adjust, download sandboxing, project
# memory, artifact packets, markup, LangGraph routing, and discover().
# No GPU inference and no pod start.
#
# How it connects
# ---------------
# sys.path includes pod/ and the repo root. discover.local_host /
# normalize_base / probe / discover. MemoryStore, artifacts, graph,
# markup, files, inspect_stl. Temporary dirs isolate SQLite and files.
# ---------------------------------------------------------------------------
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pod"))
sys.path.insert(0, str(ROOT))

from discover import discover, local_host, normalize_base, probe  # noqa: E402


class Handler(BaseHTTPRequestHandler):
    """Tiny OpenAI-style models list used by test_probe_local_openai_server.

    GET /v1/models or /models returns {"data":[{"id":"local-test"}]}.
    Any other path is 404. log_message is silenced.
    """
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
    def test_describe_reference_upload(self):
        from io import BytesIO
        from PIL import Image
        from starlette.testclient import TestClient
        from memory import open_store
        import app
        import files

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, U1_ROOT=tmp,
                U1_MEMORY_DB=tmp + "/memory.sqlite", U1_ARTIFACT_DIR=tmp + "/artifacts"):
            client = TestClient(app.app)
            job = open_store().create_job("owl")
            other = open_store().create_job("cat")
            url = f"/api/projects/{job}/reference"
            buf = BytesIO()
            Image.new("RGBA", (8, 16), "green").save(buf, format="PNG")
            upload = {"file": ("../owl.png", buf.getvalue(), "image/png")}
            self.assertEqual(client.post("/api/projects/unknown/reference", files=upload).status_code, 404)
            response = client.post(url, files=upload)
            self.assertEqual(response.status_code, 200, response.text)
            path = response.json()["reference_image"]
            self.assertTrue(path.startswith(f"inputs/references/{job}/"))
            with Image.open(BytesIO(client.get("/download/" + path).content)) as preview:
                self.assertEqual(preview.size, (16, 16))
                self.assertEqual(preview.getpixel((0, 0)), (255, 255, 255))
                self.assertEqual(preview.getpixel((8, 8)), (0, 128, 0))
            self.assertEqual(client.post(f"/api/projects/{job}/draft", json={"image": path}).status_code, 422)
            self.assertEqual(client.post(url, files={"file": ("fake.jpg", b"bad")}).status_code, 422)
            with patch.object(files, "REFERENCE_LIMIT", 10):
                self.assertEqual(client.post(url, files=upload).status_code, 413)
            rows = {p["id"]: p for p in client.get("/api/projects").json()["projects"]}
            self.assertEqual(rows[job]["reference_name"], "owl.png")
            self.assertEqual(rows[job]["reference_image"], path)
            self.assertFalse(rows[job]["draft_images"])
            self.assertFalse(rows[other]["reference_image"])
            new = client.post(url, files=upload).json()["reference_image"]
            self.assertNotEqual(path, new)
            self.assertFalse((Path(tmp) / path).exists())
            self.assertEqual(client.delete(url).json()["reference_image"], "")
            self.assertFalse((Path(tmp) / new).exists())

    def test_describe_reference_drafting(self):
        from starlette.testclient import TestClient
        from memory import open_store
        import app
        import artifacts
        import graph

        reference = "inputs/references/owl.png"
        draft = "outputs/generated.png"
        report = {"state": "awaiting_approval", "report": {"stages": {"image": {"file": draft}}}}
        with (tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, U1_ROOT=tmp,
                U1_MEMORY_DB=tmp + "/memory.sqlite", U1_ARTIFACT_DIR=tmp + "/artifacts"),
              patch.object(graph, "GRAPH_DB", Path(tmp) / "graph.sqlite"),
              patch.object(graph, "image_review_ready", return_value=True),
              patch("agent.draft_brief", return_value="Owl on a branch"),
              patch.object(graph, "pipeline_request", return_value={"id": "flux"}) as pipeline,
              patch.object(graph, "wait_for_pipeline", return_value=report),
              patch.object(app, "pipeline_request") as simple,
              patch.object(app, "wait_for_pipeline_job", return_value=report)):
            client = TestClient(app.app)
            job = open_store().create_job("owl")
            artifacts.save_state(job, reference_image=reference)
            turn = {"job_id": job, "prompt": "An owl on a branch", "channel": "pipeline"}
            result = client.post("/api/chat", json={**turn, "describe": True}).json()
            self.assertEqual(result.get("stage"), "await_review", result)
            self.assertEqual(pipeline.call_args.args[1]["image"], reference)
            self.assertEqual(artifacts.load_state(job)["draft_images"], [draft])
            client.post("/api/chat", json={**turn, "image": draft})
            self.assertEqual(pipeline.call_args.args[0], "/jobs/flux/redraft")
            self.assertEqual(pipeline.call_args.args[1]["image"], draft)
            url = f"/api/projects/{job}/simple-redraft"
            self.assertEqual(client.post(url, json={"feedback": "bigger eyes"}).status_code, 200)
            self.assertEqual(simple.call_args.args[1]["image"], reference)
            artifacts.save_state(job, review="awaiting_mesh")
            client.post("/api/chat", json={**turn, "describe": True})
            self.assertEqual(pipeline.call_args.args[0], "/jobs")
            self.assertEqual(pipeline.call_args.args[1]["image"], reference)
            client.delete(f"/api/projects/{job}/reference")
            client.post("/api/chat", json={**turn, "describe": True})
            self.assertNotIn("image", pipeline.call_args.args[1])

    def test_project_image_profile(self):
        from starlette.testclient import TestClient
        import app
        import artifacts
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, U1_ARTIFACT_DIR=tmp), patch("memory.open_store") as store:
            store.return_value.get_job.return_value = {"id": "draft-test"}
            client = TestClient(app.app)
            url = "/api/projects/draft-test/image-profile"
            self.assertEqual(client.post(url, json={"image_profile": "fast"}).status_code, 200)
            self.assertEqual(client.post(url, json={"image_profile": "invalid"}).status_code, 422)
            self.assertEqual(artifacts.load_state("draft-test")["image_profile"], "fast")
            store.return_value.get_job.return_value = None
            self.assertEqual(client.post(url, json={"image_profile": "quality"}).status_code, 404)

    def test_rejects_remote_endpoints(self):
        """Protects local_host rejecting example.com and normalize_base
        refusing https://api.openai.com/v1.
        """
        self.assertFalse(local_host("example.com"))
        with self.assertRaises(ValueError):
            normalize_base("https://api.openai.com/v1")

    def test_accepts_loopback(self):
        """Protects 127.0.0.1 as local and stripping a trailing /v1 from
        the stored base URL.
        """
        self.assertTrue(local_host("127.0.0.1"))
        self.assertEqual(normalize_base("http://127.0.0.1:8080/v1"), "http://127.0.0.1:8080")

    def test_probe_local_openai_server(self):
        """Protects probe() against a real ThreadingHTTPServer on port 0
        that advertises model local-test.
        """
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
            server.server_close()

    def test_skill_and_mcp_manifest(self):
        """Protects on-disk skill, MCP names, Containerfile, install/run/
        stop scripts, Makefile targets, and many pod UI/API strings so a
        missing feature flag fails the inventory check.
        """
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
        self.assertIn("Qwen2.5-7B-Instruct", boot)
        self.assertIn("Frontier API key", boot)
        run = (ROOT / "pod/run.sh").read_text(encoding="utf-8")
        self.assertIn("model_boot.py", run)
        self.assertIn("sandbox", run)
        self.assertIn("U1_DEV", run)
        makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
        self.assertIn("pod-dev", makefile)
        self.assertIn("pod-build", makefile)
        stop = (ROOT / "pod/stop.sh").read_text(encoding="utf-8")
        self.assertIn("pipeline_service.py", stop)
        self.assertIn("image_service.py", stop)
        self.assertIn("gpu_coord.py", stop)
        self.assertIn("8081", stop)
        self.assertIn("Interrupted by service shutdown", (ROOT / "pipeline_service.py").read_text())
        self.assertIn("stop.sh", run)
        self.assertIn("setsid", run)
        self.assertTrue((ROOT / "u1_dev.py").is_file())
        app = (ROOT / "pod/app.py").read_text(encoding="utf-8")
        self.assertIn("/download.zip", app)
        self.assertIn("Download project outputs", (ROOT / "pod/index.html").read_text(encoding="utf-8"))
        self.assertIn("inspect_stl", skill)
        self.assertIn("/api/upload", app)
        self.assertTrue((ROOT / "inspect_stl.py").is_file())
        self.assertIn("Project memory", skill)
        self.assertIn("memory_read", skill)
        self.assertTrue((ROOT / "pod/memory.py").is_file())
        self.assertTrue((ROOT / "pod/graph.py").is_file())
        self.assertIn("Job graph", skill)
        self.assertIn("langgraph", (ROOT / "pod/Containerfile").read_text(encoding="utf-8"))
        self.assertIn("Viewer markup", skill)
        self.assertTrue((ROOT / "pod/markup.py").is_file())
        self.assertIn("/api/markup", app)
        self.assertIn("/api/projects", app)
        html = (ROOT / "pod/index.html").read_text(encoding="utf-8")
        self.assertIn("Create project", html)
        self.assertIn("projectPickHeader", html)
        self.assertIn("newProjectHeader", html)
        self.assertIn("projectNameHeader", html)
        self.assertIn("Choose project", html)
        self.assertIn("pipelinePickHeader", html)
        self.assertIn("Pull parts into Agentic CAD", html)
        self.assertIn("Approve selected image and generate 3D", html)
        self.assertIn("Continue to PartCrafter", html)
        self.assertIn('id="partBoxes"', html)
        joints = (ROOT / "pod/joints.js").read_text(encoding="utf-8")
        self.assertIn('data-k="size_mm"', joints)
        self.assertIn('data-size="-1"', joints)
        self.assertIn('data-size="1"', joints)
        self.assertIn('data-k="axis"', joints)
        self.assertIn('data-nudge', joints)
        self.assertIn('id="pipeParts" type="number" min="1" max="16" value="9"', html)
        self.assertIn("U1 bed 270 × 270 mm", html)
        self.assertIn("model centered", html)
        self.assertIn("/reconstruct", app)
        self.assertIn("/parts", app)
        self.assertIn("Simple redraft", html)
        self.assertIn("Full redraft", html)
        self.assertIn("/simple-redraft", app)
        self.assertIn('id="cancelJob"', html)
        self.assertIn("/cancel", html)
        self.assertIn("Feedback for the agent", html)
        self.assertIn("No image selected", html)
        self.assertIn("draft_chosen", app)
        self.assertIn("draftGallery", html)
        self.assertIn("Draft count", html)
        self.assertIn("draftCount", html)
        self.assertIn("/draft-count", app)
        self.assertIn("/mesh-detail", app)
        self.assertIn(">512</option>", html)
        self.assertIn("generate 3D again", html)
        self.assertIn("3D assets created, move to Agentic CAD for further refinement", html)
        self.assertIn("Flux LoRA", html)
        self.assertIn("Design request", html)
        self.assertIn("refine a part from the Image", html)
        self.assertIn("chat.hidden = !allowed", html)
        self.assertIn("/api/loras", app)
        self.assertIn("/lora", app)
        self.assertIn('value="triposr"', html)
        self.assertNotIn('value="trellis"', html)
        self.assertNotIn("TRELLIS.2-4B", html)
        self.assertIn("pipelineStatus", html)
        self.assertIn('id="explode"', html)
        self.assertNotIn("pipeJoint", html)
        for marker in ("cadWorkspace", "imageWorkspace", "pipelineTabs", "cadTabs", 'data-step="4"'):
            self.assertIn(marker, html)
        self.assertIn("conversationLog", html)
        self.assertIn("GPU coordinator", skill)
        self.assertTrue((ROOT / "gpu_coord.py").is_file())
        self.assertIn("gpu_coord.py", run)
        self.assertIn("/recon", app)
        self.assertIn("/pipeline", app)
        self.assertIn("/handoff", app)
        self.assertTrue((ROOT / "pod/artifacts.py").is_file())
        self.assertIn("job artifacts", skill)
        self.assertIn("Flux LoRA", skill)
        self.assertIn("already working on a request", app)
        self.assertIn("Wait for the current Flux draft", (ROOT / "pod/graph.py").read_text(encoding="utf-8"))
        self.assertIn("agentBusy", html)
        self.assertIn("pipeDraft", html)
        self.assertIn("workProgress", html)
        self.assertIn("downloadUrl", html)
        self.assertIn("projectRel", html)
        self.assertIn("/api/progress", app)
        self.assertIn("callback_on_step_end", (ROOT / "image_service.py").read_text(encoding="utf-8"))
        self.assertIn("live_progress", (ROOT / "image_service.py").read_text(encoding="utf-8"))
        self.assertIn("setTimeout(refreshProgress,", html)
        self.assertNotIn("setInterval(refreshProgress", html)
        self.assertIn("data.detail", html)

    def test_progress_keeps_job_failure_and_lost_connection_distinct(self):
        import asyncio
        import app

        async def run():
            with patch.object(app, "_gpu", app.Snapshot(2)), patch.object(app, "_image", app.Snapshot(1)), \
                    patch.object(app, "image_status", return_value={"service": True, "busy": False}), \
                    patch.object(app, "gpu_status", return_value={"service": True}), \
                    patch("artifacts.load_state", return_value={"pipeline_id": "test"}), \
                    patch.object(app, "pipeline_request") as job:
                job.return_value = ({"state": "failed", "error": "mesh failed", "action": "approve"}, 200)
                failed = await app.work_progress("test")
                self.assertEqual(failed["pipeline"]["error"], "mesh failed")
                self.assertEqual(failed["message"], "Job failed")
                job.side_effect = TimeoutError("No response")
                unknown = await app.work_progress("test")
                self.assertEqual(unknown["pipeline"]["state"], "unknown")
                self.assertIn("No response", unknown["pipeline"]["error"])
                self.assertNotEqual(unknown["message"], "Idle")
        asyncio.run(run())

    def test_inspect_and_adjust_stl(self):
        """Protects inspect_file dimensions of a 10x20x30 box and
        adjust_file scale=2 sit_on_bed leaving the source file in place.
        Units: millimetres.
        """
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
        """Protects safe_upload_name sanitizing spaces, rejecting .txt,
        and safe_download rejecting parent traversal and pod/app.py.
        """
        from files import safe_download, safe_upload_name
        self.assertEqual(safe_upload_name("Bracket Part.stl"), "Bracket_Part.stl")
        with self.assertRaises(ValueError):
            safe_upload_name("notes.txt")
        with self.assertRaises(ValueError):
            safe_download("../README.md")
        with self.assertRaises(ValueError):
            safe_download("pod/app.py")

    def test_memory_job_dimension_isolation_and_restart(self):
        """Protects per-job facts, rename, SQLite persistence across
        MemoryStore instances, forget(), and write() dropping secrets
        and /etc/passwd paths.
        """
        from memory import MemoryStore, extract_facts, record_facts
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "u1-memory.sqlite"
            store = MemoryStore(db)
            job_a = store.create_job("spacer")
            job_b = store.create_job("hinge")
            self.assertTrue(store.get_job(job_a))
            listed = {item["id"]: item["title"] for item in store.list_jobs()}
            self.assertEqual(listed[job_a], "spacer")
            self.assertEqual(store.rename_job(job_b, "hinge kit")["title"], "hinge kit")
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

    def test_humanoid_detail_default_and_subframe(self):
        import app
        from starlette.testclient import TestClient
        from memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,U1_ROOT=tmp,
                U1_MEMORY_DB=tmp+"/memory.sqlite",U1_ARTIFACT_DIR=tmp+"/artifacts"):
            job=MemoryStore().create_job("figure")
            client=TestClient(app.app)
            url=f"/api/projects/{job}/joints/"
            response=client.post(url+"draft",json=dict(description="5 mm pin on a 100 mm humanoid",source="template"))
            self.assertEqual(response.status_code,200,response.text[:200])
            initial=response.json()["plan"]
            self.assertEqual(len(initial["joints"]),23)
            self.assertFalse(initial["subframe"])
            self.assertFalse(initial["notes"])
            response=client.post(url+"detail",json=dict(preset="Women / Pear",armored=True))
            self.assertEqual(response.status_code,200,response.text[:200])
            frame=response.json()["plan"]
            self.assertTrue(frame["armored"] and frame["subframe"])
            self.assertEqual(len(frame["objects"]),24)
            self.assertEqual(len({p["joint_id"] for p in frame["scene"] if "joint_id" in p}),23)
            self.assertFalse(frame["notes"])
            self.assertNotEqual(initial["preview"],frame["preview"])
            self.assertTrue((Path(tmp)/initial["preview"]).is_file())
            self.assertEqual(client.post(url+"detail",json={"height":90}).status_code,422)

    def test_character_handoff_before_partcrafter(self):
        import app
        from starlette.testclient import TestClient
        from artifacts import record_mesh, set_pipeline
        from memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, U1_ROOT=tmp,
                U1_MEMORY_DB=tmp+"/memory.sqlite",U1_ARTIFACT_DIR=tmp+"/artifacts"):
            job=MemoryStore().create_job("character")
            set_pipeline(job,"text-image-3d")
            mesh="outputs/figure.stl"
            record_mesh(job,mesh)
            client=TestClient(app.app)
            url=f"/api/projects/{job}/joints/character"
            with patch("joint_plan.fit_character",return_value=dict(message="done",report="fit.json")) as fit:
                self.assertEqual(client.post(url,json={"model":"outputs/other.stl"}).status_code,422)
                fit.assert_not_called()
                response=client.post(url,json=dict(model=mesh,armored=True,preset="Men / Lean"))
                self.assertEqual(response.status_code,200,response.text)
                fit.assert_called_once_with(job,mesh,"Men / Lean",True,177.8,"auto")

    def test_design_request_is_cad_or_part_refinement(self):
        """Protects design_request_allowed: true for code-3d, false for
        text-image-3d until record_parts, then true again.
        """
        from artifacts import design_request_allowed, record_parts, set_pipeline
        from memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "u1-memory.sqlite"
            artifacts = Path(tmp) / "artifacts"
            with patch.dict(os.environ, {"U1_MEMORY_DB": str(db), "U1_ARTIFACT_DIR": str(artifacts)}):
                store = MemoryStore(db)
                job_id = store.create_job("owl")
                set_pipeline(job_id, "code-3d")
                self.assertTrue(design_request_allowed(job_id))
                set_pipeline(job_id, "text-image-3d")
                self.assertFalse(design_request_allowed(job_id))
                record_parts(job_id, ["outputs/owl-part.stl"])
                self.assertTrue(design_request_allowed(job_id))

    def test_graph_routes_checkpoints_and_resumes(self):
        """Protects run_job asking for millimetres when sizes are missing,
        checkpoint_stage restoring ask, then a patched run_code_3d finishing
        the same job_id with 24 mm in memory. Route is forced to code-3d.
        """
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
        """Protects a second MemoryStore reading the 24 mm fact and job id
        from the same SQLite file.
        """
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

    def test_markup_tags_stay_local_and_preview(self):
        """Protects save_item, apply_preview writing a file, get_job note,
        rejection of ../README.md, and list_models skipping a fake STL
        whose contents are not a mesh.
        """
        import trimesh
        from markup import apply_preview, get_job, save_item
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs").mkdir()
            (root / "outputs").mkdir()
            (root / "data").mkdir()
            source = root / "inputs" / "cog.stl"
            trimesh.creation.box(extents=[10, 10, 4]).export(str(source))
            with patch.dict(os.environ, {
                "U1_ROOT": str(root),
                "U1_MARKUP_PATH": str(root / "data" / "u1-markup.json"),
                "U1_MEMORY_DB": str(root / "data" / "u1-memory.sqlite"),
            }):
                job = save_item("job1", {
                    "file": "inputs/cog.stl",
                    "tag": "cog",
                    "note": "Make this part 20% larger",
                    "hit_mm": [1, 2, 3],
                    "scale": 1.2,
                })
                self.assertEqual(job["items"][0]["tag"], "cog")
                preview = apply_preview("job1", job["items"][0]["id"])
                self.assertTrue((root / preview["path"]).is_file())
                self.assertEqual(get_job("job1")["items"][0]["note"], "Make this part 20% larger")
                with self.assertRaises(ValueError):
                    save_item("job1", {"file": "../README.md", "tag": "bad"})
                fake = root / "outputs" / "final_car.stl"
                fake.write_text("Final assembled sports car.\n", encoding="utf-8")
                from markup import list_models
                listed = [item["path"] for item in list_models()]
                self.assertIn("inputs/cog.stl", listed)
                self.assertNotIn("outputs/final_car.stl", listed)

    def test_artifact_packet_replaces_raw_transcript(self):
        """Protects record_* helpers, draft_chosen toggling, feedback in
        context_packet, the instruction not to rely on a raw transcript,
        and conversation.jsonl append/read.
        """
        from artifacts import append_feedback, context_packet, record_brief, record_draft, record_request
        from memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs").mkdir()
            (root / "data").mkdir()
            image = root / "inputs" / "draft.png"
            image.write_bytes(b"png")
            with patch.dict(os.environ, {
                "U1_ROOT": str(root),
                "U1_ARTIFACT_DIR": str(root / "data" / "artifacts"),
                "U1_MEMORY_DB": str(root / "data" / "u1-memory.sqlite"),
            }):
                store = MemoryStore(root / "data" / "u1-memory.sqlite")
                job_id = store.create_job("owl")
                record_request(job_id, "Make a small owl figurine 80 mm tall.")
                record_brief(job_id, "A single owl figurine with a flat base")
                record_draft(job_id, "pipe1", image, "A single owl figurine with a flat base")
                from artifacts import load_state, select_draft
                self.assertFalse(load_state(job_id).get("draft_chosen"))
                select_draft(job_id, image)
                self.assertTrue(load_state(job_id).get("draft_chosen"))
                select_draft(job_id, "")
                self.assertFalse(load_state(job_id).get("draft_chosen"))
                append_feedback(job_id, "Make the base thicker")
                packet = context_packet(job_id)
                self.assertIn("Flux brief:", packet)
                self.assertIn("Make the base thicker", packet)
                self.assertIn("awaiting_approval", packet)
                self.assertNotIn("raw chat transcript.", packet.split("Use these artifacts as the working context.")[0])
                self.assertIn("Do not rely on a raw chat transcript.", packet)
                from artifacts import append_conversation, read_conversation
                append_conversation(job_id, "user", "Make the base thicker", channel="pipeline")
                append_conversation(job_id, "agent", "Redrafted the Flux image.", channel="pipeline")
                log = read_conversation(job_id)
                self.assertEqual(log[-2]["role"], "user")
                self.assertEqual(log[-1]["text"], "Redrafted the Flux image.")
                self.assertTrue((root / "data" / "artifacts" / job_id / "conversation.jsonl").is_file())

    def test_project_downloads_stay_in_project_folder(self):
        """Protects ensure_project_outputs, project_file stripping host and
        /app prefixes, list_downloads scoped to the job, empty list without
        a job, and ignoring a memory row that points at another project.
        """
        from artifacts import ensure_project_outputs, record_draft
        from files import list_downloads
        from memory import MemoryStore
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs").mkdir()
            (root / "outputs").mkdir()
            (root / "data").mkdir()
            other = root / "outputs" / "other-project.stl"
            other.write_text("solid other\nendsolid other\n", encoding="utf-8")
            with patch.dict(os.environ, {
                "U1_ROOT": str(root),
                "U1_MEMORY_DB": str(root / "data" / "u1-memory.sqlite"),
                "U1_ARTIFACT_DIR": str(root / "data" / "artifacts"),
            }):
                store = MemoryStore(root / "data" / "u1-memory.sqlite")
                job_id = store.create_job("owl")
                folder = ensure_project_outputs(job_id)
                self.assertEqual(folder, root / "outputs" / "owl")
                draft = folder / "draft.png"
                draft.write_bytes(b"png")
                record_draft(job_id, "pipe1", draft, "owl draft")
                from memory import project_file
                host_path = "/home/ojoseph/u1-print-studio/outputs/owl/draft.png"
                self.assertEqual(project_file(host_path), "outputs/owl/draft.png")
                self.assertEqual(project_file("/app/outputs/owl/draft.png"), "outputs/owl/draft.png")
                listed = [item["path"] for item in list_downloads(job_id)]
                self.assertIn("outputs/owl/draft.png", listed)
                self.assertNotIn(".project", "".join(listed))
                self.assertNotIn("outputs/other-project.stl", listed)
                self.assertEqual(list_downloads(), [])
                store.write(job_id, "file", "outputs/other-project.stl", "outputs/other-project.stl", exact=True)
                listed = [item["path"] for item in list_downloads(job_id)]
                self.assertNotIn("outputs/other-project.stl", listed)

    def test_pipeline_busy_covers_in_flight_drafts(self):
        """Protects pipeline_busy true for queued/drafting/reconstructing/
        crafting and false for awaiting_approval, awaiting_mesh, failed.
        Skips if LangGraph is not installed outside the pod image.
        """
        try:
            from graph import pipeline_busy
        except ImportError:
            self.skipTest("LangGraph is installed in the pod image")
        self.assertTrue(pipeline_busy({"state": "queued"}))
        self.assertTrue(pipeline_busy({"state": "drafting"}))
        self.assertTrue(pipeline_busy({"state": "reconstructing"}))
        self.assertTrue(pipeline_busy({"state": "crafting"}))
        self.assertFalse(pipeline_busy({"state": "awaiting_approval"}))
        self.assertFalse(pipeline_busy({"state": "awaiting_mesh"}))
        self.assertFalse(pipeline_busy({"state": "failed"}))

    def test_discover_records_local_only(self):
        """Protects discover() listing only loopback, localhost, or host.*
        container gateway URLs. Hits the live machine; no remote APIs.
        """
        report = discover()
        for item in report["endpoints"]:
            self.assertTrue(item["base_url"].startswith("http://127.") or "localhost" in item["base_url"]
                            or "host." in item["base_url"])


if __name__ == "__main__":
    unittest.main()
