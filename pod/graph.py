"""Local LangGraph job controller for the disconnected U1 design pod.

app.complete calls run_job() for each design or pipeline chat turn. The
compiled graph is:

  START -> prepare -> route -> ask | code_3d | pipeline
  code_3d / pipeline -> inspect | fail | review | (retry same node)
  ask, inspect, review, fail -> END

JobState is checkpointed in data/u1-graph.sqlite (U1_GRAPH_DB) with
thread_id = job_id. Each HTTP turn starts a new ainvoke with retries=0;
the checkpoint is used so checkpoint_stage() can report the last stage.
Project facts live in memory.py; Flux review files live in artifacts.py.
code_3d calls agent.chat. pipeline talks to the GPU pipeline on port 47833.

LangChain/LangSmith tracing is forced off so the disconnected pod does
not try to phone home.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from memory import extract_facts, open_store, record_facts
from markup import job_summary

ROOT = Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()
GRAPH_DB = Path(os.environ.get("U1_GRAPH_DB", ROOT / "data" / "u1-graph.sqlite"))
# Mechanical keywords that trigger the missing-dimension question in prepare.
MECHANICAL_RE = re.compile(
    r"\b(spacer|bore|hinge|arm|joint|bracket|shaft|socket|clearance|mechanical|kit|assembly)\b",
    re.I,
)
# After this many failures of the same modeling node, the graph goes to fail.
MAX_RETRIES = 2
# Phrases that count as approving a Flux draft or reconstructed mesh.
# Approval language used by run_pipeline_stage for draft reconstruct and
# for continuing from a reconstructed mesh to PartCrafter.
APPROVE_RE = re.compile(
    r"\b(approve|approved|looks good|go ahead|proceed|use this(?: image| draft)?|continue to (?:3d|triposr|parts?))\b",
    re.I,
)

os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("LANGCHAIN_ENDPOINT", "")


# ---------------------------------------------------------------------------
# Graph state and checkpoint path
# ---------------------------------------------------------------------------

class JobState(TypedDict, total=False):
    """LangGraph state for one job turn. All keys are optional (total=False).

    job_id: memory/artifact project id, also the checkpoint thread_id
    prompt: latest user text for this turn
    messages: chat messages passed into agent.chat on the CAD path
    route / route_reason: code-3d or text-image-3d and why
    stage: next node hint (route, ask, code-3d, text-image-3d, inspect,
           await_review, done, failed)
    reply / error: user-facing text
    retries: modeling-node failure count this invoke
    channel: "cad" or "pipeline" from app.complete
    files / missing / transcript / pipeline: outputs, dimension gaps,
           tool transcript, and the pipeline job report
    """
    job_id: str
    prompt: str
    messages: list
    route: str
    route_reason: str
    stage: str
    reply: str
    error: str
    retries: int
    channel: str
    describe: bool
    files: list
    missing: list
    transcript: list
    pipeline: dict


def graph_db_path():
    """Ensure the checkpoint directory exists and return GRAPH_DB."""
    GRAPH_DB.parent.mkdir(parents=True, exist_ok=True)
    return GRAPH_DB


# ---------------------------------------------------------------------------
# Hardware readiness and mechanical-dimension gates
# ---------------------------------------------------------------------------

def image_review_ready():
    """True when Flux draft review is plausible on this machine.

    First asks agent.pipeline_route: hardware_ok or any listed GPU counts.
    If that import/call fails, falls back to gpu_assign.sufficient().
    Any exception in the fallback returns False so routing stays on CAD.
    """
    try:
        from agent import pipeline_route
        route = pipeline_route() or {}
        if route.get("hardware_ok"):
            return True
        gpus = ((route.get("gpus") or {}).get("gpus")) or []
        if gpus:
            return True
    except Exception:
        pass
    try:
        sys_path_root = str(ROOT)
        if sys_path_root not in __import__("sys").path:
            __import__("sys").path.insert(0, sys_path_root)
        from gpu_assign import sufficient
        return sufficient()
    except Exception:
        return False


def current_route():
    """Return {"path", "reason"} from the pipeline/GPU router, defaulting to code-3d."""
    from agent import pipeline_route
    route = pipeline_route() or {}
    path = route.get("path") if isinstance(route, dict) else None
    return {
        "path": path if path in {"code-3d", "text-image-3d"} else "code-3d",
        "reason": (route or {}).get("reason", "") if isinstance(route, dict) else "",
    }


def wants_mechanical(prompt, store, job_id):
    """True if the prompt looks mechanical or the job already stored a dimension."""
    if MECHANICAL_RE.search(prompt or ""):
        return True
    return any(row["kind"] == "dimension" for row in store.read(job_id))


def missing_dimensions(prompt, store, job_id):
    """Return ["critical dimensions in millimeters"] when a mechanical job has no sizes.

    Empty list if the job is not mechanical, memory already has a dimension,
    or extract_facts finds a dimension in this prompt.
    """
    if not wants_mechanical(prompt, store, job_id):
        return []
    if any(row["kind"] == "dimension" for row in store.read(job_id)):
        return []
    if extract_facts(prompt, source="user") and any(
        fact["kind"] == "dimension" for fact in extract_facts(prompt, source="user")
    ):
        return []
    return ["critical dimensions in millimeters"]


# ---------------------------------------------------------------------------
# Graph nodes: prepare, route, ask
# ---------------------------------------------------------------------------

def prepare(state: JobState) -> JobState:
    """Create/touch the job, record facts and markup, and compute missing sizes.

    Side effects: memory job row, project outputs folder, extracted facts,
    markup summary appended to the prompt, request.txt, graph_stage=prepare.
    Returns job_id, stage "route", retries, cleared error, and missing list.
    """
    # prepare: create or touch the job, ensure the project outputs folder, record
    # user facts, append viewer markup to the prompt, write request.txt, and
    # compute missing dimensions. Returns stage route for the next node.
    store = open_store()
    prompt = state.get("prompt") or ""
    job_id = store.create_job(title=prompt[:80], job_id=state.get("job_id"))
    from artifacts import ensure_project_outputs
    ensure_project_outputs(job_id)
    if prompt:
        record_facts(store, job_id, extract_facts(prompt, source="user"))
    markup = job_summary(job_id)
    if markup:
        store.write(job_id, "markup", "job_markup", markup[:1200], exact=True)
        prompt = prompt + "\n\nManual model markup from the viewer:\n" + markup
    from artifacts import record_request
    record_request(job_id, prompt)
    store.write(job_id, "decision", "graph_stage", "prepare", exact=True)
    return {
        "job_id": job_id,
        "stage": "route",
        "retries": int(state.get("retries") or 0),
        "error": "",
        "missing": missing_dimensions(prompt, store, job_id),
    }


def max_retries():
    """Retry budget from the Settings panel, defaulting to MAX_RETRIES."""
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import gen_settings
    return gen_settings.overrides("llm").get("retries", MAX_RETRIES)


async def first_joint_draft(job_id):
    """Fit the first joint draft onto freshly made PartCrafter parts.

    Runs joint_plan.draft_for_parts in a worker thread. On failure, stores a
    rejection fact and returns None so PartCrafter success is not rolled back.
    app.projects_parts and run_pipeline_stage call this after parts land.
    """
    import asyncio
    try:
        from joint_plan import draft_for_parts
        return await asyncio.to_thread(draft_for_parts, job_id)
    except Exception as exc:
        open_store().write(job_id, "rejection", "joint_draft", str(exc)[:400], exact=True)
        return None


def joint_request(job_id, prompt):
    """True if a joint plan already exists or the prompt asks for articulation."""
    try:
        from joint_plan import load_plan, wants_draft
        return bool(load_plan(job_id)) or wants_draft(job_id, prompt)
    except Exception:
        return False


def route_job(state: JobState) -> JobState:
    """Choose code-3d vs text-image-3d and the next stage for this turn.

    Channel cad always stays on code-3d. Channel pipeline prefers
    text-image-3d unless Flux review is unavailable. Other channels honor
    the project's pipeline_choice, then prompt keywords, then GPU readiness
    for non-mechanical jobs. An in-flight Flux review on the pipeline
    channel forces text-image-3d. Missing dimensions send CAD jobs to ask
    unless a joint request is in play (joint drafts use best-effort sizes).
    Side effects: memory path and graph_stage facts.
    """
    # route_job chooses code-3d vs text-image-3d and the next stage for this turn.
    # Channel, stored pipeline_choice, prompt keywords, GPU readiness, in-flight
    # review, missing dimensions, and joint requests all participate.
    store = open_store()
    job_id = state["job_id"]
    chosen = current_route()
    prompt = (state.get("prompt") or "").lower()
    from artifacts import load_state
    selected = load_state(job_id).get("pipeline_choice")
    channel = state.get("channel") or "cad"
    # Branch: CAD channel always stays on code-3d, including part refinement.
    if channel == "cad":
        chosen = {"path": "code-3d", "reason": "Design request stays on Agentic CAD or image-pipeline part refinement."}
    # Branch: pipeline channel prefers text-image-3d because the Flux form owns review.
    elif channel == "pipeline":
        chosen = {"path": "text-image-3d", "reason": "The image pipeline form owns Flux draft review."}
        # Branch: pipeline channel but Flux review is not plausible on this machine.
        if not image_review_ready():
            store.write(job_id, "rejection", "text-image-3d", chosen["reason"] or "GPU pipeline unavailable", exact=True)
            chosen = {"path": "code-3d", "reason": "Flux review is unavailable; using Agentic CAD."}
    # Branch: any other channel honors stored choice, then prompt keywords, then GPU.
    else:
        # Branch: the project already stored a pipeline_choice.
        if selected in {"code-3d", "text-image-3d"}:
            chosen = {"path": selected, "reason": "The project pipeline selection is " + selected + "."}
            # Branch: stored text-image-3d, but Flux review is unavailable.
            if selected == "text-image-3d" and not image_review_ready():
                chosen = {"path": "code-3d", "reason": "Text-image-3D was selected, but Flux review is unavailable; using Agentic CAD."}
        # Branch: the user explicitly asked for the Agentic CAD path. This overrides
        # the stored choice because it is a separate if, not an elif of selected.
        if "code-3d" in prompt or "code to 3d" in prompt or "agentic cad" in prompt:
            chosen = {"path": "code-3d", "reason": "The user asked for the Agentic CAD path."}
        # Branch: Flux keywords, and the CAD-keyword branch did not match.
        elif "text-image-3d" in prompt or "text to image" in prompt or "flux" in prompt:
            # Branch: user asked for Flux, current choice is not already text-image-3d,
            # and review is unavailable. A rejection row is written.
            if chosen["path"] != "text-image-3d" and not image_review_ready():
                store.write(job_id, "rejection", "text-image-3d", chosen["reason"] or "GPU pipeline unavailable", exact=True)
                chosen = {"path": "code-3d", "reason": chosen["reason"] or "GPU pipeline unavailable; using code-to-3D."}
            # Branch: user asked for Flux and either review is ready or the path is already
            # text-image-3d. The path becomes text-image-3d.
            else:
                chosen = {"path": "text-image-3d", "reason": "The user asked for a collaborative Flux draft review."}
        # Branch: no stored choice, Flux review is ready, and the job is not mechanical.
        # Mechanical jobs stay on whatever chosen currently is (usually code-3d).
        elif not selected and image_review_ready() and not wants_mechanical(state.get("prompt") or "", store, job_id):
            chosen = {"path": "text-image-3d", "reason": "Flux is ready for a collaborative draft before 3D."}
    review = load_state(job_id)
    # A reference needs Flux. Do not silently route an image request to text-only CAD.
    needs_flux = channel == "pipeline" and (
        review.get("reference_image") or review.get("review") in {"awaiting_approval", "awaiting_mesh"}
    )
    if needs_flux:
        chosen = {"path": "text-image-3d", "reason": "A project image or mesh is in use."}
    store.write(job_id, "path", "modeling_path", chosen["path"], exact=True)
    store.write(job_id, "decision", "graph_stage", "route", exact=True)
    # Stage branch: in-flight pipeline review always goes to the pipeline node.
    if needs_flux:
        stage = "text-image-3d"
    # Stage branch: CAD job missing dimensions, but a joint draft is in play.
    # Joint drafts start from best-effort sizes, so the dimension question is skipped.
    elif channel == "cad" and state.get("missing") and joint_request(job_id, state.get("prompt") or ""):
        # Joint drafts start from best-effort sizes, so they skip the dimension question.
        stage = chosen["path"]
    # Stage branch: ask when missing dimensions remain; otherwise enter chosen path.
    else:
        stage = "ask" if state.get("missing") else chosen["path"]
    return {"route": chosen["path"], "route_reason": chosen["reason"], "stage": stage}


def ask_user(state: JobState) -> JobState:
    """Stop the turn with a question about missing millimeter dimensions.

    Stores the open question in memory. The next user turn re-enters prepare
    with the new prompt; this node does not wait inside the graph.
    """
    # job_id and prompt come from graph state. graph_stage is recorded before branching.
    store = open_store()
    question = "What critical dimensions in millimeters are still missing for this job?"
    store.write(state["job_id"], "question", "open_question", question, exact=True)
    store.write(state["job_id"], "decision", "graph_stage", "ask", exact=True)
    return {
        "stage": "ask",
        "reply": question + " Stored facts stay in job memory; reply with the missing sizes to continue.",
    }


# ---------------------------------------------------------------------------
# Agentic CAD node
# ---------------------------------------------------------------------------

async def run_code_3d(state: JobState) -> JobState:
    """Ensure a joint draft if needed, then run agent.chat for this CAD turn.

    Success returns stage inspect with the reply and tool transcript. If a
    draft was created, its message is prepended to the reply. Failure
    increments retries and returns stage code-3d until MAX_RETRIES, then
    failed. Side effect: graph_stage and rejection memory rows.
    """
    from agent import chat
    store = open_store()
    store.write(state["job_id"], "decision", "graph_stage", "code-3d", exact=True)
    try:
        import asyncio
        from joint_plan import draft_message, ensure_draft
        drafted = await asyncio.to_thread(ensure_draft, state["job_id"], state.get("prompt") or "")
        result = await chat(state.get("messages") or [{"role": "user", "content": state.get("prompt") or ""}],
                            job_id=state["job_id"])
        reply = result.get("reply") or ""
        if drafted:
            reply = draft_message(drafted) + "\n\n" + reply
        return {
            "stage": "inspect",
            "reply": reply,
            "transcript": result.get("transcript") or [],
            "error": "",
        }
    except Exception as exc:
        # Failure increments retries. stage stays code-3d until retries > MAX_RETRIES,
        # then becomes failed. The exception text is stored as a rejection.
        retries = int(state.get("retries") or 0) + 1
        store.write(state["job_id"], "rejection", "code-3d", str(exc)[:400], exact=True)
        return {"stage": "failed" if retries > max_retries() else "code-3d", "error": str(exc)[:400], "retries": retries}


# ---------------------------------------------------------------------------
# Pipeline HTTP helpers
# ---------------------------------------------------------------------------

def pipeline_request(path, payload=None, timeout=30):
    """GET or POST the local GPU pipeline and return parsed JSON.

    Base URL is U1_PIPELINE_URL or http://127.0.0.1:47833. HTTP errors raise
    RuntimeError with the service's error field when present. Unlike
    app.pipeline_request this does not catch URLError for a down service.
    """
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    base = os.environ.get("U1_PIPELINE_URL", "http://127.0.0.1:47833")
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(base + path, data=data, method="GET" if payload is None else "POST",
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode())
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error") or detail
        except json.JSONDecodeError:
            pass
        raise RuntimeError(detail or f"Pipeline request failed with HTTP {exc.code}") from exc


def pipeline_busy(report):
    """True while a pipeline job is queued or in a GPU stage (not waiting on the user)."""
    return str((report or {}).get("state") or "") in {"queued", "drafting", "running", "reconstructing", "crafting"}


async def wait_for_pipeline(key, wanted, store, job_id):
    """Poll GET /jobs/{key} up to 1050 times, 2 seconds apart (~35 minutes).

    Stops when state is in `wanted` or "failed". Each poll writes
    pipeline_state into memory. Returns the last report even if the wait
    expired without reaching a wanted state; the caller checks state.
    """
    import asyncio
    report = {}
    previous = None
    for _ in range(1050):
        report = await asyncio.to_thread(pipeline_request, f"/jobs/{key}")
        stage_name = report.get("state")
        if previous != stage_name:
            store.write(job_id, "decision", "pipeline_state", stage_name or "unknown", exact=True)
            previous = stage_name
        if stage_name == "cancelled":
            raise InterruptedError("Cancelled by user")
        if stage_name in wanted or stage_name == "failed":
            break
        await asyncio.sleep(2)
    return report


def pipeline_files(report):
    """Collect file, assembled and files paths from every pipeline stage report."""
    files = []
    stages = ((report.get("report") or {}).get("stages") or {})
    for stage in stages.values():
        if isinstance(stage, dict):
            for key_name in ("file", "assembled"):
                if stage.get(key_name):
                    files.append(str(stage[key_name]))
            files.extend(str(item) for item in stage.get("files") or [])
    return files


# ---------------------------------------------------------------------------
# Image pipeline node: draft, redraft, reconstruct, PartCrafter
# ---------------------------------------------------------------------------

async def run_pipeline_stage(state: JobState) -> JobState:
    """Advance the Flux -> mesh -> parts review machine for one user turn.

    Reads artifacts.load_state review:
      awaiting_mesh: wait if busy; approve+PartCrafter if the prompt says so;
                     otherwise ask the user to inspect the mesh
      awaiting_approval + APPROVE_RE: reconstruct the selected draft
      done + PartCrafter/approve language: run PartCrafter again
      awaiting_approval or done with a pipeline_id: full Qwen redraft
      otherwise: first Flux draft from a new brief
    hold=True on LoRA/count fields keeps Flux loaded between review turns.
    Image-to-image redrafts pass the selected image at the settings denoise, default 0.40.
    Failures increment retries like run_code_3d. Returns stage await_review,
    inspect, text-image-3d (retry) or failed.
    """
    # run_pipeline_stage advances the Flux -> mesh -> parts review machine for one turn.
    # hold=True in lora_spec keeps Flux loaded between review turns.
    from agent import draft_brief
    from artifacts import (
        append_feedback,
        context_packet,
        load_state,
        read_text,
        record_approval,
        record_brief,
        record_draft,
        record_mesh,
        record_mesh_approval,
    )
    store = open_store()
    job_id = state["job_id"]
    prompt = state.get("prompt") or ""
    store.write(job_id, "decision", "graph_stage", "text-image-3d", exact=True)
    try:
        review = load_state(job_id)
        reference = review.get("reference_image", "")
        if state.get("describe"):
            # Returning to Describe starts a new brief, even with an old draft or mesh open.
            review["review"] = "idle"
        packet = context_packet(job_id, query=prompt)
        lora_spec = {
            "image_profile": review.get("image_profile", "auto"),
            "lora": review.get("lora") or "",
            "lora_scale": review.get("lora_scale") if review.get("lora_scale") is not None else 1.0,
            "lora_trigger": review.get("lora_trigger") or "",
            "hold": True,
            "count": review.get("draft_count") if review.get("draft_count") is not None else 3,
            "project_name": (store.get_job(job_id) or {}).get("title") or "",
        }
        # Branch: a reconstructed mesh is waiting. First check whether the pipeline is busy.
        if review.get("review") == "awaiting_mesh":
            key = review.get("pipeline_id")
            current = await asyncio.to_thread(pipeline_request, f"/jobs/{key}") if key else {}
            # Branch: mesh reconstruction still running. End the turn with await_review.
            if pipeline_busy(current):
                return {
                    "stage": "await_review",
                    "pipeline": current,
                    "files": state.get("files") or [],
                    "error": "",
                    "reply": "The reconstructed mesh is still being prepared. Wait for it to finish, then inspect it in the model viewer.",
                }
            # Branch: mesh is ready and the user approved or asked for PartCrafter.
            if APPROVE_RE.search(prompt) or "partcrafter" in prompt.lower():
                if not review.get("mesh_file"):
                    raise RuntimeError("Review the reconstructed mesh before PartCrafter")
                record_mesh_approval(job_id)
                await asyncio.to_thread(pipeline_request, f"/jobs/{key}/parts", {
                    "longest_mm": 100,
                    "num_parts": 9,
                    "job_id": job_id,
                    "project_name": lora_spec.get("project_name") or "",
                })
                report = await wait_for_pipeline(key, {"done"}, store, job_id)
                if report.get("state") != "done":
                    raise RuntimeError(report.get("error") or "PartCrafter failed after mesh review")
                files = pipeline_files(report)
                for path in files:
                    store.write(job_id, "file", path, path, exact=True)
                from artifacts import record_parts
                record_parts(job_id, [path for path in files if str(path).endswith(".stl")])
                await first_joint_draft(job_id)
                return {"stage": "inspect", "pipeline": report, "files": files, "error": "",
                        "reply": "3D assets created, move to Agentic CAD for further refinement"}
            # Branch: awaiting_mesh, not busy, and the prompt is not approval/PartCrafter.
            # Ask the user to inspect the mesh or start a new Flux draft.
            return {
                "stage": "await_review",
                "pipeline": current,
                "files": [review.get("mesh_file")] if review.get("mesh_file") else [],
                "error": "",
                "reply": "Inspect the reconstructed mesh in the model viewer. Continue to PartCrafter when the shape looks right, or start a new Flux draft if you want a different image.",
            }
        # Branch: a Flux draft is waiting and the prompt matches APPROVE_RE.
        if review.get("review") == "awaiting_approval" and APPROVE_RE.search(prompt):
            if not review.get("draft_image"):
                raise RuntimeError("Approve a Flux image before starting 3D")
            record_approval(job_id)
            key = review.get("pipeline_id")
            await asyncio.to_thread(pipeline_request, f"/jobs/{key}/approve", {
                "image": review.get("draft_image"),
                "longest_mm": 100,
                "resolution": review.get("mesh_detail") if review.get("mesh_detail") is not None else 384,
                "recon_backend": "triposr",
                "job_id": job_id,
                "project_name": lora_spec.get("project_name") or "",
            })
            report = await wait_for_pipeline(key, {"awaiting_mesh"}, store, job_id)
            if report.get("state") != "awaiting_mesh":
                raise RuntimeError(report.get("error") or "3D reconstruction failed after approval")
            recon = (((report.get("report") or {}).get("stages") or {}).get("recon") or {})
            mesh = recon.get("file")
            record_mesh(job_id, mesh)
            files = pipeline_files(report)
            return {"stage": "await_review", "pipeline": report, "files": files, "error": "",
                    "reply": "Approved the Flux draft and reconstructed the mesh. Inspect it in the model viewer, then continue to PartCrafter."}
        # Branch: parts already finished, but the user asks to run PartCrafter again.
        if review.get("review") == "done" and review.get("mesh_file") and ("partcrafter" in prompt.lower() or APPROVE_RE.search(prompt)):
            key = review.get("pipeline_id")
            record_mesh_approval(job_id)
            await asyncio.to_thread(pipeline_request, f"/jobs/{key}/parts", {
                "longest_mm": 100,
                "num_parts": 9,
                "job_id": job_id,
                "project_name": lora_spec.get("project_name") or "",
            })
            report = await wait_for_pipeline(key, {"done"}, store, job_id)
            if report.get("state") != "done":
                raise RuntimeError(report.get("error") or "PartCrafter failed after mesh review")
            files = pipeline_files(report)
            for path in files:
                store.write(job_id, "file", path, path, exact=True)
            from artifacts import record_parts
            record_parts(job_id, [path for path in files if str(path).endswith(".stl")])
            await first_joint_draft(job_id)
            return {"stage": "inspect", "pipeline": report, "files": files, "error": "",
                    "reply": "3D assets created, move to Agentic CAD for further refinement"}
        # Branch: feedback/redraft. Reached when earlier approve/PartCrafter branches
        # did not return. Requires an existing pipeline_id.
        if review.get("review") in {"awaiting_approval", "done"} and review.get("pipeline_id"):
            selected = review.get("draft_image") if review.get("draft_chosen") else ""
            key = review.get("pipeline_id")
            current = await asyncio.to_thread(pipeline_request, f"/jobs/{key}") if key else {}
            # Branch: redraft requested while the pipeline is busy. Ask the user to wait.
            if pipeline_busy(current):
                return {
                    "stage": "await_review",
                    "pipeline": current,
                    "files": state.get("files") or [],
                    "error": "",
                    "reply": "A Flux draft is already running for this project. Wait for it to finish, then send feedback again.",
                }
            append_feedback(job_id, prompt)
            brief = await asyncio.to_thread(draft_brief,
                read_text(job_id, "request.txt") or prompt,
                feedback=prompt,
                previous=read_text(job_id, "brief.txt"),
                packet=context_packet(job_id, query=prompt),
            )
            record_brief(job_id, brief)
            redraft = {
                "brief": brief,
                "feedback": prompt,
                "job_id": job_id,
                **lora_spec,
            }
            if selected or reference:
                redraft["image"] = selected or reference
                redraft["strength"] = 0.4
            try:
                from artifacts import save_state
                save_state(job_id, pipeline_id=key, review="drafting")
                await asyncio.to_thread(pipeline_request, f"/jobs/{key}/redraft", redraft)
            except RuntimeError as exc:
                if "Wait for the current Flux draft" in str(exc) or "already running" in str(exc).lower():
                    current = await asyncio.to_thread(pipeline_request, f"/jobs/{key}") if key else current
                    return {
                        "stage": "await_review",
                        "pipeline": current,
                        "files": state.get("files") or [],
                        "error": "",
                        "reply": "A Flux draft is already running for this project. Wait for it to finish, then send feedback again.",
                    }
                raise
            report = await wait_for_pipeline(key, {"awaiting_approval"}, store, job_id)
            if report.get("state") != "awaiting_approval":
                raise RuntimeError(report.get("error") or "Flux redraft failed")
            image_stage = (((report.get("report") or {}).get("stages") or {}).get("image") or {})
            image = image_stage.get("file")
            record_draft(job_id, key, image, brief, seed=report.get("seed", 43), images=image_stage.get("files") or [])
            if selected or reference:
                reply = (
                    "I used your feedback and source image to generate new drafts.\n"
                    f"Source: {selected or reference}\n"
                    f"Brief: {brief}\n"
                    "Review the new images. Select one to keep working on it, send more feedback, or approve it to reconstruct the 3D mesh."
                )
            else:
                reply = (
                    "I revised the Flux brief from your feedback and the draft artifacts.\n"
                    f"Brief: {brief}\n"
                    "Review the new images. Select one to revise that image, send more feedback, or approve it to reconstruct the 3D mesh."
                )
            return {
                "stage": "await_review",
                "pipeline": {"id": key, **report},
                "files": [image] if image else [],
                "error": "",
                "reply": reply,
            }
        # Fall-through branch: first Flux draft from a new brief. No previous pipeline_id
        # review state matched the branches above.
        if reference:
            prompt += " Flux will receive the reference image. Preserve its subject and proportions unless requested otherwise."
            lora_spec["image"] = reference
        brief = await asyncio.to_thread(draft_brief, prompt, packet=packet)
        record_brief(job_id, brief)
        started = await asyncio.to_thread(pipeline_request, "/jobs", {"prompt": prompt, "brief": brief, "stage": "draft", "job_id": job_id, **lora_spec})
        key = started.get("id")
        if not key:
            raise RuntimeError(started.get("error") or "Flux draft did not start")
        from artifacts import save_state
        save_state(job_id, pipeline_id=key, review="drafting")
        report = await wait_for_pipeline(key, {"awaiting_approval"}, store, job_id)
        if report.get("state") != "awaiting_approval":
            raise RuntimeError(report.get("error") or "Flux draft failed")
        image_stage = (((report.get("report") or {}).get("stages") or {}).get("image") or {})
        image = image_stage.get("file")
        record_draft(job_id, key, image, brief, seed=report.get("seed", 42), images=image_stage.get("files") or [])
        return {
            "stage": "await_review",
            "pipeline": {"id": key, **report},
            "files": [image] if image else [],
            "error": "",
            "reply": (
                f"I generated a Flux draft{' using your reference image' if reference else ''}.\n"
                f"Brief: {brief}\n"
                "Review the image with me. Send feedback to redraft, or approve it to reconstruct the 3D mesh."
            ),
        }
    except Exception as exc:
        retries = int(state.get("retries") or 0) + 1
        store.write(job_id, "rejection", "text-image-3d", str(exc)[:400], exact=True)
        next_stage = "failed" if isinstance(exc, InterruptedError) or retries > max_retries() else "text-image-3d"
        return {"stage": next_stage, "error": str(exc)[:400], "retries": retries,
                "reply": f"Image review stage failed: {exc}"}


# ---------------------------------------------------------------------------
# Terminal nodes and conditional edges
# ---------------------------------------------------------------------------

def hold_review(state: JobState) -> JobState:
    """End the turn while a Flux draft or mesh waits for the user.

    Keeps the reply, pipeline report and files from the pipeline node.
    """
    store = open_store()
    store.write(state["job_id"], "decision", "graph_stage", "await_review", exact=True)
    return {
        "stage": "await_review",
        "reply": state.get("reply") or "Review the Flux draft or reconstructed mesh with the agent.",
        "pipeline": state.get("pipeline") or {},
        "files": state.get("files") or [],
    }


def inspect_outputs(state: JobState) -> JobState:
    """Deduplicate output paths, record them in memory, and finish the turn.

    Appends up to the last 12 unique paths to the reply. files in the
    returned state keeps the last 40 unique paths. stage becomes done.
    """
    store = open_store()
    files = list(state.get("files") or [])
    unique = []
    for path in files:
        if path not in unique:
            unique.append(path)
            store.write(state["job_id"], "file", path, path, exact=True)
    store.write(state["job_id"], "decision", "graph_stage", "inspect", exact=True)
    reply = state.get("reply") or "Job stage complete."
    if unique:
        reply += "\nFiles: " + ", ".join(unique[-12:])
    return {"stage": "done", "files": unique[-40:], "reply": reply}


def fail_job(state: JobState) -> JobState:
    """Record the error as a rejection and return stage failed."""
    store = open_store()
    store.write(state["job_id"], "rejection", "graph", state.get("error") or "Job failed", exact=True)
    store.write(state["job_id"], "decision", "graph_stage", "failed", exact=True)
    return {"stage": "failed", "reply": state.get("reply") or state.get("error") or "Job failed"}


def after_route(state: JobState) -> str:
    """Map route_job's stage onto the next node name: ask, pipeline, or code_3d."""
    stage = state.get("stage")
    if stage == "ask":
        return "ask"
    if stage == "text-image-3d":
        return "pipeline"
    return "code_3d"


def after_model(state: JobState) -> str:
    """Map a modeling node's stage onto inspect, fail, review, or a retry.

    stage inspect -> inspect, failed -> fail, await_review -> review,
    text-image-3d -> pipeline (retry), anything else -> code_3d (retry).
    """
    stage = state.get("stage")
    # after_model: inspect -> inspect, failed -> fail, await_review -> review,
    # text-image-3d -> pipeline retry, anything else -> code_3d retry.
    if stage == "inspect":
        return "inspect"
    if stage == "failed":
        return "fail"
    if stage == "await_review":
        return "review"
    if stage == "text-image-3d":
        return "pipeline"
    # Second return code_3d is after_model's retry default, including stage code-3d.
    return "code_3d"


def build_graph(checkpointer):
    """Compile the job StateGraph with the given LangGraph checkpointer.

    prepare always runs first. route fans out. Modeling nodes may retry
    themselves. ask/inspect/review/fail end the invoke so the HTTP turn
    can return to the UI.
    """
    builder = StateGraph(JobState)
    builder.add_node("prepare", prepare)
    builder.add_node("route", route_job)
    builder.add_node("ask", ask_user)
    builder.add_node("code_3d", run_code_3d)
    builder.add_node("pipeline", run_pipeline_stage)
    builder.add_node("inspect", inspect_outputs)
    builder.add_node("review", hold_review)
    builder.add_node("fail", fail_job)
    # State machine: START -> prepare -> route -> ask | code_3d | pipeline.
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "route")
    builder.add_conditional_edges("route", after_route, {"ask": "ask", "pipeline": "pipeline", "code_3d": "code_3d"})
    # CAD node can finish, fail, retry itself, or (via after_model) jump; review
    # is listed because after_model can return it.
    builder.add_conditional_edges("code_3d", after_model, {"inspect": "inspect", "fail": "fail", "code_3d": "code_3d", "pipeline": "pipeline", "review": "review"})
    builder.add_conditional_edges("pipeline", after_model, {"inspect": "inspect", "fail": "fail", "code_3d": "code_3d", "pipeline": "pipeline", "review": "review"})
    builder.add_edge("ask", END)
    builder.add_edge("inspect", END)
    builder.add_edge("review", END)
    builder.add_edge("fail", END)
    # await_review ends the turn so the user and agent can inspect the draft artifacts.
    return builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Invoke, sync checkpointer and stage lookup
# ---------------------------------------------------------------------------

def open_checkpointer():
    """Open a sync SqliteSaver on GRAPH_DB. Caller must close saver.conn."""
    # open_checkpointer: sync SqliteSaver. Caller must close saver.conn.
    # check_same_thread=False because checkpoint_stage may run off the creator thread.
    conn = sqlite3.connect(graph_db_path(), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


async def run_job(messages, job_id=None, prompt=None, pipeline=None, channel=None, describe=False):
    """Run one graph turn for a project and return the UI result dict.

    prompt defaults to the last user message. pipeline, if code-3d or
    text-image-3d, is stored on the project before invoke. channel defaults
    to cad. The invoke always sends retries=0 and a one-message history
    built from prompt (the original messages list is not forwarded).
    Returns reply, job_id, stage, route, files, error, transcript, memory
    summary, pipeline report, and review=True when stage is await_review.
    """
    prompt = prompt or next((str(item.get("content") or "") for item in reversed(messages) if item.get("role") == "user"), "")
    store = open_store()
    job_id = store.create_job(title=prompt[:80], job_id=job_id)
    if pipeline in {"code-3d", "text-image-3d"}:
        from artifacts import set_pipeline
        set_pipeline(job_id, pipeline)
    config = {"configurable": {"thread_id": job_id}}
    async with AsyncSqliteSaver.from_conn_string(str(graph_db_path())) as saver:
        graph = build_graph(saver)
        result = await graph.ainvoke(
            {
                "job_id": job_id,
                "prompt": prompt,
                "messages": [{"role": "user", "content": prompt}],
                "retries": 0,
                "channel": channel or "cad",
                "describe": describe,
            },
            config=config,
        )
    return {
        "reply": result.get("reply") or "",
        "job_id": job_id,
        "stage": result.get("stage"),
        "route": result.get("route"),
        "route_reason": result.get("route_reason"),
        "files": result.get("files") or [],
        "error": result.get("error") or "",
        "transcript": result.get("transcript") or [],
        "memory": store.summary(job_id, query=prompt),
        "pipeline": result.get("pipeline") or {},
        "review": (result.get("stage") == "await_review"),
    }


def checkpoint_stage(job_id):
    """Read the last checkpoint for this job, or None if none exists.

    Returns {"job_id", "stage", "route", "retries"} from channel_values.
    Used by tests to confirm the graph persisted the ask stage. Closes
    the sqlite connection in a finally block.
    """
    saver = open_checkpointer()
    try:
        # channel_values hold the last JobState fields, including stage and retries.
        item = saver.get_tuple({"configurable": {"thread_id": job_id}})
        if not item:
            return None
        values = (item.checkpoint or {}).get("channel_values") or {}
        return {"job_id": job_id, "stage": values.get("stage"), "route": values.get("route"), "retries": values.get("retries")}
    finally:
        saver.conn.close()
