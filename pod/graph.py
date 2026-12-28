"""Local LangGraph job controller for the disconnected U1 design pod."""
from __future__ import annotations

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

ROOT = Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()
GRAPH_DB = Path(os.environ.get("U1_GRAPH_DB", ROOT / "data" / "u1-graph.sqlite"))
MECHANICAL_RE = re.compile(
    r"\b(spacer|bore|hinge|arm|joint|bracket|shaft|socket|clearance|mechanical|kit|assembly)\b",
    re.I,
)
MAX_RETRIES = 2

os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("LANGSMITH_TRACING", "false")
os.environ.setdefault("LANGCHAIN_ENDPOINT", "")


class JobState(TypedDict, total=False):
    job_id: str
    prompt: str
    messages: list
    route: str
    route_reason: str
    stage: str
    reply: str
    error: str
    retries: int
    files: list
    missing: list
    transcript: list
    pipeline: dict


def graph_db_path():
    GRAPH_DB.parent.mkdir(parents=True, exist_ok=True)
    return GRAPH_DB


def current_route():
    from agent import pipeline_route
    route = pipeline_route() or {}
    path = route.get("path") if isinstance(route, dict) else None
    return {
        "path": path if path in {"code-3d", "text-image-3d"} else "code-3d",
        "reason": (route or {}).get("reason", "") if isinstance(route, dict) else "",
    }


def wants_mechanical(prompt, store, job_id):
    if MECHANICAL_RE.search(prompt or ""):
        return True
    return any(row["kind"] == "dimension" for row in store.read(job_id))


def missing_dimensions(prompt, store, job_id):
    if not wants_mechanical(prompt, store, job_id):
        return []
    if any(row["kind"] == "dimension" for row in store.read(job_id)):
        return []
    if extract_facts(prompt, source="user") and any(
        fact["kind"] == "dimension" for fact in extract_facts(prompt, source="user")
    ):
        return []
    return ["critical dimensions in millimeters"]


def prepare(state: JobState) -> JobState:
    store = open_store()
    prompt = state.get("prompt") or ""
    job_id = store.create_job(title=prompt[:80], job_id=state.get("job_id"))
    if prompt:
        record_facts(store, job_id, extract_facts(prompt, source="user"))
    store.write(job_id, "decision", "graph_stage", "prepare", exact=True)
    return {
        "job_id": job_id,
        "stage": "route",
        "retries": int(state.get("retries") or 0),
        "error": "",
        "missing": missing_dimensions(prompt, store, job_id),
    }


def route_job(state: JobState) -> JobState:
    store = open_store()
    job_id = state["job_id"]
    chosen = current_route()
    prompt = (state.get("prompt") or "").lower()
    if "code-3d" in prompt or "code to 3d" in prompt:
        chosen = {"path": "code-3d", "reason": "The user asked for the code-to-3D path."}
    elif "text-image-3d" in prompt or "text to image" in prompt:
        if chosen["path"] != "text-image-3d":
            store.write(job_id, "rejection", "text-image-3d", chosen["reason"] or "GPU pipeline unavailable", exact=True)
            chosen = {"path": "code-3d", "reason": chosen["reason"] or "GPU pipeline unavailable; using code-to-3D."}
        else:
            chosen = {"path": "text-image-3d", "reason": "The user asked for text-image-3d and the pipeline is ready."}
    store.write(job_id, "path", "modeling_path", chosen["path"], exact=True)
    store.write(job_id, "decision", "graph_stage", "route", exact=True)
    stage = "ask" if state.get("missing") else chosen["path"]
    return {"route": chosen["path"], "route_reason": chosen["reason"], "stage": stage}


def ask_user(state: JobState) -> JobState:
    store = open_store()
    question = "What critical dimensions in millimeters are still missing for this job?"
    store.write(state["job_id"], "question", "open_question", question, exact=True)
    store.write(state["job_id"], "decision", "graph_stage", "ask", exact=True)
    return {
        "stage": "ask",
        "reply": question + " Stored facts stay in job memory; reply with the missing sizes to continue.",
    }


async def run_code_3d(state: JobState) -> JobState:
    from agent import chat
    store = open_store()
    store.write(state["job_id"], "decision", "graph_stage", "code-3d", exact=True)
    try:
        result = await chat(state.get("messages") or [{"role": "user", "content": state.get("prompt") or ""}],
                            job_id=state["job_id"])
        return {
            "stage": "inspect",
            "reply": result.get("reply") or "",
            "transcript": result.get("transcript") or [],
            "error": "",
        }
    except Exception as exc:
        retries = int(state.get("retries") or 0) + 1
        store.write(state["job_id"], "rejection", "code-3d", str(exc)[:400], exact=True)
        return {"stage": "failed" if retries > MAX_RETRIES else "code-3d", "error": str(exc)[:400], "retries": retries}


def pipeline_request(path, payload=None, timeout=30):
    from urllib.request import Request, urlopen
    base = os.environ.get("U1_PIPELINE_URL", "http://127.0.0.1:47833")
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(base + path, data=data, method="GET" if payload is None else "POST",
                  headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


async def run_pipeline_stage(state: JobState) -> JobState:
    import asyncio
    store = open_store()
    job_id = state["job_id"]
    store.write(job_id, "decision", "graph_stage", "text-image-3d", exact=True)
    try:
        started = pipeline_request("/jobs", {
            "prompt": state.get("prompt") or "",
            "longest_mm": 100,
            "num_parts": 3,
            "resolution": 256,
            "joint": "ball",
        })
        key = started.get("id")
        if not key:
            raise RuntimeError(started.get("error") or "Pipeline did not start")
        report = {}
        for _ in range(600):
            report = pipeline_request(f"/jobs/{key}")
            stage_name = report.get("state")
            store.write(job_id, "decision", "pipeline_state", stage_name or "unknown", exact=True)
            if stage_name in {"done", "failed"}:
                break
            await asyncio.sleep(2)
        if report.get("state") != "done":
            raise RuntimeError(report.get("error") or "Pipeline failed")
        files = []
        stages = ((report.get("report") or {}).get("stages") or {})
        for stage in stages.values():
            if isinstance(stage, dict):
                for key_name in ("file", "assembled"):
                    if stage.get(key_name):
                        files.append(str(stage[key_name]))
                files.extend(str(item) for item in stage.get("files") or [])
        for path in files:
            store.write(job_id, "file", path, path, exact=True)
        return {"stage": "inspect", "pipeline": report, "files": files, "error": "",
                "reply": "Pipeline stages finished. Review the generated files and joint cuts."}
    except Exception as exc:
        retries = int(state.get("retries") or 0) + 1
        store.write(job_id, "rejection", "text-image-3d", str(exc)[:400], exact=True)
        next_stage = "failed" if retries > MAX_RETRIES else "text-image-3d"
        return {"stage": next_stage, "error": str(exc)[:400], "retries": retries,
                "reply": f"Pipeline stage failed: {exc}"}


def inspect_outputs(state: JobState) -> JobState:
    store = open_store()
    files = list(state.get("files") or [])
    for folder in ("inputs", "outputs"):
        root = ROOT / folder
        if root.is_dir():
            files.extend(str(path.relative_to(ROOT)) for path in sorted(root.rglob("*")) if path.is_file() and path.name != ".gitkeep")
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
    store = open_store()
    store.write(state["job_id"], "rejection", "graph", state.get("error") or "Job failed", exact=True)
    store.write(state["job_id"], "decision", "graph_stage", "failed", exact=True)
    return {"stage": "failed", "reply": state.get("reply") or state.get("error") or "Job failed"}


def after_route(state: JobState) -> str:
    stage = state.get("stage")
    if stage == "ask":
        return "ask"
    if stage == "text-image-3d":
        return "pipeline"
    return "code_3d"


def after_model(state: JobState) -> str:
    stage = state.get("stage")
    if stage == "inspect":
        return "inspect"
    if stage == "failed":
        return "fail"
    if stage == "text-image-3d":
        return "pipeline"
    return "code_3d"


def build_graph(checkpointer):
    builder = StateGraph(JobState)
    builder.add_node("prepare", prepare)
    builder.add_node("route", route_job)
    builder.add_node("ask", ask_user)
    builder.add_node("code_3d", run_code_3d)
    builder.add_node("pipeline", run_pipeline_stage)
    builder.add_node("inspect", inspect_outputs)
    builder.add_node("fail", fail_job)
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "route")
    builder.add_conditional_edges("route", after_route, {"ask": "ask", "pipeline": "pipeline", "code_3d": "code_3d"})
    builder.add_conditional_edges("code_3d", after_model, {"inspect": "inspect", "fail": "fail", "code_3d": "code_3d", "pipeline": "pipeline"})
    builder.add_conditional_edges("pipeline", after_model, {"inspect": "inspect", "fail": "fail", "code_3d": "code_3d", "pipeline": "pipeline"})
    builder.add_edge("ask", END)
    builder.add_edge("inspect", END)
    builder.add_edge("fail", END)
    return builder.compile(checkpointer=checkpointer)


def open_checkpointer():
    conn = sqlite3.connect(graph_db_path(), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


async def run_job(messages, job_id=None, prompt=None):
    prompt = prompt or next((str(item.get("content") or "") for item in reversed(messages) if item.get("role") == "user"), "")
    store = open_store()
    job_id = store.create_job(title=prompt[:80], job_id=job_id)
    config = {"configurable": {"thread_id": job_id}}
    async with AsyncSqliteSaver.from_conn_string(str(graph_db_path())) as saver:
        graph = build_graph(saver)
        result = await graph.ainvoke(
            {"job_id": job_id, "prompt": prompt, "messages": list(messages), "retries": 0},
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
    }


def checkpoint_stage(job_id):
    saver = open_checkpointer()
    try:
        item = saver.get_tuple({"configurable": {"thread_id": job_id}})
        if not item:
            return None
        values = (item.checkpoint or {}).get("channel_values") or {}
        return {"job_id": job_id, "stage": values.get("stage"), "route": values.get("route"), "retries": values.get("retries")}
    finally:
        saver.conn.close()
