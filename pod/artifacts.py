"""Artifact-driven job context for the disconnected design pod."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from memory import open_store, project_file, safe_text

JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


def project_root():
    return Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()


def utcnow():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def artifact_root():
    override = os.environ.get("U1_ARTIFACT_DIR", "").strip()
    path = Path(override) if override else project_root() / "data" / "artifacts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def job_dir(job_id):
    path = artifact_root() / safe_text(job_id, 80)
    path.mkdir(parents=True, exist_ok=True)
    return path


def project_output_rel(job_id):
    key = safe_text(job_id, 80)
    if not key or not JOB_ID_RE.match(key):
        raise ValueError("Invalid project id")
    state_path = job_dir(job_id) / "state.json"
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            rel = str(state.get("output_dir") or "").strip()
            if rel.startswith("outputs/") and ".." not in Path(rel).parts and rel != f"outputs/{key}":
                return rel
        except (OSError, json.JSONDecodeError, TypeError):
            pass
    job = open_store().get_job(job_id) or {}
    from asset_names import allocate_project_slug
    slug = allocate_project_slug(job.get("title") or key, key)
    return f"outputs/{slug}"


def ensure_project_outputs(job_id):
    from asset_names import project_folder
    job = open_store().get_job(job_id) or {}
    path = project_folder(job_id, job.get("title") or job_id)
    rel = f"outputs/{path.name}"
    save_state(job_id, output_dir=rel, project_slug=path.name)
    return path


def pipeline_identity(job_id):
    job = open_store().get_job(job_id) or {}
    return {"job_id": job_id, "project_name": job.get("title") or ""}


def project_recorded_files(job_id):
    state = load_state(job_id)
    prefix = project_output_rel(job_id) + "/"
    legacy = f"outputs/{safe_text(job_id, 80)}/"
    pipeline_id = str(state.get("pipeline_id") or "").strip()
    found = []

    def add(item):
        rel = project_file(item)
        if rel and rel not in found:
            found.append(rel)

    for item in list(state.get("draft_images") or []) + [state.get("draft_image")] + list(state.get("parts") or []):
        add(item)
    try:
        for row in open_store().read(job_id, kind="file"):
            rel = project_file(row.get("value") or row.get("key") or "")
            if not rel:
                continue
            if rel.startswith(prefix) or rel.startswith(legacy) or (pipeline_id and rel.startswith(f"outputs/{pipeline_id}/")):
                add(rel)
    except Exception:
        pass
    return found


def write_text(job_id, name, text):
    path = job_dir(job_id) / name
    path.write_text(str(text or "").strip() + "\n", encoding="utf-8")
    return path


def read_text(job_id, name):
    path = job_dir(job_id) / name
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def normalize_draft_paths(state):
    image = project_file(state.get("draft_image")) or ""
    images = []
    for item in list(state.get("draft_images") or []):
        rel = project_file(item)
        if rel and rel not in images:
            images.append(rel)
    if image and image not in images:
        images.insert(0, image)
    state = dict(state)
    if image:
        state["draft_image"] = image
    state["draft_images"] = images
    return state


def load_state(job_id):
    path = job_dir(job_id) / "state.json"
    if not path.is_file():
        return {"job_id": job_id, "review": "idle"}
    return normalize_draft_paths(json.loads(path.read_text(encoding="utf-8")))


def save_state(job_id, **fields):
    state = load_state(job_id)
    state.update(fields)
    state["job_id"] = job_id
    state["updated_at"] = utcnow()
    (job_dir(job_id) / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def conversation_paths(job_id):
    folder = job_dir(job_id)
    return folder / "conversation.jsonl", folder / "conversation.txt"


def read_conversation(job_id, limit=80):
    path, _ = conversation_paths(job_id)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows[-limit:]


def append_conversation(job_id, role, text, channel=""):
    note = safe_text(text, 4000)
    if not note:
        return read_conversation(job_id)
    role = "agent" if str(role).strip().lower() in {"agent", "assistant"} else "user"
    row = {"at": utcnow(), "role": role, "channel": safe_text(channel, 40), "text": note}
    jsonl, plain = conversation_paths(job_id)
    with jsonl.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    lines = []
    for item in read_conversation(job_id, limit=200):
        stamp = item.get("at") or ""
        who = "Agent" if item.get("role") == "agent" else "User"
        channel_name = item.get("channel") or ""
        prefix = f"{stamp} {who}" + (f" ({channel_name})" if channel_name else "")
        lines.append(f"{prefix}: {item.get('text') or ''}")
    plain.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        dest = ensure_project_outputs(job_id) / "conversation.txt"
        dest.write_text(plain.read_text(encoding="utf-8"), encoding="utf-8")
    except Exception:
        pass
    return read_conversation(job_id)


def append_feedback(job_id, text):
    note = safe_text(text, 800)
    if not note:
        return load_state(job_id)
    path = job_dir(job_id) / "feedback.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at": utcnow(), "text": note}) + "\n")
    return save_state(job_id, latest_feedback=note)


def read_feedback(job_id, limit=8):
    path = job_dir(job_id) / "feedback.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows[-limit:]


def record_request(job_id, text):
    clean = safe_text(text, 1200)
    if clean:
        write_text(job_id, "request.txt", clean)
        save_state(job_id, latest_request=clean)
    return clean


def record_brief(job_id, brief):
    clean = safe_text(brief, 1200)
    write_text(job_id, "brief.txt", clean)
    store = open_store()
    store.write(job_id, "decision", "flux_brief", clean, exact=True)
    return save_state(job_id, brief=clean)


def record_draft(job_id, pipeline_id, image_path, brief, seed=42, images=None):
    rels = []
    for item in list(images or []) + [image_path]:
        rel = project_file(item)
        if rel and rel not in rels:
            rels.append(rel)
    rel = rels[0] if rels else (project_file(image_path) or "")
    if not rel:
        raise ValueError("Flux draft image must stay under inputs/ or outputs/")
    store = open_store()
    for path in rels:
        store.write(job_id, "file", path, path, exact=True)
    store.write(job_id, "decision", "pipeline_job", pipeline_id, exact=True)
    store.write(job_id, "decision", "review_state", "awaiting_approval", exact=True)
    return save_state(
        job_id,
        review="awaiting_approval",
        pipeline_id=pipeline_id,
        draft_image=rel,
        draft_images=rels,
        draft_chosen=False,
        brief=brief,
        seed=int(seed),
        approved=False,
    )


def select_draft(job_id, image_path):
    raw = str(image_path or "").strip()
    if not raw:
        return save_state(job_id, draft_chosen=False)
    rel = project_file(raw)
    state = load_state(job_id)
    images = list(state.get("draft_images") or [])
    if not rel or (images and rel not in images):
        raise ValueError("Choose one of the Flux draft images")
    return save_state(job_id, draft_image=rel, draft_chosen=True)


def record_approval(job_id):
    store = open_store()
    store.write(job_id, "decision", "review_state", "approved", exact=True)
    return save_state(job_id, review="approved", approved=True)


def record_mesh(job_id, mesh_path):
    rel = project_file(mesh_path)
    if not rel:
        raise ValueError("Reconstructed mesh must stay under inputs/ or outputs/")
    store = open_store()
    store.write(job_id, "file", rel, rel, exact=True)
    store.write(job_id, "decision", "review_state", "awaiting_mesh", exact=True)
    store.write(job_id, "file", "recon_mesh", rel, exact=True)
    return save_state(job_id, review="awaiting_mesh", mesh_file=rel, mesh_approved=False)


def record_mesh_approval(job_id):
    store = open_store()
    store.write(job_id, "decision", "review_state", "mesh_approved", exact=True)
    return save_state(job_id, review="mesh_approved", mesh_approved=True)


def set_lora(job_id, name="", scale=1.0, trigger=""):
    import sys
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from lora import lora_scale, lora_trigger, safe_lora_name
    clean = safe_lora_name(name) if name else ""
    weight = lora_scale(scale)
    cue = lora_trigger(trigger)
    store = open_store()
    store.write(job_id, "decision", "flux_lora", clean or "none", exact=True)
    return save_state(job_id, lora=clean, lora_scale=weight, lora_trigger=cue)


def set_mesh_detail(job_id, detail=384):
    import sys
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from u1_dev import clamp_mesh_detail
    value = clamp_mesh_detail(detail)
    store = open_store()
    store.write(job_id, "decision", "mesh_detail", str(value), exact=True)
    return save_state(job_id, mesh_detail=value)


def set_draft_count(job_id, count=3):
    import sys
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from u1_dev import clamp_draft_count
    value = clamp_draft_count(count)
    store = open_store()
    store.write(job_id, "decision", "draft_count", str(value), exact=True)
    return save_state(job_id, draft_count=value)


def set_recon(job_id, backend="triposr"):
    backend = str(backend or "triposr").strip().lower()
    if backend not in {"triposr", "trellis"}:
        raise ValueError("Reconstruction must be triposr or trellis")
    store = open_store()
    store.write(job_id, "decision", "recon_backend", backend, exact=True)
    return save_state(job_id, recon_backend=backend)


def set_pipeline(job_id, path):
    if path not in {"code-3d", "text-image-3d"}:
        raise ValueError("Pipeline must be code-3d or text-image-3d")
    store = open_store()
    store.write(job_id, "path", "modeling_path", path, exact=True)
    return save_state(job_id, pipeline_choice=path)


def record_parts(job_id, files):
    store = open_store()
    clean = []
    for item in files or []:
        rel = project_file(item)
        if not rel:
            continue
        store.write(job_id, "file", rel, rel, exact=True)
        clean.append(rel)
    state = load_state(job_id)
    existing = list(state.get("parts") or [])
    for path in clean:
        if path not in existing:
            existing.append(path)
    return save_state(job_id, parts=existing, review="done")


def design_request_allowed(job_id):
    state = load_state(job_id)
    if (state.get("pipeline_choice") or "code-3d") == "code-3d":
        return True
    return bool(project_parts(job_id))


def project_parts(job_id):
    state = load_state(job_id)
    parts = []
    for path in state.get("parts") or []:
        rel = project_file(path)
        if rel and rel not in parts:
            parts.append(rel)
    return parts


def context_packet(job_id, query=""):
    store = open_store()
    state = load_state(job_id)
    feedback = read_feedback(job_id)
    lines = [
        f"Job {job_id}",
        "Use these artifacts as the working context. Do not rely on a raw chat transcript.",
        f"Request: {read_text(job_id, 'request.txt') or state.get('latest_request') or 'none'}",
        f"Flux brief: {read_text(job_id, 'brief.txt') or state.get('brief') or 'none'}",
        f"Draft image: {state.get('draft_image') or 'none'}",
        f"Review state: {state.get('review') or 'idle'}",
        f"Pipeline job: {state.get('pipeline_id') or 'none'}",
        f"Selected pipeline: {state.get('pipeline_choice') or 'unset'}",
        f"Draft count: {state.get('draft_count') if state.get('draft_count') is not None else 3}",
        f"Mesh detail: {state.get('mesh_detail') if state.get('mesh_detail') is not None else 384}",
        f"Flux LoRA: {state.get('lora') or 'none'}",
        f"LoRA strength: {state.get('lora_scale') if state.get('lora') else 'n/a'}",
        f"LoRA trigger: {state.get('lora_trigger') or 'none'}",
        f"Approved: {'yes' if state.get('approved') else 'no'}",
        f"Reconstructed mesh: {state.get('mesh_file') or 'none'}",
        f"Mesh approved: {'yes' if state.get('mesh_approved') else 'no'}",
    ]
    if state.get("output_dir"):
        lines.append(f"Output folder: {state['output_dir']}")
    try:
        from joint_plan import context as joint_context
        joints = joint_context(job_id)
        if joints:
            lines.append(joints)
    except Exception:
        pass
    parts = project_parts(job_id)
    if parts:
        lines.append("Parts:")
        for path in parts:
            lines.append(f"- {path}")
    if feedback:
        lines.append("Feedback:")
        for item in feedback:
            lines.append(f"- {item.get('text')}")
    lines.append("")
    lines.append(store.summary(job_id, query=query))
    packet = "\n".join(lines)
    write_text(job_id, "packet.txt", packet)
    return packet
