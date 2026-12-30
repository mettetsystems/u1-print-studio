"""Artifact-driven job context for the disconnected design pod.

Each project keeps a folder under data/artifacts/<job-id>/ (override with
U1_ARTIFACT_DIR). That folder holds state.json, request.txt, brief.txt,
feedback.jsonl, conversation.jsonl/txt and packet.txt. graph.py and app.py
read and write this state as the image pipeline moves through review:
idle -> drafting -> awaiting_approval -> approved -> awaiting_mesh ->
mesh_approved -> done. agent.py injects context_packet() into the model
prompt so later turns use these files instead of a raw chat transcript.

Output meshes live in outputs/<project-slug>/ via asset_names.project_folder.
memory.py stores the same decisions as facts. files.list_downloads uses
project_recorded_files() to include drafts that sit outside the slug folder.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from memory import open_store, project_file, safe_text

# Job ids used as folder names: letters, digits, dot, underscore, hyphen, 1-80 chars.
JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


# ---------------------------------------------------------------------------
# Roots, timestamps and per-job artifact folders
# ---------------------------------------------------------------------------

def project_root():
    """Return the resolved studio root, honoring U1_ROOT for tests."""
    return Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()


def utcnow():
    """UTC timestamp with second precision for state.json and conversation rows."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def artifact_root():
    """Return data/artifacts (or U1_ARTIFACT_DIR), creating the directory."""
    override = os.environ.get("U1_ARTIFACT_DIR", "").strip()
    path = Path(override) if override else project_root() / "data" / "artifacts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def job_dir(job_id):
    """Return the artifact folder for one job, creating it if needed.

    The folder name is memory.safe_text(job_id, 80), not the project slug.
    """
    path = artifact_root() / safe_text(job_id, 80)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Project output folders and recorded files
# ---------------------------------------------------------------------------

def project_output_rel(job_id):
    """Return the relative outputs/ folder for this project.

    Prefers state.json output_dir when it is a safe outputs/ path that is
    not merely outputs/<job_id>. Otherwise allocates a slug from the job
    title via asset_names.allocate_project_slug. Raises ValueError for an
    invalid job id.
    """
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
    """Create outputs/<slug>/ with a .project marker and record it in state.

    Returns the Path from asset_names.project_folder. Side effects: mkdir,
    write .project if missing, save_state output_dir and project_slug.
    Called at project create, graph prepare, chat start and download listing.
    """
    from asset_names import project_folder
    job = open_store().get_job(job_id) or {}
    path = project_folder(job_id, job.get("title") or job_id)
    rel = f"outputs/{path.name}"
    save_state(job_id, output_dir=rel, project_slug=path.name)
    return path


def pipeline_identity(job_id):
    """Return {"job_id", "project_name"} for pipeline requests that need a title."""
    job = open_store().get_job(job_id) or {}
    return {"job_id": job_id, "project_name": job.get("title") or ""}


def project_recorded_files(job_id):
    """Collect relative file paths that belong to this project.

    Starts with draft images and recorded parts from state.json, then adds
    memory file facts whose path is under the slug folder, the legacy
    outputs/<job_id>/ folder, or outputs/<pipeline_id>/. Paths that fail
    project_file() are skipped. Used by files.list_downloads.
    """
    state = load_state(job_id)
    prefix = project_output_rel(job_id) + "/"
    legacy = f"outputs/{safe_text(job_id, 80)}/"
    pipeline_id = str(state.get("pipeline_id") or "").strip()
    found = []

    def add(item):
        """Normalize item to a project-relative path and append it once."""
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


# ---------------------------------------------------------------------------
# Plain-text artifact files
# ---------------------------------------------------------------------------

def write_text(job_id, name, text):
    """Write a stripped text file in the job artifact folder and return its Path."""
    path = job_dir(job_id) / name
    path.write_text(str(text or "").strip() + "\n", encoding="utf-8")
    return path


def read_text(job_id, name):
    """Read a job artifact text file, or "" if it does not exist."""
    path = job_dir(job_id) / name
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


# ---------------------------------------------------------------------------
# state.json: review machine, drafts, LoRA and pipeline settings
# ---------------------------------------------------------------------------
# Typical state.json keys:
#   job_id, review, pipeline_id, pipeline_choice, draft_image, draft_images,
#   draft_chosen, brief, seed, approved, mesh_file, mesh_approved, parts,
#   lora, lora_scale, lora_trigger, recon_backend, draft_count, mesh_detail,
#   output_dir, project_slug, latest_request, latest_feedback, updated_at
# review values used by app.py and graph.py:
#   idle, drafting, awaiting_approval, approved, awaiting_mesh, mesh_approved, done

def normalize_draft_paths(state):
    """Rewrite draft_image and draft_images to project-relative paths.

    Drops paths that fail project_file(). If draft_image is set and missing
    from the list, it is inserted at the front. Returns a shallow copy.
    """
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
    """Load state.json with normalized draft paths.

    Missing file yields {"job_id": job_id, "review": "idle"} so callers can
    treat a brand-new project as idle without a try/except.
    """
    path = job_dir(job_id) / "state.json"
    if not path.is_file():
        return {"job_id": job_id, "review": "idle"}
    return normalize_draft_paths(json.loads(path.read_text(encoding="utf-8")))


def save_state(job_id, **fields):
    """Merge fields into state.json, stamp job_id and updated_at, return the new state.

    load_state is called first so unspecified keys are preserved. This is a
    read-modify-write with no file lock; concurrent writers can lose updates.
    """
    state = load_state(job_id)
    state.update(fields)
    state["job_id"] = job_id
    state["updated_at"] = utcnow()
    (job_dir(job_id) / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


# ---------------------------------------------------------------------------
# Conversation log (UI) and Flux feedback (redraft)
# ---------------------------------------------------------------------------

def conversation_paths(job_id):
    """Return (conversation.jsonl, conversation.txt) paths inside the job folder."""
    folder = job_dir(job_id)
    return folder / "conversation.jsonl", folder / "conversation.txt"


def read_conversation(job_id, limit=80):
    """Return the last `limit` conversation rows as dicts.

    Each row is {"at", "role", "channel", "text"}. Missing file yields [].
    app.project_payload includes this list so the UI can redraw the log.
    """
    path, _ = conversation_paths(job_id)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows[-limit:]


def append_conversation(job_id, role, text, channel=""):
    """Append one user or agent line and rewrite the plain-text copies.

    role "assistant" is stored as "agent". Empty or secret text is ignored.
    Side effects: append jsonl, rewrite conversation.txt from the last 200
    rows, and try to copy that text into the project outputs folder.
    Returns read_conversation(job_id).
    """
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
    """Append a Flux redraft note to feedback.jsonl and latest_feedback in state.

    Notes are truncated to 800 characters. Empty notes leave state unchanged.
    graph.run_pipeline_stage and app.projects_simple_redraft call this.
    """
    note = safe_text(text, 800)
    if not note:
        return load_state(job_id)
    path = job_dir(job_id) / "feedback.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"at": utcnow(), "text": note}) + "\n")
    return save_state(job_id, latest_feedback=note)


def read_feedback(job_id, limit=8):
    """Return the last `limit` feedback rows {"at", "text"}, or []."""
    path = job_dir(job_id) / "feedback.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows[-limit:]


def record_request(job_id, text):
    """Save the latest design request to request.txt and state.latest_request.

    Truncates to 1200 characters. Returns the cleaned text (possibly "").
    Called from graph.prepare and agent.chat before the model runs.
    """
    clean = safe_text(text, 1200)
    if clean:
        write_text(job_id, "request.txt", clean)
        save_state(job_id, latest_request=clean)
    return clean


def record_brief(job_id, brief):
    """Save the Flux subject brief to brief.txt, memory and state.brief."""
    clean = safe_text(brief, 1200)
    write_text(job_id, "brief.txt", clean)
    store = open_store()
    store.write(job_id, "decision", "flux_brief", clean, exact=True)
    return save_state(job_id, brief=clean)


# ---------------------------------------------------------------------------
# Review-state transitions for the image pipeline
# ---------------------------------------------------------------------------

def record_draft(job_id, pipeline_id, image_path, brief, seed=42, images=None):
    """Record a finished Flux draft and move review to awaiting_approval.

    images is the list of draft PNG paths; image_path is the primary file.
    At least one path must resolve under inputs/ or outputs/. draft_chosen
    is reset to False so the user must pick an image before reconstruct.
    Side effects: memory file and decision rows, state.json update.
    """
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
    """Mark which Flux image the user is working on.

    An empty image_path clears draft_chosen without changing draft_image.
    A non-empty path must be one of draft_images when that list is non-empty.
    Raises ValueError otherwise. Returns the updated state.
    """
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
    """Mark the selected Flux draft approved, before 3D reconstruction starts."""
    store = open_store()
    store.write(job_id, "decision", "review_state", "approved", exact=True)
    return save_state(job_id, review="approved", approved=True)


def record_mesh(job_id, mesh_path):
    """Record the reconstructed mesh and move review to awaiting_mesh.

    mesh_approved is cleared so PartCrafter waits for a fresh mesh review.
    Raises ValueError if the path is outside inputs/outputs.
    """
    rel = project_file(mesh_path)
    if not rel:
        raise ValueError("Reconstructed mesh must stay under inputs/ or outputs/")
    store = open_store()
    store.write(job_id, "file", rel, rel, exact=True)
    store.write(job_id, "decision", "review_state", "awaiting_mesh", exact=True)
    store.write(job_id, "file", "recon_mesh", rel, exact=True)
    return save_state(job_id, review="awaiting_mesh", mesh_file=rel, mesh_approved=False)


def record_mesh_approval(job_id):
    """Mark the reconstructed mesh approved so PartCrafter may run."""
    store = open_store()
    store.write(job_id, "decision", "review_state", "mesh_approved", exact=True)
    return save_state(job_id, review="mesh_approved", mesh_approved=True)


# ---------------------------------------------------------------------------
# Pipeline settings stored on the project
# ---------------------------------------------------------------------------

def set_lora(job_id, name="", scale=1.0, trigger=""):
    """Store the project's Flux LoRA name, strength (0-2) and trigger phrase.

    Empty name clears the LoRA. Validation lives in lora.py. Side effects:
    memory decision flux_lora and state.json fields.
    """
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
    """Clamp mesh reconstruction resolution to 128/256/384/512 and store it."""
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
    """Clamp Flux draft count to 1-6 and store it on the project."""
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
    """Store reconstruction backend: triposr or trellis. Raises ValueError otherwise."""
    backend = str(backend or "triposr").strip().lower()
    if backend not in {"triposr", "trellis"}:
        raise ValueError("Reconstruction must be triposr or trellis")
    store = open_store()
    store.write(job_id, "decision", "recon_backend", backend, exact=True)
    return save_state(job_id, recon_backend=backend)


def set_pipeline(job_id, path):
    """Store the project's modeling path: code-3d or text-image-3d."""
    if path not in {"code-3d", "text-image-3d"}:
        raise ValueError("Pipeline must be code-3d or text-image-3d")
    store = open_store()
    store.write(job_id, "path", "modeling_path", path, exact=True)
    return save_state(job_id, pipeline_choice=path)


def record_parts(job_id, files):
    """Append STL part paths to state.parts and set review to done.

    Non-project paths are skipped. Existing parts are kept; new ones append.
    Also writes each path as a memory file fact.
    """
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
    """True when the CAD chat box may run for this project.

    Agentic CAD (pipeline_choice code-3d, or unset) is always allowed.
    The image pipeline allows Design request only after project_parts exist,
    so Flux review stays on the pipeline form until parts can be refined.
    """
    state = load_state(job_id)
    if (state.get("pipeline_choice") or "code-3d") == "code-3d":
        return True
    return bool(project_parts(job_id))


def project_parts(job_id):
    """Return unique project-relative STL paths stored in state.parts."""
    state = load_state(job_id)
    parts = []
    for path in state.get("parts") or []:
        rel = project_file(path)
        if rel and rel not in parts:
            parts.append(rel)
    return parts


# ---------------------------------------------------------------------------
# Context packet for the model (replaces a raw transcript)
# ---------------------------------------------------------------------------

def context_packet(job_id, query=""):
    """Assemble the working-context text the agent and Flux brief writer see.

    Includes request, brief, draft, review state, pipeline settings, LoRA,
    mesh flags, optional joint_plan context, parts, recent feedback, and
    memory.summary(query). Writes packet.txt as a side effect and returns
    the same string. Joint context failures are ignored so a missing
    joint_plan module cannot block chat.
    """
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
