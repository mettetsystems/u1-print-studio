"""Local selection, tags and manual edit notes for the design agent.

The WebGL viewer in markup.js posts pins, tags and preview transforms here
through app.py routes under /api/markup and /api/models. Items persist in
data/u1-markup.json (override with U1_MARKUP_PATH). Each save also writes a
markup fact into memory.py so graph.prepare can append the job summary to
the next design prompt. apply_preview writes a transformed STL under
outputs/<job_id>/ using inspect_stl.adjust_file; it does not change the
source mesh.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

from memory import open_store, project_file, safe_text

# ---------------------------------------------------------------------------
# Paths and JSON store
# ---------------------------------------------------------------------------

def project_root():
    """Return the resolved studio root, honoring U1_ROOT for tests."""
    return Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()


def store_path():
    """Return the markup JSON path, creating its parent directory.

    Default is data/u1-markup.json. Tests set U1_MARKUP_PATH to a temp file.
    """
    override = os.environ.get("U1_MARKUP_PATH", "").strip()
    path = Path(override) if override else project_root() / "data" / "u1-markup.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_all():
    """Load the whole markup map keyed by job_id, or {} if the file is absent."""
    path = store_path()
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_all(data):
    """Rewrite the markup JSON file with pretty-printed content."""
    path = store_path()
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# STL discovery for the viewer
# ---------------------------------------------------------------------------

def looks_like_stl(path):
    """Return True if path looks like a binary or ASCII STL.

    Binary STL is 80-byte header + uint32 triangle count + 50 bytes per
    triangle. ASCII STL starts with "solid". Files smaller than 15 bytes
    are rejected. This keeps text files that happen to end in .stl out of
    the model list (see test_pod.test_markup_tags_stay_local_and_preview).
    """
    size = path.stat().st_size
    if size < 15:
        return False
    with path.open("rb") as handle:
        head = handle.read(84)
    if len(head) >= 84:
        count = int.from_bytes(head[80:84], "little")
        if count and 84 + count * 50 == size:
            return True
    sample = path.read_bytes()[:256].decode("utf-8", "ignore").lstrip().lower()
    return sample.startswith("solid")


def list_models():
    """Walk inputs/ and outputs/ for real STL files the viewer can open.

    Each row is {"path", "bytes", "url"} with url pointing at /download/.
    Used by GET /api/models. Non-STL content with an .stl suffix is skipped.
    """
    files = []
    for folder in ("inputs", "outputs"):
        root = project_root() / folder
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.stl")):
            if any(part.startswith(".fit-") for part in path.parts) or not looks_like_stl(path):
                continue
            files.append({
                "path": str(path.relative_to(project_root())),
                "bytes": path.stat().st_size,
                "url": "/download/" + str(path.relative_to(project_root())),
            })
    return files


# ---------------------------------------------------------------------------
# Item validation and per-job CRUD
# ---------------------------------------------------------------------------

def clean_item(item):
    """Normalize one viewer markup item or raise ValueError.

    Required: file must resolve under inputs/ or outputs/ via project_file.
    hit_mm is the click point in model millimeters. scale must be in (0, 10].
    translate and rotate are 3-vectors (mm and degrees). Optional "where"
    is a short orientation phrase from the viewer. Missing id gets a 10-char
    uuid. Notes and tags go through memory.safe_text so secrets are dropped.
    """
    path = project_file(item.get("file") or "")
    if not path:
        raise ValueError("Markup files must stay under inputs/ or outputs/")
    note = safe_text(item.get("note") or "", 400)
    tag = safe_text(item.get("tag") or Path(path).stem, 80) or Path(path).stem
    hit = item.get("hit_mm") or [0, 0, 0]
    if len(hit) != 3:
        raise ValueError("hit_mm needs three numbers")
    scale = float(item.get("scale") or 1)
    if scale <= 0 or scale > 10:
        raise ValueError("Scale must be greater than 0 and at most 10")
    translate = [float(v) for v in (item.get("translate") or [0, 0, 0])]
    rotate = [float(v) for v in (item.get("rotate") or [0, 0, 0])]
    if len(translate) != 3 or len(rotate) != 3:
        raise ValueError("Translate and rotate need three numbers")
    return {
        "id": safe_text(item.get("id") or uuid4().hex[:10], 40),
        "file": path,
        "tag": tag,
        "note": note,
        "hit_mm": [round(float(v), 3) for v in hit],
        "scale": scale,
        "translate": [round(v, 3) for v in translate],
        "rotate": [round(v, 3) for v in rotate],
        **({"where": safe_text(item["where"], 80)} if item.get("where") else {}),
    }


def get_job(job_id):
    """Return the markup record for one job, or an empty items list."""
    return load_all().get(job_id) or {"job_id": job_id, "items": []}


def save_item(job_id, item):
    """Insert or replace one markup item and mirror it into job memory.

    Replacing uses the item id. The job keeps at most the last 40 items.
    Side effects: writes the JSON store, creates the memory job if needed,
    stores a markup fact keyed by item id, and if a note is present stores
    a requirement keyed "markup:<tag>". Returns the updated job dict.
    """
    if not job_id:
        raise ValueError("Start a design chat before saving markup")
    clean = clean_item(item)
    data = load_all()
    job = data.get(job_id) or {"job_id": job_id, "items": []}
    items = [row for row in job["items"] if row.get("id") != clean["id"]]
    items.append(clean)
    job["items"] = items[-40:]
    data[job_id] = job
    save_all(data)
    store = open_store()
    store.create_job(job_id=job_id)
    summary = item_summary(clean)
    store.write(job_id, "markup", clean["id"], summary, exact=True)
    if clean["note"]:
        store.write(job_id, "requirement", "markup:" + clean["tag"], clean["note"], exact=True)
    return job


def delete_item(job_id, item_id):
    """Remove one markup item by id and forget the matching memory key.

    Does not raise if the job or item is missing; the returned job simply
    has that id filtered out. Memory forget runs only when the job exists.
    """
    data = load_all()
    job = data.get(job_id) or {"job_id": job_id, "items": []}
    job["items"] = [row for row in job["items"] if row.get("id") != item_id]
    data[job_id] = job
    save_all(data)
    store = open_store()
    if store.get_job(job_id):
        store.forget(job_id, key=item_id)
    return job


# ---------------------------------------------------------------------------
# Summaries for the agent prompt and preview transforms
# ---------------------------------------------------------------------------

def item_summary(item):
    """One-line description of a markup item for memory and the agent prompt.

    Always includes tag, file and hit point. Scale, move, rotate, optional
    where, and the user note are appended only when they differ from defaults.
    """
    bits = [item["tag"], item["file"], f"hit {item['hit_mm']} mm"]
    if item.get("where"):
        bits.append(item["where"])
    if item["scale"] != 1:
        bits.append(f"scale {item['scale']}")
    if any(item["translate"]):
        bits.append(f"move {item['translate']} mm")
    if any(item["rotate"]):
        bits.append(f"rotate {item['rotate']} deg")
    if item["note"]:
        bits.append(item["note"])
    return "; ".join(bits)


def job_summary(job_id):
    """Bullet list of every markup item for this job, or "" if none.

    graph.prepare appends this to the user prompt. agent.compact_system
    includes the tail of it for the developer-mode context window.
    """
    items = get_job(job_id).get("items") or []
    if not items:
        return ""
    return "\n".join("- " + item_summary(item) for item in items)


def apply_preview(job_id, item_id):
    """Write a transformed copy of the marked STL and record the output path.

    Looks up the item, sanitizes job_id for a folder name, and writes
    outputs/<job_id>/markup-<tag>-<id>.stl via inspect_stl.adjust_file using
    the stored scale, rotate and translate. The source file is unchanged.
    Side effects: creates the output folder, records the new path in memory.
    Returns the inspect report plus path and source. Raises ValueError if
    the item is missing or job_id sanitizes to empty.
    """
    job = get_job(job_id)
    item = next((row for row in job["items"] if row["id"] == item_id), None)
    if not item:
        raise ValueError("Unknown markup item")
    root = project_root()
    source = root / item["file"]
    key = "".join(ch for ch in str(job_id) if ch.isalnum() or ch in "._-")[:80]
    if not key:
        raise ValueError("Start a design chat before saving markup")
    dest = root / "outputs" / key / f"markup-{item['tag']}-{item['id']}.stl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    import sys
    sys.path.insert(0, str(root))
    from inspect_stl import adjust_file
    report = adjust_file(
        source,
        dest,
        scale=item["scale"],
        rotate_deg=item["rotate"],
        translate=item["translate"],
    )
    report["path"] = str(dest.relative_to(root))
    report["source"] = item["file"]
    store = open_store()
    store.create_job(job_id=job_id)
    store.write(job_id, "file", report["path"], report["path"], exact=True)
    return report
