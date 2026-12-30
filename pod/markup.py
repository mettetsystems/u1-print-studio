"""Local selection, tags and manual edit notes for the design agent."""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

from memory import open_store, project_file, safe_text

def project_root():
    return Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()


def store_path():
    override = os.environ.get("U1_MARKUP_PATH", "").strip()
    path = Path(override) if override else project_root() / "data" / "u1-markup.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_all():
    path = store_path()
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_all(data):
    path = store_path()
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def looks_like_stl(path):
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
    files = []
    for folder in ("inputs", "outputs"):
        root = project_root() / folder
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.stl")):
            if not looks_like_stl(path):
                continue
            files.append({
                "path": str(path.relative_to(project_root())),
                "bytes": path.stat().st_size,
                "url": "/download/" + str(path.relative_to(project_root())),
            })
    return files


def clean_item(item):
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
    return load_all().get(job_id) or {"job_id": job_id, "items": []}


def save_item(job_id, item):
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
    data = load_all()
    job = data.get(job_id) or {"job_id": job_id, "items": []}
    job["items"] = [row for row in job["items"] if row.get("id") != item_id]
    data[job_id] = job
    save_all(data)
    store = open_store()
    if store.get_job(job_id):
        store.forget(job_id, key=item_id)
    return job


def item_summary(item):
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
    items = get_job(job_id).get("items") or []
    if not items:
        return ""
    return "\n".join("- " + item_summary(item) for item in items)


def apply_preview(job_id, item_id):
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
