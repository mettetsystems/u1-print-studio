"""Project-named output folders and ascending generation counts."""
from __future__ import annotations

import os
import re
from pathlib import Path

SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def project_root():
    return Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parent)).resolve()


def project_slug(name):
    raw = str(name or "").strip()
    slug = SLUG_RE.sub("-", raw)
    slug = re.sub(r"-{2,}", "-", slug).strip(".-_")
    return (slug or "project")[:60]


def _marker_job(folder):
    marker = folder / ".project"
    if not marker.is_file():
        return ""
    try:
        return marker.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def allocate_project_slug(name, job_id=""):
    key = str(job_id or "").strip()
    base = project_slug(name or key)
    root = project_root() / "outputs"
    root.mkdir(parents=True, exist_ok=True)
    candidate = base
    n = 2
    while True:
        path = root / candidate
        if not path.exists():
            return candidate
        owner = _marker_job(path)
        if key and owner == key:
            return candidate
        candidate = f"{base}-{n}"
        n += 1
        if n > 200:
            suffix = key[:8] if key else "x"
            return f"{base}-{suffix}"


def project_folder(job_id="", project_name=""):
    key = str(job_id or "").strip()
    root = project_root() / "outputs"
    root.mkdir(parents=True, exist_ok=True)
    if not key:
        return root
    slug = allocate_project_slug(project_name or key, key)
    folder = root / slug
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / ".project"
    if not marker.is_file():
        marker.write_text(key + "\n", encoding="utf-8")
    return folder


def next_generation_folder(job_id="", project_name=""):
    folder = project_folder(job_id, project_name)
    slug = folder.name if job_id else "generation"
    highest = 0
    pattern = re.compile(rf"^{re.escape(slug)}-(\d+)$")
    if folder.is_dir():
        for child in folder.iterdir():
            match = pattern.fullmatch(child.name)
            if match and child.is_dir():
                highest = max(highest, int(match.group(1)))
    number = highest + 1
    dest = folder / f"{slug}-{number:02d}"
    dest.mkdir(parents=True, exist_ok=True)
    return dest, number


def generation_stem(folder):
    return Path(folder).name
