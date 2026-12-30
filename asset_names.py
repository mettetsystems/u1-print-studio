"""Project-named output folders and ascending generation counts.

Role
----
This module turns a project title into a filesystem slug, allocates
outputs/<slug>/ for a job, and creates the next numbered generation
folder such as Owl-figurine-01. A .project marker file records which
job_id owns a slug so two projects with the same title do not collide.

How it is started
-----------------
It is a library. mini_pipeline.py uses generation_stem,
next_generation_folder and project_folder for every draft, recon and
parts run. pod/artifacts.py uses allocate_project_slug and
project_folder when the studio creates or opens a project.
test_pipeline.py covers slug, folder and generation numbering.

How it connects
---------------
U1_ROOT overrides the project root (tests point it at a temp dir).
Generation folders live under outputs/<slug>/<slug>-NN/. File stems
inside a generation use the folder name, for example
Owl-figurine-01-preview.stl.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

# Anything that is not a safe filename character becomes a hyphen.
SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def project_root():
    """Studio root directory.

    Inputs: none; U1_ROOT overrides the directory that contains this file.
    Outputs: resolved Path.
    Side effects: none.
    """
    return Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parent)).resolve()


def project_slug(name):
    """Filesystem slug for a project title.

    Inputs: name (str).
    Outputs: slug of at most 60 characters. Empty input becomes "project".
    Side effects: none.
    """
    raw = str(name or "").strip()
    slug = SLUG_RE.sub("-", raw)
    # Collapse runs of hyphens and strip punctuation from the ends.
    slug = re.sub(r"-{2,}", "-", slug).strip(".-_")
    return (slug or "project")[:60]


def _marker_job(folder):
    """Read the job_id stored in folder/.project, or "" if missing.

    Inputs: folder (Path).
    Outputs: stripped job id string, or "".
    Side effects: reads the filesystem; OSError becomes "".
    """
    marker = folder / ".project"
    if not marker.is_file():
        return ""
    try:
        return marker.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def allocate_project_slug(name, job_id=""):
    """Pick a free outputs/ slug, reusing one already owned by job_id.

    Inputs: name (project title); job_id (str, may be empty).
    Outputs: slug string. Does not create the folder.
    Side effects: mkdir outputs/ if needed; reads existing .project markers.
    """
    key = str(job_id or "").strip()
    # Fall back to the job id when the title is empty so a folder still
    # has a stable name.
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
        # Same job may reopen its own folder; a different owner forces
        # Owl-figurine-2, Owl-figurine-3, ...
        if key and owner == key:
            return candidate
        candidate = f"{base}-{n}"
        n += 1
        if n > 200:
            # Give up on numeric suffixes and use a short job-id fragment.
            suffix = key[:8] if key else "x"
            return f"{base}-{suffix}"


def project_folder(job_id="", project_name=""):
    """Return (and create) the outputs folder for a job.

    Inputs: job_id and project_name (str). Empty job_id returns outputs/.
    Outputs: Path to outputs/ or outputs/<slug>/.
    Side effects: mkdir; writes .project with the job id on first create.
    """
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
    """Create the next numbered generation directory for a project.

    Inputs: job_id and project_name (str).
    Outputs: (Path to <slug>-NN, int generation number starting at 1).
    Side effects: mkdir the project folder and the new generation folder.
    """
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
    # Two-digit padding keeps Owl-figurine-01 sorting before -10.
    dest = folder / f"{slug}-{number:02d}"
    dest.mkdir(parents=True, exist_ok=True)
    return dest, number


def generation_stem(folder):
    """Filename stem for assets inside a generation folder.

    Inputs: folder (path-like).
    Outputs: the folder's basename, e.g. "Owl-figurine-01".
    Side effects: none.
    """
    return Path(folder).name
