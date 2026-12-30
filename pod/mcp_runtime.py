"""Shared helpers for the in-pod MCP servers. No network access."""
import os
import re
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("U1_ROOT", APP)).resolve()
JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


def current_job_id():
    raw = os.environ.get("U1_JOB_ID", "").strip()
    return raw if JOB_ID_RE.match(raw) else ""


def project_dir():
    """Name of the current project's folder under outputs/."""
    job = current_job_id()
    if not job:
        return ""
    base = ROOT / "outputs"
    if base.is_dir():
        for marker in base.glob("*/.project"):
            try:
                if marker.read_text(encoding="utf-8").strip() == job:
                    return marker.parent.name
            except OSError:
                continue
    return job


def rewrite_output_path(value):
    raw = str(value or "")
    job = current_job_id()
    if not job:
        return raw
    path = Path(raw)
    parts = path.parts
    if parts and parts[0] == "outputs":
        folder = project_dir()
        if len(parts) > 1 and parts[1] in (job, folder):
            return raw
        rest = Path(*parts[1:]) if len(parts) > 1 else Path()
        return str(Path("outputs") / folder / rest)
    return raw


def safe_path(value, *, write=False, suffixes=None):
    if write:
        value = rewrite_output_path(value)
    raw = Path(str(value))
    path = raw if raw.is_absolute() else (ROOT / raw)
    path = path.resolve()
    try:
        path.relative_to(ROOT)
    except ValueError as exc:
        raise ValueError("Path must stay inside the project root") from exc
    if suffixes and path.suffix.lower() not in suffixes:
        raise ValueError("Unexpected file type")
    if write:
        if path.exists() and "joints" in path.parts and "source" in path.parts:
            raise ValueError("That is a source part of the joint draft. Write to a new file name.")
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.exists():
        raise ValueError(f"Missing path: {path.relative_to(ROOT)}")
    return path


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def outputs():
    job = project_dir()
    folder = ROOT / "outputs" / job if job else ROOT / "outputs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder
