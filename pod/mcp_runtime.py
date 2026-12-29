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


def rewrite_output_path(value):
    raw = str(value or "")
    job = current_job_id()
    if not job:
        return raw
    path = Path(raw)
    parts = path.parts
    if parts and parts[0] == "outputs":
        if len(parts) > 1 and parts[1] == job:
            return raw
        rest = Path(*parts[1:]) if len(parts) > 1 else Path()
        return str(Path("outputs") / job / rest)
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
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.exists():
        raise ValueError(f"Missing path: {path.relative_to(ROOT)}")
    return path


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def outputs():
    job = current_job_id()
    folder = ROOT / "outputs" / job if job else ROOT / "outputs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder
