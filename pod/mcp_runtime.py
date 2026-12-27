"""Shared helpers for the in-pod MCP servers. No network access."""
import os
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("U1_ROOT", APP)).resolve()


def safe_path(value, *, write=False, suffixes=None):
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
    folder = ROOT / "outputs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder
