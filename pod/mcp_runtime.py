"""Shared helpers for the in-pod MCP servers. No network access."""
# Role: path sandbox and project-folder routing used by pod/mcp_workspace.py,
# pod/mcp_blender.py, pod/mcp_freecad.py, pod/mcp_orca.py, and pod/mcp_photo.py.
# Not launched as its own MCP server. Imported after the process cwd is the
# project root (container /app or the repo).
# U1_ROOT overrides the project root; default is the parent of this pod/
# directory. U1_JOB_ID is set by pod/agent.py call_mcp() for the current
# project. outputs/<folder>/.project files store that job id so tools can
# rewrite bare outputs/ paths into the named project folder.

import os
import re
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("U1_ROOT", APP)).resolve()
# Job ids are short tokens. Anything else is treated as unset so a bad env
# value cannot become a path segment.
JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


def current_job_id():
    """Return the current project job id from the environment.

    Inputs: U1_JOB_ID.
    Output: the id if it matches JOB_ID_RE, otherwise "".
    Side effects: none.
    """
    raw = os.environ.get("U1_JOB_ID", "").strip()
    return raw if JOB_ID_RE.match(raw) else ""


def project_dir():
    """Name of the current project's folder under outputs/.

    Inputs: current_job_id(); scans outputs/*/.project for a matching id.
    Output: the folder name when a marker matches, otherwise the raw job id,
    or "" when no job is set.
    Side effects: reads .project files. OSError on a marker is skipped.
    """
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
    """Prefix outputs/ paths with the current project folder when needed.

    Inputs: a path string from an MCP tool argument.
    Output: original string if no job is set or the path is not under outputs/;
    original string if the second segment is already the job id or project
    folder; otherwise outputs/<project_dir()>/... with the rest preserved.
    Side effects: calls project_dir(), which may read .project files.
    """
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
    """Resolve a project path and reject escapes, wrong suffixes, and missing files.

    Inputs: path string; write=True rewrites outputs/ via rewrite_output_path
    and creates parent directories; suffixes is an optional set of lowercase
    extensions including the dot.
    Output: resolved absolute Path inside ROOT.
    Side effects: on write, mkdir parents. Raises ValueError if the resolved
    path leaves ROOT, the suffix is unexpected, a write would overwrite a
    joints/source part, or a read path does not exist.
    """
    if write:
        value = rewrite_output_path(value)
    raw = Path(str(value))
    path = raw if raw.is_absolute() else (ROOT / raw)
    path = path.resolve()
    try:
        path.relative_to(ROOT)
    except ValueError as exc:
        raise ValueError("Path must stay inside the project root") from exc
    if os.getenv("U1_CAD_ONLY") == "1":
        allowed = [ROOT / "outputs"] if write else [ROOT / "inputs", ROOT / "outputs"]
        if not any(path.is_relative_to(base) for base in allowed):
            raise ValueError("CPU assistant reads inputs/ and outputs/ and writes only outputs/")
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
    """Return path relative to ROOT as a string.

    Inputs: any path-like value.
    Output: relative POSIX-style string from Path.relative_to.
    Side effects: resolve() on the path. Raises ValueError if it is outside ROOT.
    """
    return str(Path(path).resolve().relative_to(ROOT))


def outputs():
    """Return the current project's outputs folder, creating it if needed.

    Inputs: project_dir().
    Output: ROOT/outputs/<job folder> when a job is set, else ROOT/outputs.
    Side effects: mkdir parents.
    """
    job = project_dir()
    folder = ROOT / "outputs" / job if job else ROOT / "outputs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder
