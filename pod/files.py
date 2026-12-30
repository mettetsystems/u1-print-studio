"""Safe local file listing, upload names and download paths for the pod app."""
import os
from pathlib import Path

DOWNLOAD_ROOTS = ("outputs", "inputs")
UPLOAD_LIMIT = 128 * 1024 * 1024


def project_root():
    return Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()


def list_inputs():
    root = project_root()
    folder = root / "inputs"
    if not folder.is_dir():
        return []
    files = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() == ".stl":
            files.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size})
    return files


def safe_upload_name(name):
    raw = Path(str(name or "")).name
    stem = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in Path(raw).stem).strip("._")
    if not stem:
        stem = "upload"
    if Path(raw).suffix.lower() != ".stl":
        raise ValueError("Upload an STL file")
    return stem[:80] + ".stl"


def safe_download(rel):
    raw = Path(rel)
    if raw.is_absolute() or ".." in raw.parts:
        raise ValueError("Invalid download path")
    root = project_root()
    target = (root / raw).resolve()
    allowed = [(root / name).resolve() for name in DOWNLOAD_ROOTS]
    if not any(target == base or base in target.parents for base in allowed):
        raise ValueError("Downloads are limited to inputs/ and outputs/")
    if not target.is_file():
        raise FileNotFoundError(rel)
    return target


def _download_item(path):
    rel = str(path.relative_to(project_root()))
    return {
        "path": rel,
        "bytes": path.stat().st_size,
        "url": "/download/" + rel,
    }


def list_downloads(job_id=None):
    if not job_id:
        return []
    from artifacts import ensure_project_outputs, project_recorded_files
    folder = ensure_project_outputs(job_id)
    root = project_root()
    files = []
    seen = set()

    def add(path):
        if not path.is_file() or path.name in {".gitkeep", ".project"}:
            return
        try:
            rel = str(path.resolve().relative_to(root))
        except ValueError:
            return
        if rel in seen:
            return
        if not (rel.startswith("outputs/") or rel.startswith("inputs/")):
            return
        seen.add(rel)
        files.append(_download_item(path))

    if folder.is_dir():
        for path in sorted(folder.rglob("*")):
            add(path)
    legacy = root / "outputs" / str(job_id)
    if legacy.is_dir() and legacy.resolve() != folder.resolve():
        for path in sorted(legacy.rglob("*")):
            add(path)
    for rel in project_recorded_files(job_id):
        add(root / rel)
    return files
