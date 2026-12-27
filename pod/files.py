"""Safe local file listing, upload names and download paths for the pod app."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()
DOWNLOAD_ROOTS = ("outputs", "inputs")
UPLOAD_LIMIT = 128 * 1024 * 1024


def list_inputs():
    folder = ROOT / "inputs"
    if not folder.is_dir():
        return []
    files = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() == ".stl":
            files.append({"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size})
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
    target = (ROOT / raw).resolve()
    allowed = [(ROOT / name).resolve() for name in DOWNLOAD_ROOTS]
    if not any(target == base or base in target.parents for base in allowed):
        raise ValueError("Downloads are limited to inputs/ and outputs/")
    if not target.is_file():
        raise FileNotFoundError(rel)
    return target


def list_downloads():
    files = []
    for name in DOWNLOAD_ROOTS:
        folder = ROOT / name
        if not folder.is_dir():
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.name != ".gitkeep":
                files.append({
                    "path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "url": "/download/" + str(path.relative_to(ROOT)),
                })
    return files
