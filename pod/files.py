"""Safe local file listing, upload names and download paths for the pod app.

This module is the path gate for the HTTP UI in app.py. Uploads land under
inputs/; downloads are limited to inputs/ and outputs/. list_downloads()
asks artifacts.py for the current project's output folder and recorded
files so the Downloads list stays scoped to one project. markup.py and
joint_plan.py also import safe_download when they need a resolved STL.
"""
import os
from pathlib import Path
from uuid import uuid4

# ---------------------------------------------------------------------------
# Constants and project root
# ---------------------------------------------------------------------------

# Downloads may only resolve inside these two top-level folders.
DOWNLOAD_ROOTS = ("outputs", "inputs")
# Matches the 128 MiB STL cap mentioned in the studio README and app.py upload handler.
UPLOAD_LIMIT = 128 * 1024 * 1024
REFERENCE_LIMIT = 12 * 1024 * 1024


def project_root():
    """Return the studio root.

    U1_ROOT overrides the default parent of this pod/ directory so tests can
    point the helpers at a temporary tree. The path is resolved so later
    relative_to() checks use a canonical prefix.
    """
    return Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parents[1])).resolve()


# ---------------------------------------------------------------------------
# Input listing and upload names
# ---------------------------------------------------------------------------

def list_inputs():
    """List top-level STL files already sitting in inputs/.

    Used by GET /api/status so the UI can show previously uploaded models.
    Nested folders and non-STL files are ignored. Returns a list of
    {"path": relative path, "bytes": size} dicts, or [] if inputs/ is missing.
    """
    root = project_root()
    folder = root / "inputs"
    if not folder.is_dir():
        return []
    files = []
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() == ".stl":
            files.append({"path": str(path.relative_to(root)), "bytes": path.stat().st_size})
    return files


def store_reference(job_id, stream):
    """Decode a still image and store a bounded, metadata-free Flux input."""
    from PIL import Image, ImageOps
    from artifacts import JOB_ID_RE

    if not JOB_ID_RE.fullmatch(job_id) or job_id in {".", ".."}:
        raise ValueError("Invalid project")
    try:
        with Image.open(stream, formats=("JPEG", "PNG", "WEBP")) as source:
            if source.width * source.height > 24_000_000:
                raise ValueError("Choose an image up to 24 megapixels")
            if getattr(source, "is_animated", False):
                raise ValueError("Choose a still image")
            source.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
            image = ImageOps.exif_transpose(source).convert("RGBA")
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Choose a valid PNG, JPEG or WebP image") from exc

    # Schnell resizes its input to a square. Pad portrait references to keep proportions.
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2), image)
    root = project_root()
    folder = root / "inputs" / "references" / job_id
    if folder.resolve() != folder:
        raise ValueError("Invalid reference folder")
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (uuid4().hex + ".png")
    with target.open("xb") as output:
        canvas.save(output, format="PNG")
    return str(target.relative_to(root))


def discard_reference(job_id, rel):
    """Only remove generated copies belonging to this project."""
    import re
    if not re.fullmatch(r"inputs/references/" + re.escape(job_id) + r"/[a-f0-9]{32}\.png", rel):
        return
    target = project_root() / rel
    if target.resolve() == target:
        target.unlink(missing_ok=True)


def safe_upload_name(name):
    """Turn a browser filename into a safe inputs/*.stl basename.

    Strips any directory components, replaces non-alphanumeric stem characters
    with underscores, and requires a .stl suffix. Raises ValueError for other
    extensions. The returned name is at most 80 stem characters plus ".stl".
    Collision handling (unique suffix) lives in app.upload_stl, not here.
    """
    raw = Path(str(name or "")).name
    stem = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in Path(raw).stem).strip("._")
    if not stem:
        stem = "upload"
    if Path(raw).suffix.lower() != ".stl":
        raise ValueError("Upload an STL file")
    return stem[:80] + ".stl"


# ---------------------------------------------------------------------------
# Download path checks
# ---------------------------------------------------------------------------

def safe_download(rel):
    """Resolve a relative download path and refuse anything outside inputs/outputs.

    Rejects absolute paths and ".." segments before resolving, then checks the
    resolved target is the inputs or outputs directory itself or a child of
    one of them. Raises ValueError for a bad path and FileNotFoundError when
    the file is missing. Returns the resolved Path for FileResponse.
    """
    raw = Path(rel)
    if raw.is_absolute() or ".." in raw.parts:
        raise ValueError("Invalid download path")
    root = project_root()
    target = (root / raw).resolve()
    allowed = [(root / name).resolve() for name in DOWNLOAD_ROOTS]
    # target == base covers a request for the folder itself; parents covers files inside it.
    if not any(target == base or base in target.parents for base in allowed):
        raise ValueError("Downloads are limited to inputs/ and outputs/")
    if not target.is_file():
        raise FileNotFoundError(rel)
    return target


def _download_item(path):
    """Build one Downloads-list row: relative path, byte size, and /download/ URL."""
    rel = str(path.relative_to(project_root()))
    return {
        "path": rel,
        "bytes": path.stat().st_size,
        "url": "/download/" + rel,
    }


# ---------------------------------------------------------------------------
# Per-project download listing
# ---------------------------------------------------------------------------

def list_downloads(job_id=None):
    """List files the current project may download.

    Without a job_id the list is empty so the UI cannot dump every output.
    With a job_id this walks the project's slug folder from
    artifacts.ensure_project_outputs, then a legacy outputs/<job_id>/ folder
    if it still exists, then any extra paths recorded in project artifacts
    (draft images, parts, memory file rows). Hidden markers .gitkeep and
    .project are skipped. Returns a list of _download_item dicts.
    """
    if not job_id:
        return []
    from artifacts import ensure_project_outputs, project_recorded_files
    folder = ensure_project_outputs(job_id)
    root = project_root()
    files = []
    seen = set()

    def add(path):
        """Append one download row if the path is a real, unseen project file."""
        # Skip missing files, project markers, paths that escape the repo, and duplicates.
        if any(part.startswith(".fit-") for part in path.parts):
            return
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
    # Older jobs wrote under outputs/<uuid>/ before slug folders existed.
    legacy = root / "outputs" / str(job_id)
    if legacy.is_dir() and legacy.resolve() != folder.resolve():
        for path in sorted(legacy.rglob("*")):
            add(path)
    # Draft PNGs and pipeline files may live outside the slug folder.
    for rel in project_recorded_files(job_id):
        add(root / rel)
    return files
