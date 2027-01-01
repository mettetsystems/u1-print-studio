"""Shared offline slicer discovery for setup and MCP."""
import os
import shutil
import subprocess
from pathlib import Path

FLATPAK_ID = "com.orcaslicer.OrcaSlicer"


def _executable(path):
    candidate = Path(path) if path else None
    if candidate and candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate.resolve())
    return None


def _from_tree(root):
    """Return the first runnable slicer inside an extracted AppImage tree."""
    root = Path(root)
    for relative in (
        "orca-slicer",
        "AppRun",
        "usr/bin/orca-slicer",
        "usr/bin/Snapmaker_Orca",
        "usr/bin/snapmaker-orca",
        "bin/orca-slicer",
    ):
        found = _executable(root / relative)
        if found:
            return found
    return None


def orca_bin(root):
    """Find a staged Orca executable.

    Inputs: ORCA_BIN if set; else PATH names orca-slicer and Snapmaker_Orca;
    else ROOT/vendor/orca extracted tree or binary; else /opt/orca.
    Output: path string of the first existing executable file, Flatpak ID, or None.
    Side effects: filesystem stats only.
    """
    # ORCA_BIN, when set, is tried first. install.sh may set it to the mounted
    # pod path after staging vendor/orca or an explicit host binary.
    env = os.environ.get("ORCA_BIN", "").strip()
    found = _executable(env)
    if found:
        return found
    if env and Path(env).is_dir():
        found = _from_tree(env)
        if found:
            return found
    for item in (
        shutil.which("orca-slicer") or "",
        shutil.which("Snapmaker_Orca") or "",
        str(Path(root) / "vendor/orca/orca-slicer"),
    ):
        found = _executable(item)
        if found:
            return found
    for tree in (Path(root) / "vendor/orca", Path("/opt/orca")):
        found = _from_tree(tree)
        if found:
            return found
    found = _executable("/opt/orca/orca-slicer")
    if found:
        return found
    flatpak = shutil.which("flatpak")
    if flatpak:
        try:
            result = subprocess.run([flatpak, "info", FLATPAK_ID], capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode == 0:
            return FLATPAK_ID
    # None means the slicer is not staged. Callers must not download one.
    return None


def orca_command(binary):
    """Build the argv and environment needed to run a staged slicer.

    AppImage and AppRun launches set APPIMAGE_EXTRACT_AND_RUN so the pod
    does not need FUSE. Flatpak stays a separate argv form.
    """
    env = os.environ.copy()
    if binary == FLATPAK_ID:
        return ["flatpak", "run", "--unshare=network", "--nofilesystem=host", "--nofilesystem=home", FLATPAK_ID], env
    path = Path(binary)
    if path.name in {"AppRun", "orca-slicer"} or path.suffix == ".AppImage" or path.name.endswith(".AppImage"):
        env["APPIMAGE_EXTRACT_AND_RUN"] = "1"
    return [binary], env
