"""Shared offline slicer discovery for setup and MCP."""
import os
import shutil
import subprocess
from pathlib import Path

FLATPAK_ID = "com.orcaslicer.OrcaSlicer"


def orca_bin(root):
    """Find a staged Orca executable.

    Inputs: ORCA_BIN if set; else PATH names orca-slicer and Snapmaker_Orca;
    else ROOT/vendor/orca/orca-slicer; else /opt/orca/orca-slicer.
    Output: path string of the first existing executable file, or None.
    Side effects: filesystem stats only.
    """
    # ORCA_BIN, when set, is tried first. install.sh may set it to /opt/orca/orca-slicer
    # inside the studio container after mounting a host binary.
    env = os.environ.get("ORCA_BIN", "").strip()
    candidates = [env] if env else []
    # Then PATH names orca-slicer and Snapmaker_Orca, the vendored binary, and
    # the pod mount point /opt/orca/orca-slicer.
    candidates += [
        shutil.which("orca-slicer") or "",
        shutil.which("Snapmaker_Orca") or "",
        str(root / "vendor/orca/orca-slicer"),
        "/opt/orca/orca-slicer",
    ]
    for item in candidates:
        path = Path(item) if item else None
        if path and path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
    flatpak = shutil.which("flatpak")
    if flatpak:
        try:
            result = subprocess.run([flatpak, "info", FLATPAK_ID], capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if result.returncode == 0:
            return FLATPAK_ID
    # None means files-only slicing; callers must not download a slicer.
    return None
