"""Local Orca MCP. Uses a staged slicer binary when present; never downloads one."""
# Role: stdio MCP server "orca" for optional local slicing and geometric
# support ranking. Invoked by pod/agent.py from pod/mcp.json. Containerfile
# runs `python pod/mcp_orca.py --test` at image build.
# install.sh may mount a host Orca binary at /opt/orca/orca-slicer and set
# ORCA_BIN in the studio container. This server never fetches a slicer and
# never starts a print. Tool docstrings are sent to the model; leave them
# unchanged. Desktop Codex registration uses a separate orca-slicer-mcp binary
# via register-mcp.sh, not this file.

import json
import os
import subprocess
import sys

from mcp.server.fastmcp import FastMCP

from orca_runtime import FLATPAK_ID, orca_bin, orca_command
from mcp_runtime import ROOT, outputs, rel, safe_path

server = FastMCP("orca")


# Reports whether a binary was found. Does not run the slicer.
@server.tool()
def orca_status() -> dict:
    """Report whether a local Orca binary is staged in this pod."""
    path = orca_bin(ROOT)
    return {
        "available": bool(path),
        "binary": path,
        "note": "Files-only design remains available when Orca is absent.",
    }


# Slice STL or 3MF with --slice 0 and --outputdir. Writes outputs()/orca-slice.log.
# Does not send the result to a printer.
@server.tool()
def slice_model(model_path: str, output_dir: str = "outputs/orca", settings: list[str] | None = None,
                filaments: list[str] | None = None) -> dict:
    """Slice local 3MF or STL to files only. Supply exported machine/process JSON in settings and material JSON in filaments for a bare STL. Never starts a print."""
    # slice_model: model_path must be STL or 3MF. output_dir defaults to outputs/orca.
    # This tool never starts a print and never downloads a slicer.
    binary = orca_bin(ROOT)
    # Missing binary raises RuntimeError with a files-only message.
    if not binary:
        raise RuntimeError("No local Orca binary is staged. Continue files-only.")
    # safe_path requires the model to exist inside ROOT with an allowed suffix.
    source = safe_path(model_path, suffixes={".stl", ".3mf"})
    dest = safe_path(output_dir, write=True)
    dest.mkdir(parents=True, exist_ok=True)
    # --slice 0 asks Orca to slice without opening a GUI. --outputdir is dest.
    # capture_output keeps slicer logs off the MCP stdio stream.
    before = {p: p.stat().st_mtime_ns for p in dest.rglob("*") if p.is_file()}
    flags = []
    profile_dirs = set()
    for flag, values in (("--load-settings", settings), ("--load-filaments", filaments)):
        if values:
            paths = [safe_path(value, suffixes={".json"}) for value in values]
            if any(";" in str(path) for path in paths):
                raise ValueError("Profile names cannot contain semicolons")
            profile_dirs.update(path.parent for path in paths)
            flags.extend([flag, ";".join(map(str, paths))])
    command, env = orca_command(binary)
    if binary == FLATPAK_ID:
        command = ["flatpak", "run", "--unshare=network", "--nofilesystem=host", "--nofilesystem=home",
                   *(f"--filesystem={folder}:ro" for folder in sorted(profile_dirs | {source.parent})),
                   f"--filesystem={dest}", FLATPAK_ID]
    result = subprocess.run(
        [*command, "--slice", "0", *flags, "--outputdir", str(dest), str(source)], cwd=dest,
        timeout=int(os.getenv("U1_CAD_TIMEOUT", "300")), capture_output=True, text=True, env=env,
    )
    log = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
    (outputs() / "orca-slice.log").write_text(log, encoding="utf-8")
    # Non-zero exit raises RuntimeError with the last 2000 log characters.
    if result.returncode:
        raise RuntimeError(log[-2000:] or "Orca slice failed")
    files = sorted(rel(p) for p in dest.rglob("*")
                   if p.is_file() and p.stat().st_size and p.stat().st_mtime_ns != before.get(p))
    if not any(name.lower().endswith((".gcode", ".gcode.3mf", ".gcode.gz", ".bgcode")) for name in files):
        raise RuntimeError("Orca produced no new G-code. " + log[-1000:])
    sys.path.insert(0, str(ROOT))
    from inspect_gcode import inspect_file
    checks = {}
    for name in files:
        if name.lower().endswith(".gcode"):
            try:
                checks[name] = inspect_file(safe_path(name, suffixes={".gcode"}))
            except (OSError, ValueError) as exc:
                checks[name] = {"error": str(exc)}
        elif name.lower().endswith((".gcode.3mf", ".gcode.gz", ".bgcode")):
            checks[name] = {"error": "Container requires slicer preview"}
    return {"binary": binary, "output": rel(dest), "files": files, "log": log[-2000:],
            "inspection": checks, "preview_required": True}


# Fallback ranking via supports.py when a verified slice is not available.
# Uses sys.executable, unlike mcp_workspace.rank_supports which uses CAD_PYTHON.
@server.tool()
def rank_supports(stl: str) -> dict:
    """Rank orientations geometrically when a verified slice is not available."""
    # rank_supports: stl must exist. This fallback uses sys.executable, unlike
    # mcp_workspace.rank_supports which uses CAD_PYTHON.
    source = safe_path(stl, suffixes={".stl"})
    result = subprocess.run(
        [sys.executable, str(ROOT / "supports.py"), str(source)],
        timeout=int(os.getenv("U1_CAD_TIMEOUT", "300")), capture_output=True, text=True, cwd=ROOT,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:] or "Support ranking failed")
    return {"stl": rel(source), "ranking": result.stdout.strip()}


if __name__ == "__main__":
    # --test prints orca_status JSON and does not start stdio MCP.
    if sys.argv[1:] == ["--test"]:
        print(json.dumps(orca_status()))
    else:
        server.run(transport="stdio")
