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
import shutil
import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from mcp_runtime import ROOT, outputs, rel, safe_path

server = FastMCP("orca")


def orca_bin():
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
        str(ROOT / "vendor/orca/orca-slicer"),
        "/opt/orca/orca-slicer",
    ]
    for item in candidates:
        path = Path(item) if item else None
        if path and path.is_file() and os.access(path, os.X_OK):
            return str(path)
    # None means files-only slicing; callers must not download a slicer.
    return None


# Reports whether a binary was found. Does not run the slicer.
@server.tool()
def orca_status() -> dict:
    """Report whether a local Orca binary is staged in this pod."""
    path = orca_bin()
    return {
        "available": bool(path),
        "binary": path,
        "note": "Files-only design remains available when Orca is absent.",
    }


# Slice STL or 3MF with --slice 0 and --outputdir. Writes outputs()/orca-slice.log.
# Does not send the result to a printer.
@server.tool()
def slice_model(model_path: str, output_dir: str = "outputs/orca") -> dict:
    """Slice a local 3MF or STL with the staged Orca binary. Does not start a print."""
    # slice_model: model_path must be STL or 3MF. output_dir defaults to outputs/orca.
    # This tool never starts a print and never downloads a slicer.
    binary = orca_bin()
    # Missing binary raises RuntimeError with a files-only message.
    if not binary:
        raise RuntimeError("No local Orca binary is staged. Continue files-only.")
    # safe_path requires the model to exist inside ROOT with an allowed suffix.
    source = safe_path(model_path, suffixes={".stl", ".3mf"})
    dest = safe_path(output_dir, write=True)
    dest.mkdir(parents=True, exist_ok=True)
    # --slice 0 asks Orca to slice without opening a GUI. --outputdir is dest.
    # capture_output keeps slicer logs off the MCP stdio stream.
    result = subprocess.run(
        [binary, "--slice", "0", "--outputdir", str(dest), str(source)],
        capture_output=True, text=True,
    )
    log = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
    (outputs() / "orca-slice.log").write_text(log, encoding="utf-8")
    # Non-zero exit raises RuntimeError with the last 2000 log characters.
    if result.returncode:
        raise RuntimeError(log[-2000:] or "Orca slice failed")
    files = sorted(rel(p) for p in dest.rglob("*") if p.is_file())
    return {"binary": binary, "output": rel(dest), "files": files, "log": log[-2000:]}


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
        capture_output=True, text=True, cwd=ROOT,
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
