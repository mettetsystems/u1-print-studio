"""Local Orca MCP. Uses a staged slicer binary when present; never downloads one."""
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
    env = os.environ.get("ORCA_BIN", "").strip()
    candidates = [env] if env else []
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
    return None


@server.tool()
def orca_status() -> dict:
    """Report whether a local Orca binary is staged in this pod."""
    path = orca_bin()
    return {
        "available": bool(path),
        "binary": path,
        "note": "Files-only design remains available when Orca is absent.",
    }


@server.tool()
def slice_model(model_path: str, output_dir: str = "outputs/orca") -> dict:
    """Slice a local 3MF or STL with the staged Orca binary. Does not start a print."""
    binary = orca_bin()
    if not binary:
        raise RuntimeError("No local Orca binary is staged. Continue files-only.")
    source = safe_path(model_path, suffixes={".stl", ".3mf"})
    dest = safe_path(output_dir, write=True)
    dest.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [binary, "--slice", "0", "--outputdir", str(dest), str(source)],
        capture_output=True, text=True,
    )
    log = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
    (outputs() / "orca-slice.log").write_text(log, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(log[-2000:] or "Orca slice failed")
    files = sorted(rel(p) for p in dest.rglob("*") if p.is_file())
    return {"binary": binary, "output": rel(dest), "files": files, "log": log[-2000:]}


@server.tool()
def rank_supports(stl: str) -> dict:
    """Rank orientations geometrically when a verified slice is not available."""
    source = safe_path(stl, suffixes={".stl"})
    result = subprocess.run(
        [sys.executable, str(ROOT / "supports.py"), str(source)],
        capture_output=True, text=True, cwd=ROOT,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-2000:] or "Support ranking failed")
    return {"stl": rel(source), "ranking": result.stdout.strip()}


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        print(json.dumps(orca_status()))
    else:
        server.run(transport="stdio")
