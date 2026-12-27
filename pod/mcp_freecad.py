"""Headless FreeCAD MCP for the disconnected pod."""
import json
import shutil
import subprocess
import sys
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

from mcp_runtime import outputs, rel, safe_path

server = FastMCP("freecad")


def freecad_bin():
    for name in ("freecadcmd", "FreeCADCmd", "freecad"):
        path = shutil.which(name)
        if path:
            return path
    raise RuntimeError("FreeCAD is not installed in this pod")


def run_freecad(script_text):
    folder = outputs() / "freecad" / uuid4().hex
    folder.mkdir(parents=True)
    script = folder / "script.py"
    script.write_text(script_text, encoding="utf-8")
    result = subprocess.run([freecad_bin(), str(script)], capture_output=True, text=True)
    log = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
    (folder / "run.log").write_text(log, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(log[-2000:] or "FreeCAD failed")
    return folder, log


@server.tool()
def freecad_status() -> dict:
    """Report whether console FreeCAD is available."""
    try:
        path = freecad_bin()
    except RuntimeError:
        return {"available": False, "binary": None}
    return {"available": True, "binary": path}


@server.tool()
def run_script(script: str) -> dict:
    """Run a reviewed FreeCAD Python script with the console interpreter."""
    folder, log = run_freecad(script)
    files = sorted(rel(p) for p in folder.rglob("*") if p.is_file())
    extra = sorted(rel(p) for p in (outputs()).glob("*.FCStd"))
    return {"folder": rel(folder), "files": files, "fcstd": extra[-10:], "log": log[-4000:]}


@server.tool()
def import_stl(stl_path: str, fcstd_path: str = "outputs/freecad/imported.FCStd") -> dict:
    """Import an existing STL as a mesh object in a new FreeCAD document."""
    source = safe_path(stl_path, suffixes={".stl"})
    dest = safe_path(fcstd_path, write=True, suffixes={".fcstd"})
    script = f"""
import FreeCAD, Mesh
doc = FreeCAD.newDocument('imported')
Mesh.insert({str(source)!r}, doc.Name)
doc.saveAs({str(dest)!r})
"""
    folder, log = run_freecad(script)
    if not dest.is_file():
        raise RuntimeError(log[-2000:] or "STL import failed")
    return {"stl": rel(source), "fcstd": rel(dest), "log_folder": rel(folder)}


@server.tool()
def export_step(fcstd_path: str, step_path: str = "outputs/freecad/export.step") -> dict:
    """Export solids from an FCStd document to STEP."""
    source = safe_path(fcstd_path, suffixes={".fcstd"})
    dest = safe_path(step_path, write=True, suffixes={".step", ".stp"})
    script = f"""
import FreeCAD, Import
doc = FreeCAD.openDocument({str(source)!r})
shapes = [obj for obj in doc.Objects if hasattr(obj, 'Shape')]
if not shapes:
    raise SystemExit('No shapes')
Import.export(shapes, {str(dest)!r})
"""
    folder, log = run_freecad(script)
    if not dest.is_file():
        raise RuntimeError(log[-2000:] or "STEP export failed")
    return {"fcstd": rel(source), "step": rel(dest), "log_folder": rel(folder)}


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        print(json.dumps(freecad_status()))
    else:
        server.run(transport="stdio")
