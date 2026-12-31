"""Headless FreeCAD MCP for the CPU studio and disconnected pod."""
# Role: stdio MCP server "freecad" that runs FreeCAD's console interpreter.
# Invoked by pod/agent.py from pod/mcp.json. Containerfile installs Debian
# freecad and runs `python pod/mcp_freecad.py --test` at image build.
# Each run writes outputs()/freecad/<uuid>/ with script.py and run.log.
# Path checks use mcp_runtime.safe_path. Embedded FreeCAD scripts are string
# literals; notes stay outside those strings. Tool docstrings are sent to the
# model; leave them unchanged.
# This is not the desktop uvx freecad-mcp Codex registration, which talks to a
# running FreeCAD GUI add-on.

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

from mcp_runtime import ROOT, outputs, rel, safe_path

server = FastMCP("freecad")


LOCAL = ROOT / "vendor/freecad/usr"


def freecad_bin():
    """Prefer the project console. Native installs also work in the pod."""
    for name in ("freecadcmd", "FreeCADCmd"):
        binary = LOCAL / "bin" / name
        if binary.is_file() and os.access(binary, os.X_OK):
            return str(binary)
    for name in ("freecadcmd", "FreeCADCmd", "freecad", "FreeCAD"):
        path = shutil.which(name)
        if path:
            return path
    raise RuntimeError("FreeCAD is unavailable. Run make setup-freecad.")


def console(script):
    binary = freecad_bin()
    env = os.environ.copy()
    command = [binary]
    if Path(binary).parent == LOCAL / "bin":
        env.update(PYTHONHOME=str(LOCAL), LD_LIBRARY_PATH=str(LOCAL / "lib"),
                   PYTHONNOUSERSITE="1", QT_QPA_PLATFORM="offscreen")
    elif Path(binary).name.lower() == "freecad":
        command.append("-c")
    return subprocess.run([*command, str(script)], env=env, stdin=subprocess.DEVNULL,
                          timeout=int(os.getenv("U1_CAD_TIMEOUT", "300")), capture_output=True,
                          text=True, errors="replace")


def run_freecad(script_text):
    """Write script_text and run it with the FreeCAD console binary.

    Inputs: script_text (FreeCAD Python source).
    Output: (folder Path, combined stdout/stderr log).
    Side effects: mkdir outputs()/freecad/<uuid>, write script.py and run.log,
    subprocess freecad_bin script. Non-zero exit raises RuntimeError.
    """
    folder = outputs() / "freecad" / uuid4().hex
    folder.mkdir(parents=True)
    script = folder / "script.py"
    # UTF-8 source from the calling tool or from run_script.
    script.write_text(script_text, encoding="utf-8")
    # Some FreeCAD builds log Python exceptions but exit successfully.
    # Confirm the script completed, independently of the process exit code.
    runner = folder / "execute.py"
    marker = folder / "completed"
    runner.write_text(
        f"import runpy, pathlib\nrunpy.run_path({str(script)!r}, run_name='__main__')\n"
        f"pathlib.Path({str(marker)!r}).touch()\n", encoding="utf-8")
    result = console(runner)
    log = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
    (folder / "run.log").write_text(log, encoding="utf-8")
    # Non-zero exit raises RuntimeError with the last 2000 log characters.
    if result.returncode or not marker.exists():
        raise RuntimeError(log[-2000:] or "FreeCAD failed")
    marker.unlink()
    return folder, log


# available True/False without raising when FreeCAD is absent.
@server.tool()
def freecad_status() -> dict:
    """Report whether console FreeCAD is available."""
    try:
        path = freecad_bin()
    except RuntimeError:
        return {"available": False, "binary": None}
    return {"available": True, "binary": path}


# Run caller-supplied FreeCAD Python. Also lists up to 10 *.FCStd files sitting
# directly in outputs() (not recursive).
@server.tool()
def run_script(script: str) -> dict:
    """Run a reviewed FreeCAD Python script with the console interpreter."""
    # run_script: script is FreeCAD Python supplied by the caller. The return
    # lists the run folder, files there, up to 10 *.FCStd files sitting directly
    # in outputs() (not recursive), and the last 4000 log characters.
    folder, log = run_freecad(script)
    files = sorted(rel(p) for p in folder.rglob("*") if p.is_file())
    extra = sorted(rel(p) for p in (outputs()).glob("*.FCStd"))
    return {"folder": rel(folder), "files": files, "fcstd": extra[-10:], "log": log[-4000:]}


# Mesh.insert the STL into a new document and saveAs dest. suffixes use .fcstd;
# safe_path compares suffix.lower(), so .FCStd is accepted.
@server.tool()
def import_stl(stl_path: str, fcstd_path: str = "outputs/freecad/imported.FCStd") -> dict:
    """Import an existing STL as a mesh object in a new FreeCAD document."""
    # import_stl: stl_path must exist. fcstd_path defaults to
    # outputs/freecad/imported.FCStd. suffixes use .fcstd; safe_path compares
    # suffix.lower(), so .FCStd is accepted.
    source = safe_path(stl_path, suffixes={".stl"})
    dest = safe_path(fcstd_path, write=True, suffixes={".fcstd"})
    # Embedded FreeCAD script: new document, Mesh.insert the STL, saveAs dest.
    # Notes stay outside the string literal.
    script = f"""
import FreeCAD, Mesh
doc = FreeCAD.newDocument('imported')
Mesh.insert({str(source)!r}, doc.Name)
doc.saveAs({str(dest)!r})
"""
    folder, log = run_freecad(script)
    # dest must exist after the run or the import is treated as failed.
    if not dest.is_file():
        raise RuntimeError(log[-2000:] or "STL import failed")
    return {"stl": rel(source), "fcstd": rel(dest), "log_folder": rel(folder)}


# Export final solids only. Intermediate features would fill holes or duplicate stock.
@server.tool()
def export_step(fcstd_path: str, step_path: str = "outputs/freecad/export.step") -> dict:
    """Export solids from an FCStd document to STEP."""
    # export_step: fcstd_path must exist. step_path defaults to
    # outputs/freecad/export.step and may also use the .stp suffix.
    source = safe_path(fcstd_path, suffixes={".fcstd"})
    # Both STEP suffixes are accepted on the write path.
    dest = safe_path(step_path, write=True, suffixes={".step", ".stp"})
    # A parametric Cut owns its operands. Only export the resulting shape.
    script = f"""
import FreeCAD, Part
doc = FreeCAD.openDocument({str(source)!r})
doc.recompute()
def solids(objects):
    for obj in objects:
        if hasattr(obj, 'Shape') and obj.Shape.Solids:
            yield obj
        elif hasattr(obj, 'Group'):
            yield from solids(obj.Group)
shapes = list(solids(doc.RootObjects))
if not shapes:
    raise ValueError('No solids found. A mesh alone cannot be exported as STEP.')
Part.export(shapes, {str(dest)!r})
"""
    folder, log = run_freecad(script)
    if not dest.is_file():
        raise RuntimeError(log[-2000:] or "STEP export failed")
    return {"fcstd": rel(source), "step": rel(dest), "log_folder": rel(folder)}


if __name__ == "__main__":
    # --test prints freecad_status JSON and does not start stdio MCP.
    if sys.argv[1:] == ["--test"]:
        print(json.dumps(freecad_status()))
    else:
        server.run(transport="stdio")
