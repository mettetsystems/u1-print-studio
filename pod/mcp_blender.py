"""Headless Blender MCP for the disconnected pod."""
# Role: stdio MCP server "blender" that runs Blender in --background.
# Invoked by pod/agent.py from pod/mcp.json. Containerfile installs Debian
# blender and runs `python pod/mcp_blender.py --test` at image build.
# Each run writes a unique folder under outputs()/blender/<uuid>/ with
# script.py and run.log. Path checks use mcp_runtime.safe_path.
# Embedded Blender scripts are string literals; notes stay outside those strings.
# Tool docstrings are sent to the model; leave them unchanged.
# This is not the desktop `make setup-blender` bpy module and not the uvx
# mcp-for-blender Codex registration.

import json
import shutil
import os
import subprocess
import sys
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

from mcp_runtime import ROOT, outputs, rel, safe_path

BPY = ROOT / "vendor/roxy-blender"


def use_bpy():
    return not shutil.which("blender") and (BPY / "bpy").is_dir()

server = FastMCP("blender")


def blender_bin():
    """Return the blender executable on PATH.

    Inputs: none.
    Output: path string.
    Side effects: none. Raises RuntimeError if blender is missing.
    """
    path = shutil.which("blender")
    # Missing blender raises RuntimeError so tools fail closed rather than guessing.
    if not path:
        raise RuntimeError("Blender is not installed in this pod")
    return path


def run_blender(script_text, blend=None):
    """Write script_text and run headless Blender, optionally opening a .blend first.

    Inputs: script_text (Python source for Blender), optional blend Path.
    Output: (folder Path, combined stdout/stderr log).
    Side effects: mkdir outputs()/blender/<uuid>, write script.py and run.log,
    subprocess blender --background [blend] --python script. Non-zero exit
    raises RuntimeError with the last 2000 log characters.
    """
    folder = outputs() / "blender" / uuid4().hex
    folder.mkdir(parents=True)
    script = folder / "script.py"
    # UTF-8 source. Embedded tool scripts are built by the tools below.
    script.write_text(script_text, encoding="utf-8")
    env = os.environ.copy()
    if use_bpy():
        env.update(PYTHONPATH=str(BPY), BLENDER_USER_RESOURCES=str(ROOT / "vendor/roxy-config"))
        runner = "import bpy,runpy,sys; "
        if blend:
            runner += "bpy.ops.wm.open_mainfile(filepath=sys.argv[2], use_scripts=False); "
        cmd = [sys.executable, "-c", runner + "runpy.run_path(sys.argv[1], run_name='__main__')", str(script)]
        if blend:
            cmd.append(str(blend))
    else:
        cmd = [blender_bin(), "--background", "--disable-autoexec"]
        if blend:
            cmd.append(str(blend))
        cmd += ["--python-exit-code", "1", "--python", str(script)]
    result = subprocess.run(cmd, env=env, timeout=int(os.getenv("U1_CAD_TIMEOUT", "300")), capture_output=True, text=True)
    log = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
    (folder / "run.log").write_text(log, encoding="utf-8")
    # Non-zero exit raises RuntimeError with the last 2000 log characters.
    if result.returncode:
        raise RuntimeError(log[-2000:] or "Blender failed")
    return folder, log


# Availability plus the first line of blender --version.
@server.tool()
def blender_status() -> dict:
    """Report whether headless Blender is available."""
    if use_bpy():
        return {"available": True, "binary": None, "runtime": "bpy"}
    # blender_status does not raise when blender is missing; available is False.
    path = shutil.which("blender")
    version = None
    if path:
        version = subprocess.run([path, "--version"], timeout=int(os.getenv("U1_CAD_TIMEOUT", "300")), capture_output=True, text=True).stdout.splitlines()[:1]
        version = version[0] if version else path
    return {"available": bool(path), "binary": path, "version": version}


# Run caller-supplied Blender Python. Optional blend_path is opened first.
# Returns the run folder, files created there, and the last 4000 log chars.
@server.tool()
def run_script(script: str, blend_path: str = "") -> dict:
    """Run a reviewed Blender Python script in the background. Optionally open a .blend file first."""
    # run_script: script is Blender Python source supplied by the caller.
    # blend_path is optional; when set it must be an existing .blend inside ROOT.
    blend = safe_path(blend_path, suffixes={".blend"}) if blend_path else None
    folder, log = run_blender(script, blend)
    files = sorted(rel(p) for p in folder.rglob("*") if p.is_file())
    return {"folder": rel(folder), "files": files, "log": log[-4000:]}


# Import STL into an empty factory scene and save a .blend under outputs/.
# Tries bpy.ops.wm.stl_import, then the older import_mesh.stl operator.
@server.tool()
def import_stl(stl_path: str, blend_path: str = "outputs/blender/imported.blend") -> dict:
    """Import an existing STL into a new Blender scene so it can be edited."""
    # import_stl: stl_path must be an existing STL. blend_path defaults to
    # outputs/blender/imported.blend and must be a .blend write path.
    source = safe_path(stl_path, suffixes={".stl"})
    dest = safe_path(blend_path, write=True, suffixes={".blend"})
    # Imported .blend files must be saved under outputs/.
    if "outputs" not in dest.relative_to(ROOT).parts:
        raise ValueError("Save imported Blender files under outputs/")
    # The embedded Blender script is a string literal; notes stay outside it.
    # It resets to an empty factory scene, tries wm.stl_import, then the older
    # import_mesh.stl operator, and saves dest.
    script = f"""
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
path = {str(source)!r}
try:
    bpy.ops.wm.stl_import(filepath=path)
except Exception:
    bpy.ops.import_mesh.stl(filepath=path)
bpy.ops.wm.save_as_mainfile(filepath={str(dest)!r})
"""
    folder, log = run_blender(script)
    # A zero exit is not enough; dest must exist or the import is treated as failed.
    if not dest.is_file():
        raise RuntimeError(log[-2000:] or "STL import failed")
    return {"stl": rel(source), "blend": rel(dest), "log_folder": rel(folder)}


# Export selected mesh objects with global_scale 1.0 (millimeter assumption).
# Opens the .blend via run_blender's blend argument.
@server.tool()
def export_stl(blend_path: str, stl_path: str = "outputs/blender/export.stl") -> dict:
    """Export visible mesh objects from a .blend file to STL in millimeters."""
    # export_stl: blend_path must exist. stl_path defaults to outputs/blender/export.stl.
    blend = safe_path(blend_path, suffixes={".blend"})
    # The STL write path is created by Blender; safe_path mkdir's the parent.
    dest = safe_path(stl_path, write=True, suffixes={".stl"})
    script = f"""
import bpy
bpy.ops.object.select_all(action='DESELECT')
meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
for obj in meshes:
    obj.select_set(True)
if not meshes:
    raise SystemExit('No mesh objects')
bpy.context.view_layer.objects.active = meshes[0]
if hasattr(bpy.ops.wm, "stl_export"):
    bpy.ops.wm.stl_export(filepath={str(dest)!r}, export_selected_objects=True, global_scale=1.0)
else:
    bpy.ops.export_mesh.stl(filepath={str(dest)!r}, use_selection=True, global_scale=1.0)
"""
    # The .blend is opened via run_blender's blend argument before the export script.
    folder, log = run_blender(script, blend)
    if not dest.is_file():
        raise RuntimeError(log[-2000:] or "STL export failed")
    return {"blend": rel(blend), "stl": rel(dest), "log_folder": rel(folder)}


# Dump object name, type, location, and dimensions to a shared JSON marker
# under outputs()/blender/scene_info.json, then read it back.
@server.tool()
def scene_info(blend_path: str) -> dict:
    """Summarize objects in a Blender scene."""
    # scene_info: blend_path must be an existing .blend.
    blend = safe_path(blend_path, suffixes={".blend"})
    marker = outputs() / "blender" / "scene_info.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    script = f"""
import bpy, json
rows = []
for obj in bpy.context.scene.objects:
    rows.append({{
        'name': obj.name,
        'type': obj.type,
        'location': list(obj.location),
        'dimensions': list(obj.dimensions),
    }})
open({str(marker)!r}, 'w').write(json.dumps(rows))
"""
    run_blender(script, blend)
    return {"blend": rel(blend), "objects": json.loads(marker.read_text(encoding="utf-8"))}


if __name__ == "__main__":
    # --test prints blender_status JSON and does not start stdio MCP.
    if sys.argv[1:] == ["--test"]:
        print(json.dumps(blender_status()))
    else:
        server.run(transport="stdio")
