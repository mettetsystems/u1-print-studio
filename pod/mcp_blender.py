"""Headless Blender MCP for the disconnected pod."""
import json
import shutil
import subprocess
import sys
from uuid import uuid4

from mcp.server.fastmcp import FastMCP

from mcp_runtime import ROOT, outputs, rel, safe_path

server = FastMCP("blender")


def blender_bin():
    path = shutil.which("blender")
    if not path:
        raise RuntimeError("Blender is not installed in this pod")
    return path


def run_blender(script_text, blend=None):
    folder = outputs() / "blender" / uuid4().hex
    folder.mkdir(parents=True)
    script = folder / "script.py"
    script.write_text(script_text, encoding="utf-8")
    cmd = [blender_bin(), "--background"]
    if blend:
        cmd.append(str(blend))
    cmd += ["--python", str(script)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    log = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
    (folder / "run.log").write_text(log, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(log[-2000:] or "Blender failed")
    return folder, log


@server.tool()
def blender_status() -> dict:
    """Report whether headless Blender is available."""
    path = shutil.which("blender")
    version = None
    if path:
        version = subprocess.run([path, "--version"], capture_output=True, text=True).stdout.splitlines()[:1]
        version = version[0] if version else path
    return {"available": bool(path), "binary": path, "version": version}


@server.tool()
def run_script(script: str, blend_path: str = "") -> dict:
    """Run a reviewed Blender Python script in the background. Optionally open a .blend file first."""
    blend = safe_path(blend_path, suffixes={".blend"}) if blend_path else None
    folder, log = run_blender(script, blend)
    files = sorted(rel(p) for p in folder.rglob("*") if p.is_file())
    return {"folder": rel(folder), "files": files, "log": log[-4000:]}


@server.tool()
def import_stl(stl_path: str, blend_path: str = "outputs/blender/imported.blend") -> dict:
    """Import an existing STL into a new Blender scene so it can be edited."""
    source = safe_path(stl_path, suffixes={".stl"})
    dest = safe_path(blend_path, write=True, suffixes={".blend"})
    if "outputs" not in dest.relative_to(ROOT).parts:
        raise ValueError("Save imported Blender files under outputs/")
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
    if not dest.is_file():
        raise RuntimeError(log[-2000:] or "STL import failed")
    return {"stl": rel(source), "blend": rel(dest), "log_folder": rel(folder)}


@server.tool()
def export_stl(blend_path: str, stl_path: str = "outputs/blender/export.stl") -> dict:
    """Export visible mesh objects from a .blend file to STL in millimeters."""
    blend = safe_path(blend_path, suffixes={".blend"})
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
bpy.ops.export_mesh.stl(filepath={str(dest)!r}, use_selection=True, global_scale=1.0)
"""
    folder, log = run_blender(script, blend)
    if not dest.is_file():
        raise RuntimeError(log[-2000:] or "STL export failed")
    return {"blend": rel(blend), "stl": rel(dest), "log_folder": rel(folder)}


@server.tool()
def scene_info(blend_path: str) -> dict:
    """Summarize objects in a Blender scene."""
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
    if sys.argv[1:] == ["--test"]:
        print(json.dumps(blender_status()))
    else:
        server.run(transport="stdio")
