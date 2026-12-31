"""End-to-end test for the CPU studio's built-in FreeCAD stdio tools."""
import asyncio
import math
import os
from pathlib import Path
import sys
from uuid import uuid4
from zipfile import ZipFile

import cadquery as cq
import trimesh

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "pod"))
from agent import call_mcp


async def main():
    # Exercise the bundled headless adapter even when a GUI add-on override is set.
    os.environ["U1_CAD_ONLY"] = "1"
    os.environ.pop("U1_FREECAD_MCP", None)
    job = "freecad-test-" + uuid4().hex[:12]
    folder = ROOT / "outputs" / job
    folder.mkdir(parents=True)

    async def call(name, **args):
        return await call_mcp("freecad__" + name, args, job_id=job)

    status = await call("freecad_status")
    if not status["available"]:
        raise SystemExit("Run make setup-freecad or install FreeCADCmd on PATH.")
    print("FreeCAD MCP runtime", status["binary"], flush=True)
    doc = folder / "spacer.FCStd"
    stl = folder / "spacer.stl"
    # Use document features so the hole diameter and stock remain editable.
    result = await call("run_script", script=f"""
import FreeCAD as App, Part, Mesh
doc = App.newDocument("Spacer")
outer = doc.addObject("Part::Cylinder", "Stock")
outer.Radius, outer.Height = 12, 4
bore = doc.addObject("Part::Cylinder", "Bore")
bore.Radius, bore.Height = 3, 4
spacer = doc.addObject("Part::Cut", "Spacer")
spacer.Base, spacer.Tool = outer, bore
doc.recompute()
assert spacer.Shape.isValid()
doc.saveAs({str(doc)!r})
Mesh.export([spacer], {str(stl)!r})
print("Runtime version", ".".join(App.Version()[:3]))
""")
    assert doc.is_file() and stl.is_file(), result["log"]
    with ZipFile(doc) as archive:
        assert b"Part::Cut" in archive.read("Document.xml")
    mesh = trimesh.load(stl)
    assert mesh.is_volume and abs(mesh.volume - 540 * math.pi) < 10, mesh.volume
    step = await call("export_step", fcstd_path=str(doc.relative_to(ROOT)), step_path="outputs/spacer.step")
    solid = cq.importers.importStep(str(ROOT / step["step"])).val()
    bounds = solid.BoundingBox()
    assert solid.isValid() and len(solid.Solids()) == 1
    assert abs(solid.Volume() - 540 * math.pi) < .01, solid.Volume()
    assert all(abs(actual - expected) < .01 for actual, expected in
               zip((bounds.xlen, bounds.ylen, bounds.zlen), (24, 24, 4)))
    imported = await call("import_stl", stl_path=str(stl.relative_to(ROOT)), fcstd_path="outputs/mesh.FCStd")
    with ZipFile(ROOT / imported["fcstd"]) as archive:
        assert b"Mesh::Feature" in archive.read("Document.xml")
    print(f"Verified editable spacer, watertight STL, STEP volume {solid.Volume():.3f} mm³ and STL import.")
    print(folder)


if __name__ == "__main__":
    asyncio.run(main())
