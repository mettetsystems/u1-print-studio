"""Exercise the built-in Orca tools on a temporary spacer. No uploads or printer operations."""
import asyncio
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import trimesh
import cad_tools

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "pod"))
from agent import call_mcp


async def main():
    os.environ["U1_CAD_ONLY"] = "1"
    status = await call_mcp("orca__orca_status", {})
    print("Orca MCP", status, flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as tmp:
        folder = Path(tmp)
        cad_tools.OUTPUT = folder
        part = cad_tools.make_spacer(24, 6, 4)["parts"]["spacer"]
        source = Path(part["stl"])
        mesh = trimesh.load(source)
        assert mesh.is_volume and abs(mesh.volume - 1696.46) < 2
        assert Path(part["step"]).stat().st_size > 0
        print("CAD spacer passed", mesh.extents, flush=True)
        model = str(source.relative_to(ROOT))
        rank = await call_mcp("orca__rank_supports", {"stl": model})
        assert "rotation" in rank["ranking"], rank
        print("Support ranking passed", flush=True)
        if not status["available"]:
            raise SystemExit("Slicing unavailable. Set ORCA_BIN to the local slicer executable.")
        # Round-trip two independent parts through the same packer as the studio.
        parts = folder / "print-parts"
        parts.mkdir()
        for i in range(2):
            (parts / f"spacer-{i}.stl").write_bytes(source.read_bytes())
        subprocess.run(["make", "plates", f"PARTS={parts}"], cwd=ROOT, check=True)
        plate, = parts.glob("plates-*/*.stl")
        layout = json.loads((plate.parent / "layout.json").read_text())
        assert len(layout[0]["parts"]) == 2
        for item in layout[0]["parts"]:
            balance = item["stability"]
            assert not balance["warnings"] and balance["margin_mm"] > 11
            assert abs(balance["center_mm"][2] - 2) < .01
        packed = trimesh.load(plate)
        assert len(packed.split()) == 2 and abs(packed.volume - 2 * mesh.volume) < 1
        model = str(plate.relative_to(ROOT))
        # Snapmaker Orca checks machine/process compatibility. Copy the bundled
        # preset trio into this disposable job so MCP stays within its file roots.
        profiles = ROOT / "vendor/orca/resources/profiles/Snapmaker"
        presets = [profiles / "machine/Snapmaker U1 (0.4 nozzle).json",
                   profiles / "process/0.20mm Standard @Snapmaker U1 (0.4 nozzle).json",
                   profiles / "filament/Generic PLA @U1 0.4 nozzle.json"]
        if all(p.is_file() for p in presets) and Path(status["binary"]).is_relative_to(ROOT / "vendor/orca"):
            machine, process, filament = [str(Path(shutil.copy(p, folder)).relative_to(ROOT)) for p in presets]
            settings, filaments = [machine, process], [filament]
        else:
            profile = folder / "diagnostic.json"
            profile.write_text(json.dumps({"type": "machine", "name": "Diagnostic only", "from": "User",
                                           "version": "2.0.0.0", "layer_change_gcode": "G92 E0"}))
            settings, filaments = [str(profile.relative_to(ROOT))], []
        for model in (model, str(plate.with_suffix(".3mf").relative_to(ROOT))):
            result = await call_mcp("orca__slice_model", {"model_path": model,
                                "settings": settings, "filaments": filaments,
                                "output_dir": str((folder / "slice").relative_to(ROOT))}, job_id=folder.name)
            gcode = next(ROOT / name for name in result["files"] if name.endswith(".gcode"))
            assert gcode.is_relative_to(folder) and b"G1 " in gcode.read_bytes()
            print(f"Local slice passed. {gcode.name} contains movement commands ({gcode.stat().st_size} bytes).")
            assert result["inspection"][str(gcode.relative_to(ROOT))]["extrusion_moves"] > 0



if __name__ == "__main__":
    asyncio.run(main())
