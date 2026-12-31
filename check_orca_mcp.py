"""Exercise the built-in Orca tools on a temporary spacer. No uploads or printer operations."""
import asyncio
import json
import os
from pathlib import Path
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
        # Orca 2.5 requires an extruder reset for its generic relative extrusion defaults.
        # This disposable settings file is only for the CLI smoke test.
        profile = folder / "diagnostic.json"
        profile.write_text(json.dumps({"type": "machine", "name": "Diagnostic only", "from": "User",
                                       "version": "2.0.0.0", "layer_change_gcode": "G92 E0"}))
        result = await call_mcp("orca__slice_model", {"model_path": model,
                                "settings": [str(profile.relative_to(ROOT))],
                                "output_dir": str((folder / "slice").relative_to(ROOT))}, job_id=folder.name)
        gcode = next(ROOT / name for name in result["files"] if name.endswith(".gcode"))
        assert gcode.is_relative_to(folder) and b"G1 " in gcode.read_bytes()
        print(f"Local slice passed. {gcode.name} contains movement commands ({gcode.stat().st_size} bytes).")


if __name__ == "__main__":
    asyncio.run(main())
