"""Local project tools that already ship with U1 Print Studio."""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from mcp_runtime import ROOT, outputs, rel, safe_path

CAD_PYTHON = Path(sys.executable)
server = FastMCP("u1-workspace")


def _run(args, cwd=None):
    result = subprocess.run(args, cwd=cwd or ROOT, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or "command failed")[-2000:])
    return (result.stdout or "").strip()


@server.tool()
def list_files(folder: str = ".") -> dict:
    """List files under a project-relative folder."""
    path = safe_path(folder)
    if not path.is_dir():
        raise ValueError("Expected a folder")
    names = sorted(rel(p) for p in path.iterdir())
    return {"folder": rel(path), "entries": names[:400]}


@server.tool()
def read_file(path: str, max_bytes: int = 120000) -> dict:
    """Read a local text file from the project."""
    target = safe_path(path)
    data = target.read_bytes()
    if b"\0" in data[:4096]:
        raise ValueError("Refusing to treat a binary file as text")
    text = data[:max_bytes].decode("utf-8", "replace")
    return {"path": rel(target), "truncated": len(data) > max_bytes, "text": text}


@server.tool()
def write_file(path: str, text: str) -> dict:
    """Write a new UTF-8 text file under the project. Existing files are replaced only under outputs/."""
    target = safe_path(path, write=True)
    if target.exists() and "outputs" not in target.relative_to(ROOT).parts:
        raise ValueError("Refusing to overwrite a source file outside outputs/")
    target.write_text(text, encoding="utf-8")
    return {"path": rel(target), "bytes": target.stat().st_size}


@server.tool()
def run_cadquery(script_path: str) -> dict:
    """Run a reviewed CadQuery script with the installed CAD Python."""
    script = safe_path(script_path, suffixes={".py"})
    before = {p.name for p in outputs().iterdir()} if outputs().exists() else set()
    log = _run([str(CAD_PYTHON), str(script)])
    created = sorted(rel(p) for p in outputs().rglob("*") if p.is_file() and p.name not in before)
    return {"script": rel(script), "log": log[-4000:], "outputs": created[-40:]}


@server.tool()
def inspect_stl(path: str) -> dict:
    """Read an existing STL and report dimensions, bounds, watertight status and volume."""
    source = safe_path(path, suffixes={".stl"})
    sys.path.insert(0, str(ROOT))
    from inspect_stl import inspect_file
    report = inspect_file(source)
    report["path"] = rel(source)
    return report


@server.tool()
def adjust_stl(path: str, out: str = "outputs/adjusted.stl", scale: float = 1.0,
               rotate_x: float = 0, rotate_y: float = 0, rotate_z: float = 0,
               translate_x: float = 0, translate_y: float = 0, translate_z: float = 0,
               sit_on_bed: bool = False) -> dict:
    """Scale, rotate or move an existing STL. Writes a new file and leaves the original unchanged."""
    source = safe_path(path, suffixes={".stl"})
    dest = safe_path(out, write=True, suffixes={".stl"})
    if "outputs" not in dest.relative_to(ROOT).parts:
        raise ValueError("Write adjusted STLs under outputs/")
    sys.path.insert(0, str(ROOT))
    from inspect_stl import adjust_file
    report = adjust_file(
        source, dest, scale=scale,
        rotate_deg=(rotate_x, rotate_y, rotate_z),
        translate=(translate_x, translate_y, translate_z),
        sit_on_bed=sit_on_bed,
    )
    report["source"] = rel(source)
    report["path"] = rel(dest)
    return report


@server.tool()
def boolean_stl(left: str, right: str, operation: str, out: str = "outputs/boolean.stl") -> dict:
    """Union, subtract or intersect two closed STL solids. Writes a new file."""
    a = safe_path(left, suffixes={".stl"})
    b = safe_path(right, suffixes={".stl"})
    dest = safe_path(out, write=True, suffixes={".stl"})
    if "outputs" not in dest.relative_to(ROOT).parts:
        raise ValueError("Write Boolean results under outputs/")
    sys.path.insert(0, str(ROOT))
    from inspect_stl import boolean_files
    report = boolean_files(a, b, operation, dest)
    report["source"] = [rel(a), rel(b)]
    report["path"] = rel(dest)
    return report


@server.tool()
def split_joint(stl: str, kind: str, x: float, y: float, z: float,
                clearance: float = 0.25, out: str = "outputs/joint") -> dict:
    """Split a closed STL with a snap, pivot or ball connector. Coordinates are millimeters."""
    source = safe_path(stl, suffixes={".stl"})
    dest = safe_path(out, write=True)
    if dest.exists():
        raise ValueError("Choose a new output directory")
    _run([str(CAD_PYTHON), str(ROOT / "joints.py"), str(source), kind,
          str(x), str(y), str(z), "--clearance", str(clearance), "--out", str(dest)])
    return {"out": rel(dest), "parts": sorted(rel(p) for p in dest.glob("*.stl"))}


@server.tool()
def rank_supports(stl: str) -> dict:
    """Rank six axis-aligned print orientations for one STL."""
    source = safe_path(stl, suffixes={".stl"})
    text = _run([str(CAD_PYTHON), str(ROOT / "supports.py"), str(source)])
    return {"stl": rel(source), "ranking": text}


@server.tool()
def inspect_gcode(path: str) -> dict:
    """Inspect plain text G-code without executing it."""
    source = safe_path(path, suffixes={".gcode", ".gco", ".nc"})
    sys.path.insert(0, str(ROOT))
    from inspect_gcode import inspect_file
    return inspect_file(source)


@server.tool()
def compare_strength(csv_path: str, minimum_newtons: float) -> dict:
    """Rank measured print profiles from CSV columns profile,grams,newtons."""
    source = safe_path(csv_path, suffixes={".csv"})
    sys.path.insert(0, str(ROOT))
    from compare import rank
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {"minimum_newtons": minimum_newtons, "ranking": rank(rows, minimum_newtons)}


@server.tool()
def inventory() -> dict:
    """Report installed local binaries and project folders."""
    tools = {}
    for name in ("blender", "freecadcmd", "FreeCADCmd", "orca-slicer", "llama-server"):
        found = subprocess.run(["bash", "-lc", f"command -v {name}"], capture_output=True, text=True)
        tools[name] = found.stdout.strip() or None
    return {
        "root": str(ROOT),
        "tools": tools,
        "inputs": (ROOT / "inputs").is_dir(),
        "outputs": (ROOT / "outputs").is_dir(),
        "stl_inputs": sorted(rel(p) for p in (ROOT / "inputs").glob("*.stl")) if (ROOT / "inputs").is_dir() else [],
        "cad_python": str(CAD_PYTHON),
        "offline": os.environ.get("U1_OFFLINE", "1") == "1",
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["--test"]:
        listing = list_files(".")
        assert "entries" in listing
        import tempfile
        import trimesh
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "cube.stl"
            trimesh.creation.box(extents=[10, 20, 30]).export(str(sample))
            sys.path.insert(0, str(ROOT))
            from inspect_stl import inspect_file, adjust_file
            report = inspect_file(sample)
            assert report["dimensions_mm"] == [10.0, 20.0, 30.0]
            out = Path(tmp) / "scaled.stl"
            scaled = adjust_file(sample, out, scale=2)
            assert scaled["dimensions_mm"] == [20.0, 40.0, 60.0]
        print(json.dumps({"ok": True, "root": str(ROOT)}))
    else:
        server.run(transport="stdio")
