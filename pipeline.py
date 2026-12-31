"""Photo to slicer input. No printer or network printing interface.

Role
----
This is the original TripoSR photo-to-STL CLI and the shared mesh export
helper. generate() reconstructs one inputs/ photo; export() scales a mesh
to a longest-axis millimetre size, writes preview.stl and report.json.

How it is started
-----------------
CLI: `.venv/bin/python pipeline.py object.jpg --mm 100 --resolution 256`
Test: `make test-gpu` runs `pipeline.py --test` (STL round-trip, no
inference). MCP: `pipeline.py --mcp` registers generate() as a stdio tool.
studio.py imports ROOT, generate and source for the desktop GPU studio.
pod/mcp_photo.py imports generate as the photo reconstruction MCP tool.

How it connects
---------------
mini_pipeline.py imports ROOT, export and source. TripoSR itself is
vendor/TripoSR/run.py. supports.orientations() fills support_candidates
in the report. CUDA_HOME (or a default toolkit path) is prepended to
LD_LIBRARY_PATH so torchmcubes can find CUDA libraries.
"""
import argparse
import json
import subprocess
from stage_runtime import run_stage
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent


def source(name):
    """Resolve a bare filename under inputs/ to an existing photo.

    Inputs: name (str). Must be a single path component, not a symlink.
    Outputs: Path to inputs/<name>.
    Side effects: none. Raises ValueError if the name is unsafe, the
    suffix is not png/jpg/jpeg, or the file is missing.
    """
    p = ROOT / "inputs" / name
    if (not name or Path(name).name != name or p.is_symlink()
            or p.suffix.lower() not in {".png", ".jpg", ".jpeg"}
            or not p.is_file()):
        raise ValueError("Use a PNG or JPEG filename from inputs/")
    return p


def export(mesh, size, folder):
    """Scale a mesh to size mm on the longest axis and write STL + report.

    Inputs: mesh (trimesh); size (mm, longest bounding-box axis); folder
    (output directory that already exists).
    Outputs: report dict written to folder/report.json. STL is
    folder/preview.stl.
    Side effects: mutates mesh in place (process, normals, scale,
    translation); writes preview.stl and report.json; reloads the STL
    for the inspection fields.
    Units: size and dimensions_mm are millimetres. STL coordinates are
    treated as millimetres by the slicer.
    """
    import numpy as np
    import trimesh
    if mesh.is_empty or not np.isfinite(mesh.vertices).all() or min(mesh.extents) <= 0:
        raise ValueError("Invalid or flat mesh")
    mesh.process(validate=True)
    mesh.fix_normals(multibody=True)
    # Uniform scale from the current longest axis, then sit the mesh on
    # the origin so the slicer sees a part resting at Z=0.
    mesh.apply_scale(size / max(mesh.extents))
    mesh.apply_translation(-mesh.bounds[0])
    path = folder / "preview.stl"
    mesh.export(str(path))
    check = trimesh.load(str(path), force="mesh")
    from supports import orientations
    report = dict(file=str(path), dimensions_mm=check.extents.round(3).tolist(),
                  support_candidates=orientations(check.triangles),
                  triangles=len(check.faces), watertight=bool(check.is_watertight),
                  consistent_winding=bool(check.is_winding_consistent),
                  components=int(check.body_count),
                  review="Inspect scale, orientation, walls, islands and supports in slicer.")
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    return report


def generate(filename: str, longest_mm: float = 100, resolution: int = 256) -> dict:
    """Generate a preview STL from one filename in inputs/. Size sets longest axis in mm."""
    # Inputs: filename under inputs/; longest_mm in (0, 1000]; resolution
    # one of 128, 256, 384, 512 (TripoSR marching-cubes grid).
    # Outputs: export() report dict. Job files land in outputs/<uuid>/.
    # Side effects: mkdir the job folder; runs vendor/TripoSR/run.py;
    # writes run.log, the TripoSR mesh, preview.stl and report.json.
    # Units: longest_mm is millimetres. resolution is voxels along a side.
    if not 0 < longest_mm <= 1000 or resolution not in (128, 256, 384, 512):
        raise ValueError("Use 0 < size <= 1000 mm and resolution 128/256/384/512")
    photo = source(filename)
    folder = ROOT / "outputs" / uuid4().hex
    folder.mkdir(parents=True)
    env = os.environ.copy()
    cuda_home = os.environ.get("CUDA_HOME") or str(Path.home() / "MobyAI-NVMe/runtimes/cuda-13.4.3")
    if (Path(cuda_home) / "lib").is_dir():
        env["LD_LIBRARY_PATH"] = str(Path(cuda_home) / "lib") + ":" + env.get("LD_LIBRARY_PATH", "")
    with (folder / "run.log").open("w") as log:
        result = run_stage("recon", [
            sys.executable, "run.py", str(photo), "--device", "cuda:0",
            "--pretrained-model-name-or-path", str(ROOT / "models/TripoSR"),
            "--mc-resolution", str(resolution), "--output-dir", str(folder)
        ], cwd=ROOT / "vendor/TripoSR", stdout=log, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f"Generation failed. See {folder / 'run.log'}")
    import trimesh
    return export(trimesh.load(str(folder / "0/mesh.obj"), force="mesh"), longest_mm, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("photo", nargs="?")
    parser.add_argument("--mm", type=float, default=100)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--mcp", action="store_true")
    args = parser.parse_args()
    if args.mcp:
        from mcp.server.fastmcp import FastMCP
        server = FastMCP("U1 photo")
        server.tool()(generate)
        server.run(transport="stdio")
    elif args.test:
        import trimesh
        with tempfile.TemporaryDirectory() as tmp:
            r = export(trimesh.creation.box(extents=[1, 2, 3]), 60, Path(tmp))
            assert r["watertight"] and r["dimensions_mm"] == [20, 40, 60]
            print("STL round-trip passed")
    elif args.photo:
        print(json.dumps(generate(args.photo, args.mm, args.resolution), indent=2))
    else:
        parser.print_help()
