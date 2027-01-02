"""Local project tools that already ship with U1 Print Studio."""
# Role: stdio MCP server "u1-workspace" for file listing, text I/O, CadQuery
# scripts, STL inspect/adjust/boolean, joint helpers, support ranking, G-code
# inspection, strength comparison, and a local tool inventory.
# Invoked by pod/agent.py from pod/mcp.json as `python pod/mcp_workspace.py`.
# Containerfile runs `python pod/mcp_workspace.py --test` at image build.
# Path arguments go through mcp_runtime.safe_path. U1_JOB_ID, when set by
# agent.py, scopes outputs() and rewrites outputs/ writes into the project folder.
# CAD_PYTHON is sys.executable: in the pod that is the container Python that
# already has CadQuery; on a desktop CAD venv it would be that venv's python.
# Tool docstrings below are sent to the model; leave them unchanged.

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from mcp_runtime import ROOT, current_job_id, outputs, rel, safe_path

CAD_PYTHON = Path(sys.executable)
server = FastMCP("u1-workspace")


def _run(args, cwd=None):
    """Run a subprocess and return stripped stdout, or raise with the last 2000 chars of output.

    Inputs: args list, optional cwd (default ROOT).
    Output: stdout string.
    Side effects: waits for the child. Non-zero exit raises RuntimeError using
    stderr, else stdout, else "command failed".
    """
    # Default cwd is ROOT so helper scripts resolve project-relative files.
    # capture_output keeps child stdout/stderr out of the MCP stdio stream.
    result = subprocess.run(args, cwd=cwd or ROOT, timeout=int(os.getenv("U1_CAD_TIMEOUT", "300")), capture_output=True, text=True)
    # Non-zero exit raises RuntimeError using the last 2000 characters of stderr,
    # else stdout, else the fallback "command failed".
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or "command failed")[-2000:])
    return (result.stdout or "").strip()


# List one directory level. Caps at 400 names. folder must already exist.
@server.tool()
def list_files(folder: str = ".") -> dict:
    """List files under a project-relative folder."""
    # folder defaults to ".". safe_path requires the path to exist inside ROOT.
    path = safe_path(folder)
    if not path.is_dir():
        raise ValueError("Expected a folder")
    names = sorted(rel(p) for p in path.iterdir())
    return {"folder": rel(path), "entries": names[:400]}


# Read a text file. Rejects binary by looking for NUL in the first 4 KiB.
# Truncates to max_bytes (default 120000) and reports truncated.
@server.tool()
def read_file(path: str, max_bytes: int = 120000) -> dict:
    """Read a local text file from the project."""
    # path must exist inside ROOT. max_bytes defaults to 120000.
    target = safe_path(path)
    data = target.read_bytes()
    # A NUL in the first 4 KiB is treated as binary and refused.
    if b"\0" in data[:4096]:
        raise ValueError("Refusing to treat a binary file as text")
    text = data[:max_bytes].decode("utf-8", "replace")
    return {"path": rel(target), "truncated": len(data) > max_bytes, "text": text}


# Write UTF-8 text. Overwrites only under outputs/. Refuses mesh/CAD/image
# suffixes so the model cannot clobber binaries with write_file.
@server.tool()
def write_file(path: str, text: str) -> dict:
    """Write a new UTF-8 text file under the project. Existing files are replaced only under outputs/."""
    # write=True rewrites outputs/ into the current project folder when U1_JOB_ID
    # is set, and creates parent directories.
    target = safe_path(path, write=True)
    # Existing files outside outputs/ are source files and must not be overwritten.
    if target.exists() and "outputs" not in target.relative_to(ROOT).parts:
        raise ValueError("Refusing to overwrite a source file outside outputs/")
    # Mesh, CAD, and image suffixes are refused so write_file cannot clobber binaries.
    if target.suffix.lower() in {".stl", ".3mf", ".glb", ".step", ".stp", ".blend", ".fcstd", ".png", ".jpg"}:
        raise ValueError("write_file only writes text. Use a modeling tool to create or change this kind of file.")
    target.write_text(text, encoding="utf-8")
    return {"path": rel(target), "bytes": target.stat().st_size}


# Execute a reviewed .py script with CAD_PYTHON. Snapshots outputs() names
# before the run, then reports new files (up to 40) and the last 4000 log chars.
# The before-set uses top-level names only; nested files are still listed if
# their basename was not in that top-level snapshot.
@server.tool()
def run_cadquery(script_path: str) -> dict:
    """Run a reviewed CadQuery script with the installed CAD Python."""
    # script_path must be an existing .py file inside ROOT.
    script = safe_path(script_path, suffixes={".py"})
    before = {p.name for p in outputs().iterdir()} if outputs().exists() else set()
    # Run the reviewed script with CAD_PYTHON. A non-zero exit raises via _run.
    log = _run([str(CAD_PYTHON), str(script)])
    created = sorted(rel(p) for p in outputs().rglob("*") if p.is_file() and p.name not in before)
    return {"script": rel(script), "log": log[-4000:], "outputs": created[-40:]}


# inspect_stl.inspect_file plus joint_catalog.object_frame for the viewer
# orientation language (north/east and vertical angles).
@server.tool()
def inspect_stl(path: str) -> dict:
    """Read an existing STL and report dimensions, bounds, watertight status and volume."""
    # path must be an existing STL inside ROOT.
    source = safe_path(path, suffixes={".stl"})
    sys.path.insert(0, str(ROOT))
    from inspect_stl import inspect_file
    report = inspect_file(source)
    report["path"] = rel(source)
    from joint_catalog import object_frame
    report["frame"] = object_frame(report["bounds_mm"]["min"], report["bounds_mm"]["max"])
    return report


# Transform an STL into a new file under outputs/. Refuses to overwrite an
# existing file whose parent folder is named joints.
@server.tool()
def adjust_stl(path: str, out: str = "outputs/adjusted.stl", scale: float = 1.0,
               rotate_x: float = 0, rotate_y: float = 0, rotate_z: float = 0,
               translate_x: float = 0, translate_y: float = 0, translate_z: float = 0,
               sit_on_bed: bool = False) -> dict:
    """Scale, rotate or move an existing STL. Writes a new file and leaves the original unchanged."""
    source = safe_path(path, suffixes={".stl"})
    # out defaults to outputs/adjusted.stl and must stay an STL write path.
    dest = safe_path(out, write=True, suffixes={".stl"})
    if "outputs" not in dest.relative_to(ROOT).parts:
        raise ValueError("Write adjusted STLs under outputs/")
    # An existing file whose parent folder is named joints is treated as a draft
    # artifact and must not be overwritten; the caller chooses a new name.
    if dest.exists() and dest.parent.name == "joints":
        raise ValueError("That joint draft file already exists. Choose a new output name.")
    sys.path.insert(0, str(ROOT))
    # adjust_file scales, then Euler-rotates in degrees, then translates in mm,
    # then optionally sits the mesh on Z=0. The original file is left unchanged.
    # scale defaults to 1.0; rotate_* and translate_* default to 0; sit_on_bed False.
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


# manifold/trimesh boolean via inspect_stl.boolean_files. Both inputs must be STL.
@server.tool()
def boolean_stl(left: str, right: str, operation: str, out: str = "outputs/boolean.stl") -> dict:
    """Union, subtract or intersect two closed STL solids. Writes a new file."""
    # Both left and right must be existing STLs. operation is passed through to
    # boolean_files, which accepts union, difference, or intersection.
    a = safe_path(left, suffixes={".stl"})
    b = safe_path(right, suffixes={".stl"})
    # Second dest assignment is boolean_stl. out defaults to outputs/boolean.stl.
    dest = safe_path(out, write=True, suffixes={".stl"})
    if "outputs" not in dest.relative_to(ROOT).parts:
        raise ValueError("Write Boolean results under outputs/")
    sys.path.insert(0, str(ROOT))
    from inspect_stl import boolean_files
    report = boolean_files(a, b, operation, dest)
    report["source"] = [rel(a), rel(b)]
    report["path"] = rel(dest)
    return report


# Older joints.py splitter (snap, pivot, ball) at a millimeter coordinate.
# dest must not already exist. Does not use the catalog joint_draft path.
@server.tool()
def split_joint(stl: str, kind: str, x: float, y: float, z: float,
                clearance: float = 0.25, out: str = "outputs/joint") -> dict:
    """Split a closed STL with a snap, pivot or ball connector. Coordinates are millimeters."""
    # split_joint: stl must exist. kind is snap, pivot, or ball. x/y/z are millimetres.
    # clearance defaults to 0.25. out defaults to outputs/joint and must not exist.
    source = safe_path(stl, suffixes={".stl"})
    # dest is a directory path. An existing dest is refused so a previous split is kept.
    dest = safe_path(out, write=True)
    if dest.exists():
        raise ValueError("Choose a new output directory")
    _run([str(CAD_PYTHON), str(ROOT / "joints.py"), str(source), kind,
          str(x), str(y), str(z), "--clearance", str(clearance), "--out", str(dest)])
    return {"out": rel(dest), "parts": sorted(rel(p) for p in dest.glob("*.stl"))}


def _joints():
    """Import joint_plan from the project root.

    Inputs: none.
    Output: the joint_plan module.
    Side effects: may insert ROOT on sys.path.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import joint_plan
    return joint_plan


def _job():
    """Require a current project job id for joint-draft tools.

    Inputs: current_job_id().
    Output: the job id string.
    Side effects: none. Raises ValueError when U1_JOB_ID is missing or invalid.
    """
    # _job requires U1_JOB_ID to match mcp_runtime.JOB_ID_RE. Joint drafts belong
    # to a project; a missing or invalid id raises ValueError.
    job = current_job_id()
    if not job:
        raise ValueError("Joint drafts belong to a project")
    return job


# Catalog listing. Optional group filter is case-insensitive. Also returns
# ORIENTATION_TEXT so the model can explain north/east/vertical angles.
@server.tool()
def list_joints(group: str = "") -> dict:
    """List the joint types that can be added. Optional group: Ball, Hinge, Swivel, Mechanical, Flex, Fixed."""
    _joints()
    from joint_catalog import JOINTS, ORIENTATION_TEXT
    rows = [{k: j[k] for k in ("id", "name", "group", "motion", "uses")} for j in JOINTS
            if not group or j["group"].lower() == group.lower()]
    return {"joints": rows, "orientation": ORIENTATION_TEXT}


# Convert viewer language to a surface point. vertical 0 is treated as None.
@server.tool()
def locate_on_object(stl: str, direction: str = "", vertical: int = 0) -> dict:
    """Convert a cardinal direction (north, east, south, west, northeast...) and/or vertical angle
    (90 = up toward the top camera, 180 = down away from it) into STL coordinates on that object."""
    # locate_on_object: stl must exist. direction is a cardinal or diagonal.
    # vertical 0 is treated as None so a missing vertical does not become a heading.
    source = safe_path(stl, suffixes={".stl"})
    _joints()
    from joint_build import load, surface_anchor
    from joint_catalog import describe_placement, direction_vector
    mesh = load(source)
    point = surface_anchor(mesh, direction, vertical or None)
    return {"stl": rel(source), "placement": describe_placement(direction, vertical or None),
            "point_mm": [round(float(v), 2) for v in point],
            "direction_xyz": list(direction_vector(direction, vertical or None))}


# Attach one catalog joint. Picks the next unused numbered STL name under
# outputs(). size_mm 0 and vertical 0 become None so joint_build can choose.
@server.tool()
def add_joint(stl: str, joint: str, direction: str = "", vertical: int = 0, size_mm: float = 0,
              clearance: float = 0.25) -> dict:
    """Add a catalog joint to one end of an STL. direction is north/east/south/west or a diagonal;
    vertical is 90 (up toward camera) or 180 (down). size_mm 0 picks a size. Writes new files."""
    # add_joint: stl must exist. joint is a catalog id, name, or alias.
    # direction/vertical match locate_on_object. size_mm 0 lets joint_build choose.
    # clearance defaults to 0.25 mm.
    source = safe_path(stl, suffixes={".stl"})
    _joints()
    from joint_build import add_to_file, slug
    from joint_catalog import resolve_joint
    kind = resolve_joint(joint)
    n = 1
    while (outputs() / f"{slug(source.stem)}-{kind}-{n:02d}.stl").exists():
        n += 1
    out = rel(outputs() / f"{slug(source.stem)}-{kind}-{n:02d}.stl")
    dest = safe_path(out, write=True, suffixes={".stl"})
    if "outputs" not in dest.relative_to(ROOT).parts or dest.exists():
        raise ValueError("Write the jointed object to a new file under outputs/")
    report = add_to_file(source, dest, kind, direction, vertical or None, size_mm or None, clearance)
    report["path"] = rel(report["path"])
    report["files"] = [rel(p) for p in report["files"]]
    return report


@server.tool()
def fit_character(stl_path: str, preset: str = "auto", armored: bool = False,
                  height: float = 177.8, up: str = "auto") -> dict:
    """Fit a closed upright character STL in A or T pose to a subframe. Generate segmented
    shells, locking clips and motion report. Use auto or a profile name like Women / Pear or
    Men / Athletic. Supply standing height in mm (150–240) and auto, Y or Z up."""
    return _joints().fit_character(_job(),stl_path,preset,armored,height,up)


@server.tool()
def detailed_draft(stl_path: str = "", height: float = 100, preset: str = "auto",
                   armored: bool = False, up: str = "auto", subframe: bool = True) -> dict:
    """Start a new editable 23-site humanoid joint draft. Use a full A/T pose STL or
    leave empty for neutral stock. Height 100–240 mm. Set subframe false for the sculpt.
    Standard and armored carriers use the same pivots. This replaces the active draft."""
    jp = _joints()
    plan = jp.detailed_draft(_job(),stl_path,height,preset,armored,up,subframe)
    return {"summary":jp.draft_message(plan),"path":plan["preview"],"notes":plan["notes"]}


# Project joint draft: create, guide, build, or show. Requires _job().
# Unknown action falls through to show.
@server.tool()
def joint_draft(action: str = "show", text: str = "", family: str = "auto") -> dict:
    """Work with this project's joint draft. action: show, create (text describes the figure; family is
    auto, humanoid, mechanical or animorphic), guide (text is the user's change) or build (text may name one object)."""
    # joint_draft requires a project job. action defaults to show. text is the
    # figure description, user change, or optional object name. family defaults
    # to auto and may be humanoid, mechanical, or animorphic on create.
    jp = _joints()
    from joint_catalog import plan_summary
    job = _job()
    if action == "create":
        plan = jp.create_draft(job, text, family)
        return {"plan": plan_summary(plan), "path": plan.get("preview", "")}
    if action == "guide":
        plan, changes, unparsed = jp.guide(job, text)
        return {"changes": changes, "not_understood": unparsed, "path": plan.get("preview", "")}
    if action == "build":
        result = jp.build(job, text)
        # Put the compact verdict before long lists that may be truncated by the agent.
        fit = result["fit"]
        return {"summary": fit["summary"], "report": fit["path"], "files": result["files"],
                "print_parts": result["plan"]["print_parts"], "notes": result["notes"], "fit": fit,
                "revisions": result.get("revisions"), "budget": result.get("budget")}
    plan = jp.load_plan(job)
    return {"plan": plan_summary(plan) if plan else "No joint draft yet. Use action create."}


# Geometric orientation ranking from supports.py. Does not slice.
@server.tool()
def rank_supports(stl: str) -> dict:
    """Rank six axis-aligned print orientations for one STL."""
    # rank_supports: stl must exist. supports.py ranks six axis-aligned poses
    # geometrically and does not slice.
    source = safe_path(stl, suffixes={".stl"})
    text = _run([str(CAD_PYTHON), str(ROOT / "supports.py"), str(source)])
    return {"stl": rel(source), "ranking": text}


# Read-only G-code inspector. Accepts .gcode, .gco, .nc.
@server.tool()
def inspect_gcode(path: str) -> dict:
    """Inspect plain text G-code without executing it."""
    source = safe_path(path, suffixes={".gcode", ".gco", ".nc"})
    sys.path.insert(0, str(ROOT))
    from inspect_gcode import inspect_file
    return inspect_file(source)


# Rank CSV rows with compare.rank. Expects profile, grams, newtons columns.
@server.tool()
def stress_part(stl: str, fixed: str, force_n: list[float], young_mpa: float, poisson: float, grid: int = 10) -> dict:
    """Coarse solid elastic comparison. Require supplied fixed face (e.g. x-), opposite load XYZ and material data."""
    path = safe_path(stl, suffixes={".stl"})
    return json.loads(_run([str(CAD_PYTHON), str(ROOT / "stress_part.py"), str(path), fixed,
                            ",".join(map(str, force_n)), str(young_mpa), str(poisson), str(grid)]))


@server.tool()
def compare_strength(csv_path: str, minimum_newtons: float) -> dict:
    """Rank measured print profiles from CSV columns profile,grams,newtons."""
    # compare_strength: csv_path must be an existing CSV. minimum_newtons is the
    # load threshold passed to compare.rank, which expects profile, grams, newtons.
    source = safe_path(csv_path, suffixes={".csv"})
    sys.path.insert(0, str(ROOT))
    from compare import rank
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {"minimum_newtons": minimum_newtons, "ranking": rank(rows, minimum_newtons)}


# Report which modeling binaries exist, whether inputs/outputs exist, STL
# files in inputs/, CAD_PYTHON, and U1_OFFLINE (default "1").
@server.tool()
def inventory() -> dict:
    """Report installed local binaries and project folders."""
    tools = {}
    for name in ("blender", "freecadcmd", "FreeCADCmd", "orca-slicer", "llama-server"):
        found = subprocess.run(["bash", "-lc", f"command -v {name}"], timeout=int(os.getenv("U1_CAD_TIMEOUT", "300")), capture_output=True, text=True)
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
    # --test: list_files plus a temporary 10x20x30 box inspect/scale. Does not
    # start the MCP stdio loop. Default: FastMCP stdio transport for agent.py.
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
