"""Per-project articulation drafts for the Agentic CAD pipeline."""
# Role: pod-side owner of joint_plan.json for one project. The studio HTTP
# handlers, LangGraph stages, CAD agent context and MCP joint_draft tool all
# call into this module. Catalog language, drafting and guidance parsing live
# in joint_catalog.py (imported as jc). Geometry is never built in-process
# here: _geometry writes a JSON job and runs joint_build.py, which may import
# joint_assembly.py. Files land under outputs/<project>/joints/.
#
# Joint plan dict persisted by save_plan:
#   family, body_plan, traits, reason, size_mm, description
#   objects: template {name, center, size, shape, file, group} or parts
#     {name, part, file, shape, group, paired, pieces, center, size}.
#     A pin on an unrelated STL adds {separate: True, group: "Extras"}.
#   joints: entries from jc.make_entry, plus optional contact_mm, axis,
#     auto_mm, mirror, pin_mm, note.
#   revision, guidance, mode ("template" or "parts")
#   preview, scene, notes, frames, source, prep_notes, pins, builds, built
#   seq is maintained by jc.next_index / apply_edit.
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from uuid import uuid4
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import joint_catalog as jc  # noqa: E402
from artifacts import ensure_project_outputs, job_dir, load_state, project_parts, project_root, read_feedback, read_text  # noqa: E402
from files import safe_download  # noqa: E402
from memory import open_store, safe_text  # noqa: E402

PLAN_FILE = "joint_plan.json"


# ---------------------------------------------------------------- catalog and geometry worker

def catalog():
    """JSON payload for the Joints tab: catalog rows, families, groups, directions.

    Each joint row is the catalog dict plus an icon URL /joints/<id>.svg.
    """
    import frame_profiles
    return {
        "frame_profiles": frame_profiles.catalog(),
        "joints": [{**j, "icon": f"/joints/{j['id']}.svg"} for j in jc.JOINTS],
        "families": list(jc.FAMILIES),
        "groups": jc.GROUPS,
        "directions": list(jc.CARDINALS),
        "verticals": [{"value": 90, "label": "90° toward camera (up)"}, {"value": 180, "label": "180° away from camera (down)"}],
        "orientation": jc.ORIENTATION_TEXT,
    }


def _geometry(job):
    """Run manifold geometry in-process, or with the CAD interpreter when this one lacks it."""
    # Always shells out to joint_build.py so a crash or timeout cannot take
    # down the pod process. The last stdout line must be JSON. Timeout 600 s.
    # job["root"] is filled with the current project root.
    # Prefer the current interpreter when manifold3d imports; otherwise the
    # CAD venv at .cad/bin/python created by make setup-python / make setup.
    try:
        import manifold3d  # noqa: F401
        python = sys.executable
    except ImportError:
        python = str(APP / ".cad/bin/python")
        if not Path(python).is_file():
            raise RuntimeError("Joint geometry needs manifold3d. Run make setup.")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        import gen_settings
        tuning = dict(gen_settings.overrides("joints"))
        if job.get("clearance") is not None:
            tuning["clearance"] = job["clearance"]
        json.dump({"root": str(project_root()), "tuning": tuning, **job}, handle)
    try:
        done = subprocess.run([python, str(APP / "joint_build.py"), handle.name], capture_output=True, text=True, timeout=600)
    finally:
        os.unlink(handle.name)
    try:
        # joint_build prints one JSON object. Taking the last line ignores
        # any library warnings that leaked onto stdout.
        result = json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        raise RuntimeError((done.stderr or "Joint geometry failed")[-400:]) from None
    if result.get("error"):
        raise ValueError(result["error"])
    return result


# ---------------------------------------------------------------- persistence

def _identify(plan):
    for i, obj in enumerate(plan["objects"]):
        obj.setdefault("id", f"body-{i+1}")
    if plan.get("mode") == "parts" and plan.get("family") == "humanoid":
        for e in plan["joints"]:
            if e.get("source") != "draft" or not e.get("child"):
                continue
            role = e["name"].rsplit(" ", 1)[-1]
            parents = {"waist": ("torso", "chest", "abdomen", "pelvis"), "torso": ("abdomen", "torso"),
                       "neck": ("chest", "torso"), "shoulder": ("chest", "torso", "shoulder yoke"),
                       "hip": ("pelvis", "torso"), "knee": ("thigh", "thighs"),
                       "elbow": ("upper arm", "upper arms")}
            if role in parents and not e["object"].endswith(parents[role]):
                e["review"] = f"Check {e['name']} parent ({e['object']}) before building"
    return plan


def load_plan(job_id):
    """Read joint_plan.json for a project, or None if missing or invalid JSON."""
    path = job_dir(job_id) / PLAN_FILE
    if not path.is_file():
        return None
    try:
        return _identify(json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError:
        return None


def _rel(path):
    """Path relative to the project root, as stored in the plan."""
    return str(Path(path).resolve().relative_to(project_root()))


def _folder(job_id):
    """Ensure outputs/<project>/joints exists. Returns (folder, project slug)."""
    base = ensure_project_outputs(job_id)
    folder = base / "joints"
    folder.mkdir(parents=True, exist_ok=True)
    return folder, base.name


def save_plan(job_id, plan, render=True, strict=False):
    """Optionally render a new preview STL, then write the plan to disk and memory.

    If the next revision filename already exists, revision is bumped until a
    free name is found. Render failures are stored on preview_error rather
    than aborting the save. Also writes a copy next to the preview STLs and
    records a decision in the project memory store.
    """
    folder, slug = _folder(job_id)
    _identify(plan)
    if render:
        out = folder / f"{slug}-joints-{plan['revision']:02d}.stl"
        # Revision is zero-padded to two digits. If that preview already
        # exists, bump until a free filename is found so an older STL is
        # never overwritten.
        while out.exists():
            plan["revision"] += 1
            out = folder / f"{slug}-joints-{plan['revision']:02d}.stl"
        try:
            drawn = _geometry({"op": "render", "plan": plan, "out": str(out)})
            plan["joints"] = drawn.get("joints", plan["joints"])
            plan["preview"] = _rel(out)
            plan["scene"] = drawn.get("scene", [])
            plan["notes"] = plan.get("prep_notes", []) + drawn.get("notes", [])
            plan.setdefault("frames", {})[plan["preview"]] = {"object": "", "shift": [0, 0, 0]}
            plan.pop("preview_error", None)
        except Exception as exc:
            if strict:
                raise
            plan.pop("preview", None)
            plan["scene"] = []
            plan["preview_error"] = str(exc)[:300]
    text = json.dumps(plan, indent=2) + "\n"
    path = job_dir(job_id) / PLAN_FILE
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as temp:
        temp.write(text)
    os.replace(temp.name, path)
    (folder / f"{slug}-joint-plan.json").write_text(text, encoding="utf-8")
    store = open_store()
    store.write(job_id, "decision", "joint_plan", f"{plan['family']} {plan['body_plan']} joint draft r{plan['revision']} with {len(plan['joints'])} joints", exact=True)
    return plan


def describe_project(job_id, extra=""):
    """Collect title, brief, recent feedback and the original request into one string."""
    job = open_store().get_job(job_id) or {}
    state = load_state(job_id)
    bits = [extra, job.get("title", ""), read_text(job_id, "brief.txt") or state.get("brief", "")]
    bits += [f.get("text", "") for f in read_feedback(job_id, limit=4)]
    if not state.get("brief"):
        bits.append(read_text(job_id, "request.txt"))
    return " ".join(b for b in bits if b)


def _size_from(text):
    """Parse the first millimetre/centimetre/inch length of at least 40 mm.

    Smaller numbers are ignored so a 10 mm joint size in a note is not taken
    as the figure height. Inches convert at 25.4 mm.
    """
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*[- ]?(mm|cm|inch(?:es)?|in)\b", text or "", re.I):
        value = float(m.group(1)) * {"mm": 1, "cm": 10}.get(m.group(2).lower(), 25.4)
        if value >= 40:
            return value
    return None


# ---------------------------------------------------------------- PartCrafter parts

def source_parts(job_id):
    """Latest generation of individual part STLs in this project."""
    # Filenames must contain part_NN. Only the newest parent folder is kept,
    # and later files with the same part_NN replace earlier ones.
    root = project_root()
    files = [p for p in project_parts(job_id) if p.lower().endswith(".stl") and (root / p).is_file()]
    parts = [p for p in files if re.search(r"part_\d+", Path(p).name)]
    if not parts:
        return []
    latest = str(Path(parts[-1]).parent)
    chosen = {}
    for p in parts:
        if str(Path(p).parent) == latest:
            chosen[re.search(r"part_\d+", Path(p).name).group(0)] = p
    return [{"name": name, "file": f} for name, f in sorted(chosen.items())]


def parts_key(parts):
    """Folder of the current part set, used to detect a new PartCrafter generation."""
    return str(Path(parts[0]["file"]).parent) if parts else ""


def _legacy_y_up(parts):
    """Older PartCrafter exports kept glTF's Y-up axes."""
    # True when pipeline.json exists, a parts/ folder exists, and the parts
    # stage did not record up_axis "z". Those files are stood up by prepare.
    folder = project_root() / parts_key(parts)
    report = folder / "pipeline.json"
    if not (folder / "parts").is_dir() or not report.is_file():
        return False
    try:
        stage = json.loads(report.read_text())["stages"]["parts"]
    except (ValueError, KeyError):
        return False
    return stage.get("up_axis") != "z"


def _check_stl(rel):
    """Resolve a downloadable STL path or raise ValueError."""
    try:
        target = safe_download(rel)
    except FileNotFoundError:
        raise ValueError(f"Missing STL {rel}") from None
    if target.suffix.lower() != ".stl":
        raise ValueError("Choose an STL file")
    return _rel(target)


def fit_character(job_id, model, preset="auto", armored=False, height=177.8, up="auto"):
    """Publish one complete conversion without altering the source or joint draft."""
    from frame_profiles import SHAPES
    if (preset != "auto" and preset not in SHAPES) or type(armored) is not bool:
        raise ValueError("Invalid subframe selection")
    if up not in ("auto","Z","Y") or not 150 <= float(height) <= 240:
        raise ValueError("Use 150–240 mm and Auto, Y or Z up")
    source=project_root()/_check_stl(model)
    base=ensure_project_outputs(job_id)
    dest=base/("character-"+uuid4().hex[:12])
    with tempfile.TemporaryDirectory(dir=base,prefix=".fit-") as tmp:
        folder=Path(tmp)/"kit"
        folder.mkdir()
        result=_geometry(dict(op="character",source=str(source),out=str(folder),
                              options=dict(preset=preset,armored=armored,height=float(height),up=up)))
        with zipfile.ZipFile(folder/"character.zip","w",zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix not in {".zip",".pyc"}:
                    archive.write(path,path.relative_to(folder))
        folder.rename(dest)
    warnings=result["warnings"]
    return dict(preview=_rel(dest/"assembly.stl"),report=_rel(dest/"fit.json"),
                archive=_rel(dest/"character.zip"),warnings=warnings,
                message=f"{result['preset']} {'armored' if armored else 'standard'} · "
                        f"{len(result['parts'])} parts · {len(result['joints'])} joints. "
                        + ("Review fit warnings before printing. " if warnings else "Sampled motion clear. ")
                        + "Prototype. Test clip retention physically.")


def _fit(job_id, plan, parts, key, turn=False, split=""):
    """Prepare, survey and attach real parts onto a template plan.

    Writes cleaned sources under joints/source/<generation>/. Seam keys from
    the survey are rewritten from absolute paths to project-relative file#i.
    Requires attach_parts to switch the plan into parts mode.
    """
    folder, slug = _folder(job_id)
    root = project_root()
    found = _geometry({"op": "prepare", "parts": [{"name": p["name"], "path": str(root / p["file"])} for p in parts],
                       "out": str(folder / "source" / Path(key).name), "prefix": slug, "turn": turn, "split": split})
    # Drop the absolute path from each info and store a project-relative file.
    fitted = [{**{k: v for k, v in f.items() if k != "path"}, "file": _rel(f["path"])} for f in found["parts"]]
    # Seam keys arrive as absolute path or path#i. Rewrite the path half so
    # attach_parts can match contacts to the relative file names in fitted.
    seams = [{**c, **{k: _rel(c[k].rsplit("#", 1)[0]) + "#" + c[k].rsplit("#", 1)[1] for k in "ab"}} for c in found["contacts"]]
    jc.attach_parts(plan, fitted, seams)
    if plan["mode"] != "parts":
        raise ValueError("Need at least two usable parts to draft joints between them")
    plan["prep_notes"] = found["notes"]
    return plan


# ---------------------------------------------------------------- creating a draft

def detailed_draft(job_id, model="", height=100, preset="auto", armored=False, up="auto",
                   subframe=True, description="", source_key=""):
    """Use identical landmarks for a sculpt and its reinforced or standard frame."""
    from frame_profiles import SHAPES
    if (preset != "auto" and preset not in SHAPES) or type(armored) is not bool or type(subframe) is not bool:
        raise ValueError("Invalid subframe selection")
    if up not in ("auto","Z","Y") or not 100 <= float(height) <= 240:
        raise ValueError("Choose 100–240 mm and Auto, Y or Z up")
    plan = jc.draft_plan(safe_text(description,600), "humanoid", 100)
    previous = load_plan(job_id)
    if previous:
        plan["revision"] = previous["revision"]+1
    if source_key:
        plan["source"] = source_key
    source = _check_stl(model) if model else ""
    plan["sculpt_file"] = source
    folder,_ = _folder(job_id)
    dest = Path(tempfile.mkdtemp(prefix="subframe-" if subframe else "figure-",dir=folder))
    result = _geometry(dict(op="detail_draft", plan=plan, out=str(dest), height=float(height),
                            source=str(project_root()/source) if source else "", preset=preset,
                            armored=armored, up=up, subframe=subframe))
    return save_plan(job_id, result, strict=True)


def create_draft(job_id, description="", family="auto", source="auto", model=""):
    """Create the initial best-effort articulation draft."""
    # source model: one uploaded STL. source parts/auto: PartCrafter parts
    # when present. Two or more parts are fitted; one part gets two guessed
    # end joints. An explicit description that hits family words outranks
    # older project text. Revision continues from any previous plan.
    # description is capped at 600 characters by safe_text. describe_project
    # concatenates title, brief, four recent feedback notes and, if needed,
    # the original request, so classify has more than the latest sentence.
    description = safe_text(description, 600)
    text = describe_project(job_id, description)
    parts = []
    if source == "model" and model:
        rel = _check_stl(model)
        parts = [{"name": Path(rel).stem, "file": rel}]
        text = f"{text} {Path(rel).stem.replace('_', ' ')}"
    elif source in ("auto", "parts"):
        parts = source_parts(job_id)
        if source == "parts" and not parts:
            raise ValueError("This project has no separate part STLs yet")
    extents, measured = None, {}
    if parts:
        measured = _geometry({"op": "measure", "files": [p["file"] for p in parts]})
        bounds = measured["bounds"]
        for p in parts:
            p["lo"], p["hi"] = bounds[p["file"]]
        # Combined AABB of every part, used by classify when keywords are absent
        # and by the single-object branch as the object size.
        extents = [max(p["hi"][i] for p in parts) - min(p["lo"][i] for p in parts) for i in range(3)]
    # An explicit description outranks older project text.
    # _hits against WORDS: if the user typed a family word, ignore stale
    # brief/feedback that might describe a different subject.
    basis = description if description and any(jc._hits(w, description.lower()) for w in jc.WORDS.values()) else text
    requested = _size_from(description) or _size_from(text)
    if not requested and parts and abs(extents[2]-100)<.05 and extents[1]<.75*extents[2]:
        requested = 100
    plan = jc.draft_plan(basis, family, requested, extents)
    frame = plan["family"] == "humanoid" and bool(re.search(r"\bsub[ -]?frame(s)?\b",description,re.I))
    if plan.get("profile") or frame:
        # Prefer the reviewed continuous mesh to arbitrary reconstruction seams.
        sculpt = (parts[0]["file"] if len(parts)==1 else
                  "" if source in ("template","parts") else load_state(job_id).get("mesh_file") or "")
        if sculpt or not parts:
            return detailed_draft(job_id,sculpt,height=requested or 100,description=basis,
                                  subframe=frame,armored=frame and "armored" in plan["traits"],
                                  source_key=parts_key(parts) if len(parts)>1 else "")
        # A set of separate parts without its source must retain its real seams.
        plan.pop("profile",None)
        plan["reason"]="Fitted to existing part boundaries without a continuous sculpt"
    if len(parts) >= 2:
        _fit(job_id, plan, parts, parts_key(parts), _legacy_y_up(parts))
        plan["source"] = parts_key(parts)
        # The untouched PartCrafter files share the draft's frame unless they had to be stood up.
        # Identity frames let later pins on those STLs skip a coordinate shift.
        # Legacy Y-up files were rewritten by prepare, so their originals no
        # longer match the draft and frames are left unset.
        if not _legacy_y_up(parts):
            plan["frames"] = {p["file"]: {"object": o["name"], "shift": [0, 0, 0]}
                              for p in parts for o in plan["objects"] if o["part"] == p["name"]}
            for f in (project_root() / plan["source"]).glob("*assembled*.stl"):
                plan["frames"][_rel(f)] = {"object": "", "shift": [0, 0, 0]}
    elif parts:
        p = parts[0]
        # One mesh cannot form seams. Drop the template joints and place two
        # guessed end joints from single_object_guess.
        plan.update(mode="parts", joints=[], size_mm=round(max(extents), 1), objects=[{
            "name": p["name"], "file": p["file"], "shape": "mesh", "group": "Core",
            "center": [round((a + b) / 2, 2) for a, b in zip(p["lo"], p["hi"])],
            "size": [round(v, 2) for v in extents]}])
        for name, joint, cardinal, vertical in single_object_guess(plan["family"], extents):
            jc.apply_edit(plan, {"op": "add", "object": p["name"], "name": name, "joint": joint, "cardinal": cardinal, "vertical": vertical})
            plan["joints"][-1]["source"] = "draft"
    previous = load_plan(job_id)
    if previous:
        plan["revision"] = previous.get("revision", 0) + 1
    return save_plan(job_id, plan)


def single_object_guess(family, extents):
    """Two default joints on the long axis of a single STL.

    Tall objects get top/bottom; otherwise the longer of Y or X gets the
    two ends. Family picks the joint pair: humanoid ball+hinge, mechanical
    swivel+hinge, animorphic ball+ball_hinge.
    """
    x, y, z = extents
    if z >= max(x, y):
        ends = [("", 90, "top"), ("", 180, "bottom")]
    elif y >= x:
        ends = [("north", None, "north"), ("south", None, "south")]
    else:
        ends = [("east", None, "east"), ("west", None, "west")]
    first, second = {"humanoid": ("ball", "hinge"), "mechanical": ("swivel", "hinge"), "animorphic": ("ball", "ball_hinge")}[family]
    return [(f"{where} joint", joint, c, v) for (c, v, where), joint in zip(ends, (first, second))]


def needs_parts_draft(job_id):
    """True when PartCrafter has produced a set of parts that has no joint draft yet."""
    parts = source_parts(job_id)
    if len(parts) < 2:
        return False
    plan = load_plan(job_id) or {}
    return (plan.get("source") or load_state(job_id).get("drafted_parts")) != parts_key(parts)


def draft_for_parts(job_id):
    """Create the first Agentic CAD joint draft for a new set of PartCrafter parts."""
    from artifacts import append_conversation, save_state
    if not needs_parts_draft(job_id):
        return None
    save_state(job_id, drafted_parts=parts_key(source_parts(job_id)))
    plan = create_draft(job_id, source="auto")
    append_conversation(job_id, "agent", draft_message(plan), channel="cad")
    return plan


def wants_draft(job_id, prompt=""):
    """True if new parts need a draft, or the prompt mentions articulation and none exists."""
    return needs_parts_draft(job_id) or (bool(jc.ARTICULATION_RE.search(prompt or "")) and not load_plan(job_id))


def ensure_draft(job_id, prompt=""):
    """Draft automatically for new PartCrafter parts or the first request about articulation."""
    # Failures return None so a chat turn is not aborted by a draft error.
    try:
        if needs_parts_draft(job_id):
            return draft_for_parts(job_id)
        if load_plan(job_id) or not jc.ARTICULATION_RE.search(prompt or ""):
            return None
        return create_draft(job_id, prompt)
    except Exception:
        return None


# ---------------------------------------------------------------- split, edit, guide

SPLIT_RE = re.compile(r"\b(split|separate|unpair|un-pair|break apart|divide)\b", re.I)


def _geometry_edit(job_id, plan, edit):
    folder, _ = _folder(job_id)
    dest = Path(tempfile.mkdtemp(prefix="edit-", dir=folder))
    return _geometry({"op": "editor", "plan": plan, "edit": edit, "out": str(dest)})


def split_object(job_id, plan, name):
    """Separate components without rerunning anatomical inference."""
    target = next((o for o in plan["objects"] if o["name"] == name and o.get("file")), None)
    if not target:
        raise ValueError("Name a mesh from the draft to split")
    return _geometry_edit(job_id, plan, {"op": "split", "id": target["id"]}), f"Split {name}"


def _snapshot(job_id, plan):
    folder = job_dir(job_id) / "draft-history"
    folder.mkdir(exist_ok=True)
    path = folder / f"{plan['revision']}.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return plan["revision"]


def _commit(job_id, plan, note="", history=True):
    """Keep bounded revision references, never embed previous meshes or recursive plans."""
    old = load_plan(job_id)
    if history and old:
        plan["undo"] = [*old.get("undo", []), _snapshot(job_id, old)][-30:]
        plan["redo"] = []
    plan["revision"] = plan.get("revision", 1) + 1
    for key in ("built", "print_parts", "fit"):
        plan.pop(key, None)
    if note:
        plan["guidance"] = (plan.get("guidance") or [])[-19:] + [note]
    return save_plan(job_id, plan, strict=True)


def _require(job_id):
    """Load the plan or raise if the user has not created a draft yet."""
    plan = load_plan(job_id)
    if not plan:
        raise ValueError("Create a joint draft first")
    return plan


def edit_plan(job_id, edit):
    """Apply one structured edit (including split) and save. Returns (plan, [change])."""
    plan = _require(job_id)
    op = edit.get("op")
    if edit.get("revision", plan["revision"]) != plan["revision"]:
        raise ValueError("This draft changed. Reload it before applying the edit.")
    if op == "reopen":
        return save_plan(job_id, plan, strict=True), ["Reopened editable draft"]
    if op in ("undo", "redo"):
        opposite = "redo" if op == "undo" else "undo"
        stack = plan.get(op, [])
        if not stack:
            raise ValueError("No further revisions")
        path = job_dir(job_id) / "draft-history" / f"{int(stack[-1])}.json"
        restored = json.loads(path.read_text(encoding="utf-8"))
        restored[op] = stack[:-1]
        restored[opposite] = [*plan.get(opposite, []), _snapshot(job_id, plan)]
        restored.update(revision=plan["revision"], builds=plan.get("builds", 0))
        return _commit(job_id, restored, history=False), [op.capitalize()]
    if op in ("plane", "transform", "joint_transform", "frame"):
        if plan.get("mode") != "parts":
            raise ValueError("Open a parts draft to edit a mesh")
        changed = _geometry_edit(job_id, plan, edit)
        if op == "frame":
            plan["frame_prototype"] = changed
            save_plan(job_id, plan, render=False)
            return plan, ["Frame prototype exported. Check the alignment and fit report."]
        return _commit(job_id, changed), ["Saved " + op.replace("_", " ")]
    if op == "split":
        plan, change = split_object(job_id, plan, edit.get("object"))
        return _commit(job_id, plan), [change]
    change = jc.apply_edit(plan, edit)
    return _commit(job_id, plan), [change]


def model_edits(plan, text, complete):
    """Ask the local model to turn free-form guidance into structured edits."""
    # complete is a callable that returns model text. Only flat JSON objects
    # are harvested; nested braces are ignored. At most 20 edits, keys limited
    # to the apply_edit vocabulary. Update ops drop empty values.
    listing = "\n".join(f"{e['id']} {e['name']} on {e['object']}: {e['joint'] or e['add']} {e['cardinal']} {e['vertical'] or ''}" for e in plan["joints"][:30])
    prompt = (
        "Convert the user's guidance about an articulation draft into JSON edits.\n"
        f"Orientation: {jc.ORIENTATION_TEXT}\n"
        f"Joint ids: {'; '.join(j['id'] + ' = ' + j['motion'].lower() for j in jc.JOINTS)}\n"
        f"Objects: {', '.join(o['name'] for o in plan['objects'])}\n"
        f"Current joints:\n{listing}\n"
        f"Guidance: {text}\n"
        'Reply with only JSON like {"edits": [...]}. Each item is one of '
        '{"op":"update","id":"j1","joint":"hinge"}, {"op":"remove","id":"j1"}, '
        '{"op":"add","object":"name","joint":"ball","cardinal":"north","vertical":null}, '
        '{"op":"add","object":"name","add":"thing","cardinal":"east","vertical":null}. '
        'Optional keys: cardinal, vertical (90, 180 or null), size_mm. Use {"edits": []} if nothing applies.'
    )
    prompt += "\nChoose the joint whose motion best fits the request. ratchet = holds heavy poses firmly; double_hinge = bends furthest; ball or universal = moves most freely; peg or snap = locks in place."
    raw = complete(prompt) or ""
    edits = []
    for chunk in re.findall(r"\{[^{}]*\}", raw):
        try:
            edits.append(json.loads(chunk))
        except json.JSONDecodeError:
            continue
    allowed = {"op", "id", "joint", "object", "add", "cardinal", "vertical", "size_mm"}
    clean = []
    for e in edits[:20]:
        if isinstance(e, dict):
            e = {k: v for k, v in e.items() if k in allowed}
            if e.get("op") == "update":
                e = {k: v for k, v in e.items() if v not in (None, "")}
            clean.append(e)
    return clean


def guide(job_id, text, focus="", complete=None):
    """Apply written guidance: optional splits, then jc.apply_guidance, then the model.

    Works on a deepcopy so a failed later pin-style commit is not an issue
    here; changes are saved only if at least one change succeeded. Unparsed
    clauses are returned to the UI. complete, if given, is tried only when
    the rule parser left clauses behind.
    """
    # Split is handled here rather than in apply_guidance because it needs
    # the job id, geometry worker and a full refit. Template drafts have no
    # source folder, so split clauses are left for the rule parser.
    # deepcopy keeps a failed model edit from mutating the on-disk plan;
    # _commit writes only when at least one change string was collected.
    text = safe_text(text, 1000)
    if not text:
        raise ValueError("Write some guidance first")
    plan = copy.deepcopy(_require(job_id))
    split_changes = []
    if plan.get("source"):
        remaining = []
        for clause in jc.split_clauses(text):
            hits = jc._mentions(clause, [o["name"] for o in plan["objects"]]) if SPLIT_RE.search(clause) else []
            # Fallback: match the raw part_NN token with underscores turned
            # into spaces, but only when the clause names no catalog joint.
            if SPLIT_RE.search(clause) and not hits and not jc.find_joints(clause):
                hits = [(0, 0, o["name"]) for o in plan["objects"] if o.get("part") and o["part"].replace("_", " ") in clause.lower().replace("_", " ")]
            if hits and not jc.find_joints(clause):
                try:
                    plan, note = split_object(job_id, plan, hits[0][2])
                    split_changes.append(note)
                    continue
                except ValueError as exc:
                    # A lone split clause that fails is raised to the UI.
                    # Mixed guidance records the error and keeps going.
                    if not split_changes and len(jc.split_clauses(text)) == 1:
                        raise
                    split_changes.append(str(exc))
                    continue
            remaining.append(clause)
        text_left = "; ".join(remaining)
    else:
        text_left = text
    changes, unparsed = jc.apply_guidance(plan, text_left, focus)
    if unparsed and complete:
        try:
            for edit in model_edits(plan, "; ".join(unparsed), complete):
                try:
                    changes.append(jc.apply_edit(plan, edit))
                except (ValueError, TypeError):
                    continue
                # Clearing unparsed after the first successful model edit
                # matches the test that "looser up front" becomes a universal
                # update with missed=[].
                unparsed = []
        except Exception:
            pass
    changes = split_changes + changes
    if changes:
        plan = _commit(job_id, plan, text)
    return plan, changes, unparsed


# ---------------------------------------------------------------- pins

def pin_frame(plan, rel):
    """How coordinates in a viewed STL map onto the draft."""
    # frames[rel] is written when a file is centred for export. Otherwise a
    # draft object file or the preview itself is identity. Unknown files
    # return None so _place_pin can treat them as separate objects.
    frame = (plan.get("frames") or {}).get(rel)
    if frame:
        return frame
    for o in plan["objects"]:
        if o.get("file") == rel:
            return {"object": o["name"], "shift": [0, 0, 0]}
    if rel == plan.get("preview"):
        return {"object": "", "shift": [0, 0, 0]}
    return None


def _nearest(objects, point):
    """Object whose AABB is closest to point; ties go to the smaller volume."""
    def dist(o):
        return sum(max(0.0, abs(p - c) - s / 2) ** 2 for p, c, s in zip(point, o["center"], o["size"]))
    return min(objects, key=lambda o: (dist(o), o["size"][0] * o["size"][1] * o["size"][2]))


def _bounds(o):
    """AABB min/max reconstructed from centre and size."""
    return ([c - s / 2 for c, s in zip(o["center"], o["size"])], [c + s / 2 for c, s in zip(o["center"], o["size"])])


def _pin_args(payload):
    """Pull note, joint, cardinal, vertical from a pin payload."""
    return (safe_text(payload.get("note") or "", 300), payload.get("joint") or "", payload.get("cardinal") or "", payload.get("vertical"))


def _place_pin(plan, payload):
    """Place or replace one pin on the in-memory plan. Does not save.

    Viewer coordinates are shifted back into draft space using pin_frame.
    If the STL is not in the draft, a separate object is added. Updating an
    existing pin keeps the old id and name.
    """
    rel = _check_stl(payload.get("file") or "")
    point = [float(v) for v in payload["point"]]
    frame = pin_frame(plan, rel)
    if frame:
        # Written STLs were centred on the 270 mm bed. Subtract that shift
        # so pin_mm stays in the draft's original millimetre frame.
        point = [p - s for p, s in zip(point, frame["shift"])]
        shared = [o for o in plan["objects"] if not o.get("separate")]
        wanted = frame["object"] or payload.get("object")
        obj = next((o for o in plan["objects"] if o["name"] == wanted), None) or _nearest(shared, point)
    else:
        # Unknown STL: measure it, give it a unique stem name, and mark
        # separate so render_draft leaves it out of the shared preview.
        lo, hi = _geometry({"op": "measure", "files": [rel]})["bounds"][rel]
        name = base = Path(rel).stem
        taken, n = {o["name"] for o in plan["objects"]}, 2
        while name in taken:
            name, n = f"{base} {n}", n + 1
        obj = {"name": name, "file": rel, "shape": "mesh", "separate": True, "group": "Extras",
               "center": [round((a + b) / 2, 2) for a, b in zip(lo, hi)], "size": [round(b - a, 2) for a, b in zip(lo, hi)]}
        plan["objects"].append(obj)
    # locate() on the object AABB supplies a heading fallback when the note
    # and explicit cardinal/vertical are empty.
    spec = jc.parse_pin(*_pin_args(payload), fallback=jc.locate(*_bounds(obj), point))
    old = next((e for e in plan["joints"] if e["id"] == payload.get("id") and e.get("pin_mm")), None)
    if payload.get("id") and not old:
        raise ValueError("That pin no longer exists")
    entry = jc.add_pin(plan, obj["name"], point, spec, payload.get("size_mm"))
    if old:
        # add_pin always appends a new entry. For an update, drop that new
        # row, rewind the pin counter, and copy the new fields onto the old
        # id and name so the UI pin list stays stable.
        plan["joints"].remove(entry)
        plan["pins"] -= 1
        old.update({**entry, "id": old["id"], "name": old["name"]})
        return old, "Updated " + jc.entry_label(old)
    return entry, "Added " + jc.entry_label(entry)


def apply_pins(job_id, pins):
    """Apply a batch of pins in one pass. Nothing is saved unless every pin is valid."""
    # Validates every pin first. If there is no plan, tries a parts draft,
    # then a single-model draft from the first pin's file with joints cleared.
    # All-or-nothing: the first loop rejects a bad file, a missing XYZ, or
    # an unparseable note before any draft is created. The Hero test drops
    # a ball pin and a note pin with an empty note; parse_pin raises and
    # the existing 6-joint draft is left unchanged.
    if not pins:
        raise ValueError("Drop at least one pin first")
    if len(pins) > 40:
        raise ValueError("Apply at most 40 pins at a time")
    for i, pin in enumerate(pins, 1):
        try:
            _check_stl(pin.get("file") or "")
            if len(pin.get("point") or []) != 3:
                raise ValueError("Click the model to drop a pin first")
            jc.parse_pin(*_pin_args(pin))
        except ValueError as exc:
            raise ValueError(f"Pin {i}: {exc}" if len(pins) > 1 else str(exc)) from None
    plan = load_plan(job_id)
    if not plan:
        plan = draft_for_parts(job_id)
    if not plan:
        # No PartCrafter parts: start from the first pin's STL and discard
        # the two guessed end joints so the user's pins are the only entries.
        plan = create_draft(job_id, source="model", model=_check_stl(pins[0]["file"]))
        plan["joints"] = []
        plan["reason"] = "Started from your pins"
    entries, changes = [], []
    for i, pin in enumerate(pins, 1):
        try:
            entry, change = _place_pin(plan, pin)
        except ValueError as exc:
            raise ValueError(f"Pin {i}: {exc}" if len(pins) > 1 else str(exc)) from None
        entries.append(entry)
        changes.append(change)
    return _commit(job_id, plan), changes, entries


def add_pin(job_id, payload):
    """Drop one pin on the viewed STL and record the joint and heading wanted there."""
    plan, changes, entries = apply_pins(job_id, [payload])
    return plan, changes, entries[0]


# ---------------------------------------------------------------- build, coupon, summaries

def build(job_id, only=""):
    """Write printable STLs for the current draft into a new build folder.

    only may name one object. Records frames so later pins on those files
    map back. Refresh the preview after corrections. After each
    build, PyBullet checks joint fit. Failed unpinned joints are revised
    and rebuilt, up to one revision per current part.
    """
    import gen_settings
    import joint_fit
    plan = _require(job_id)
    folder, slug = _folder(job_id)
    budget = joint_fit.part_budget(plan)
    clearance = float(gen_settings.overrides("joints").get("clearance") or 0.25)
    refresh = "fit_clearance" in plan or any("fit_clearance" in e for e in plan["joints"])
    plan.pop("fit_clearance", None)
    for entry in plan["joints"]:
        entry.pop("fit_clearance", None)
    revisions = 0
    report = None
    files, notes = [], []
    while True:
        n = plan.get("builds", 0) + 1
        while (folder / f"{slug}-build-{n:02d}").exists():
            n += 1
        prefix = f"{slug}-build-{n:02d}"
        result = _geometry({"op": "build", "plan": plan, "out": str(folder / prefix), "prefix": prefix,
                            "only": only, "clearance": clearance})
        files = [_rel(f) for f in result["files"]]
        notes = result.get("notes", [])
        plan["builds"] = n
        plan["built"] = files
        plan["print_parts"] = [_rel(f) for f in result["print_parts"]]
        for path, frame in result.get("frames", {}).items():
            plan.setdefault("frames", {})[_rel(path)] = frame
        report = joint_fit.cached_check_build(plan, result, clearance, gen_settings.get("joints", "density"),
                                              gen_settings.get("joints", "holding_torque"))
        report["revision"] = revisions
        report["budget"] = budget
        report["path"] = _rel(folder / prefix / "fit-report.json")
        joint_fit.write_report(folder / prefix, report)
        open_store().write(job_id, "decision", f"fit_build_{n}", report["path"] + " " + report["summary"], exact=True)
        plan["fit"] = report
        if only or report["ok"] or revisions >= budget:
            break
        if not joint_fit.revise(plan, report, clearance):
            break
        revisions += 1
    if revisions:
        plan["revision"] += 1
    if not only and result.get("scene") and files[0].endswith("-assembly.stl"):
        plan.update(preview=files[0], scene=result["scene"], notes=plan.get("prep_notes", []) + notes)
        plan.pop("preview_error", None)
        refresh = False
    else:
        refresh = refresh or bool(revisions)
    save_plan(job_id, plan, render=refresh)
    store = open_store()
    for f in files:
        store.write(job_id, "file", f, f, exact=True)
    store.write(job_id, "decision", "joint_fit", report["summary"], exact=True)
    return {"files": files, "notes": notes, "plan": plan, "fit": report, "revisions": revisions, "budget": budget}


def coupon(job_id, joint, size=None):
    """Write a sample STL for one catalog joint. Default size 12 mm."""
    kind = jc.resolve_joint(joint)
    folder, slug = _folder(job_id)
    out = folder / f"{slug}-{kind}-sample.stl"
    _geometry({"op": "coupon", "joint": kind, "out": str(out), "size": size or 12})
    return _rel(out)


def draft_message(plan):
    """User-facing sentence after the first draft, mentioning pairs and uneven parts."""
    count = len(plan["joints"])
    if plan.get("profile"):
        return (f"{plan['reason']}. {count} joint sites. Use Explode to inspect each piece "
                "before building. Validate the small pins with coupons.")
    article = "an" if plan["family"][0] in "aeiou" else "a"
    if plan.get("source"):
        pairs = sum(1 for e in plan["joints"] if e.get("mirror"))
        odd = [o["name"] for o in plan["objects"] if o.get("pieces", 1) > 1 and not o.get("paired")]
        text = f"First joint draft: {count} joints added as separate parts on the PartCrafter figure for {article} {plan['family']} figure. Move them into place, then bond them in Blender or FreeCAD."
        if pairs:
            text += f" {pairs} of them cover mirrored pairs, so one change applies to both sides."
        if odd:
            text += f" Uneven pieces found in {', '.join(odd)}. Say \"split {odd[0]}\" to separate them."
        return text + " Use Pin and note in the exploded view to mark changes, then apply them together."
    return (f"I drafted {count} joints for {article} {plan['family']} figure ({plan['body_plan']}). {plan['reason']}. "
            "Tell me what to change, for example: \"the north end of "
            f"{plan['objects'][0]['name']} needs a ball joint, and add a shield on the east side\".")


def context(job_id):
    """Short text block for the CAD agent: plan summary, object files, preview path."""
    plan = load_plan(job_id)
    if not plan:
        return ""
    lines = [jc.plan_summary(plan, 30)]
    files = [f"{o['name']}={o['file']}" for o in plan["objects"] if o.get("file")]
    if files:
        lines.append("Draft objects: " + ", ".join(files[:24]))
    if plan.get("preview"):
        lines.append(f"Joint draft preview: {plan['preview']}")
    if plan.get("fit"):
        lines.insert(0, plan["fit"].get("summary") if plan["fit"].get("status") else "Rebuild for current placement checks.")
    return "\n".join(lines)
