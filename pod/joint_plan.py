"""Per-project articulation drafts for the Agentic CAD pipeline."""
from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import joint_catalog as jc  # noqa: E402
from artifacts import ensure_project_outputs, job_dir, load_state, project_parts, project_root, read_feedback, read_text  # noqa: E402
from files import safe_download  # noqa: E402
from memory import open_store, safe_text  # noqa: E402

PLAN_FILE = "joint_plan.json"


def catalog():
    return {
        "joints": [{**j, "icon": f"/joints/{j['id']}.svg"} for j in jc.JOINTS],
        "families": list(jc.FAMILIES),
        "groups": jc.GROUPS,
        "directions": list(jc.CARDINALS),
        "verticals": [{"value": 90, "label": "90° toward camera (up)"}, {"value": 180, "label": "180° away from camera (down)"}],
        "orientation": jc.ORIENTATION_TEXT,
    }


def _geometry(job):
    """Run manifold geometry in-process, or with the CAD interpreter when this one lacks it."""
    try:
        import manifold3d  # noqa: F401
        python = sys.executable
    except ImportError:
        python = str(APP / ".cad/bin/python")
        if not Path(python).is_file():
            raise RuntimeError("Joint geometry needs manifold3d. Run make setup.")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump({"root": str(project_root()), **job}, handle)
    try:
        done = subprocess.run([python, str(APP / "joint_build.py"), handle.name], capture_output=True, text=True, timeout=600)
    finally:
        os.unlink(handle.name)
    try:
        result = json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        raise RuntimeError((done.stderr or "Joint geometry failed")[-400:]) from None
    if result.get("error"):
        raise ValueError(result["error"])
    return result


def load_plan(job_id):
    path = job_dir(job_id) / PLAN_FILE
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _rel(path):
    return str(Path(path).resolve().relative_to(project_root()))


def _folder(job_id):
    base = ensure_project_outputs(job_id)
    folder = base / "joints"
    folder.mkdir(parents=True, exist_ok=True)
    return folder, base.name


def save_plan(job_id, plan, render=True):
    folder, slug = _folder(job_id)
    if render:
        out = folder / f"{slug}-joints-{plan['revision']:02d}.stl"
        while out.exists():
            plan["revision"] += 1
            out = folder / f"{slug}-joints-{plan['revision']:02d}.stl"
        try:
            drawn = _geometry({"op": "render", "plan": plan, "out": str(out)})
            plan["preview"] = _rel(out)
            plan["scene"] = drawn.get("scene", [])
            plan["notes"] = plan.get("prep_notes", []) + drawn.get("notes", [])
            plan.setdefault("frames", {})[plan["preview"]] = {"object": "", "shift": [0, 0, 0]}
            plan.pop("preview_error", None)
        except Exception as exc:
            plan["preview_error"] = str(exc)[:300]
    text = json.dumps(plan, indent=2) + "\n"
    (job_dir(job_id) / PLAN_FILE).write_text(text, encoding="utf-8")
    (folder / f"{slug}-joint-plan.json").write_text(text, encoding="utf-8")
    store = open_store()
    store.write(job_id, "decision", "joint_plan", f"{plan['family']} {plan['body_plan']} joint draft r{plan['revision']} with {len(plan['joints'])} joints", exact=True)
    return plan


def describe_project(job_id, extra=""):
    job = open_store().get_job(job_id) or {}
    state = load_state(job_id)
    bits = [extra, job.get("title", ""), read_text(job_id, "brief.txt") or state.get("brief", "")]
    bits += [f.get("text", "") for f in read_feedback(job_id, limit=4)]
    if not state.get("brief"):
        bits.append(read_text(job_id, "request.txt"))
    return " ".join(b for b in bits if b)


def _size_from(text):
    m = re.search(r"(\d+(?:\.\d+)?)\s*[- ]?(mm|cm|inch(?:es)?|in)\b", text or "", re.I)
    if not m:
        return None
    value = float(m.group(1)) * {"mm": 1, "cm": 10}.get(m.group(2).lower(), 25.4)
    return value if value >= 40 else None


def source_parts(job_id):
    """Latest generation of individual part STLs in this project."""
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
    return str(Path(parts[0]["file"]).parent) if parts else ""


def _legacy_y_up(parts):
    """Older PartCrafter exports kept glTF's Y-up axes."""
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
    try:
        target = safe_download(rel)
    except FileNotFoundError:
        raise ValueError(f"Missing STL {rel}") from None
    if target.suffix.lower() != ".stl":
        raise ValueError("Choose an STL file")
    return _rel(target)


def _fit(job_id, plan, parts, key, turn=False, split=""):
    folder, slug = _folder(job_id)
    root = project_root()
    found = _geometry({"op": "prepare", "parts": [{"name": p["name"], "path": str(root / p["file"])} for p in parts],
                       "out": str(folder / "source" / Path(key).name), "prefix": slug, "turn": turn, "split": split})
    fitted = [{**{k: v for k, v in f.items() if k != "path"}, "file": _rel(f["path"])} for f in found["parts"]]
    seams = [{**c, **{k: _rel(c[k].rsplit("#", 1)[0]) + "#" + c[k].rsplit("#", 1)[1] for k in "ab"}} for c in found["contacts"]]
    jc.attach_parts(plan, fitted, seams)
    if plan["mode"] != "parts":
        raise ValueError("Need at least two usable parts to draft joints between them")
    plan["prep_notes"] = found["notes"]
    return plan


def create_draft(job_id, description="", family="auto", source="auto", model=""):
    """Create the initial best-effort articulation draft."""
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
        extents = [max(p["hi"][i] for p in parts) - min(p["lo"][i] for p in parts) for i in range(3)]
    # An explicit description outranks older project text.
    basis = description if description and any(jc._hits(w, description.lower()) for w in jc.WORDS.values()) else text
    plan = jc.draft_plan(basis, family, _size_from(description) or _size_from(text), extents)
    if len(parts) >= 2:
        _fit(job_id, plan, parts, parts_key(parts), _legacy_y_up(parts))
        plan["source"] = parts_key(parts)
        # The untouched PartCrafter files share the draft's frame unless they had to be stood up.
        if not _legacy_y_up(parts):
            plan["frames"] = {p["file"]: {"object": o["name"], "shift": [0, 0, 0]}
                              for p in parts for o in plan["objects"] if o["part"] == p["name"]}
            for f in (project_root() / plan["source"]).glob("*assembled*.stl"):
                plan["frames"][_rel(f)] = {"object": "", "shift": [0, 0, 0]}
    elif parts:
        p = parts[0]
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
    plan = create_draft(job_id, source="parts")
    append_conversation(job_id, "agent", draft_message(plan), channel="cad")
    return plan


def wants_draft(job_id, prompt=""):
    return needs_parts_draft(job_id) or (bool(jc.ARTICULATION_RE.search(prompt or "")) and not load_plan(job_id))


def ensure_draft(job_id, prompt=""):
    """Draft automatically for new PartCrafter parts or the first request about articulation."""
    try:
        if needs_parts_draft(job_id):
            return draft_for_parts(job_id)
        if load_plan(job_id) or not jc.ARTICULATION_RE.search(prompt or ""):
            return None
        return create_draft(job_id, prompt)
    except Exception:
        return None


SPLIT_RE = re.compile(r"\b(split|separate|unpair|un-pair|break apart|divide)\b", re.I)


def split_object(job_id, plan, name):
    """Separate the pieces inside one part and refit the draft, keeping the user's choices."""
    target = next((o for o in plan["objects"] if o["name"] == name), None)
    if not target or not target.get("part"):
        raise ValueError("Name a part from the draft to split")
    parts = [{"name": o["part"], "file": o["file"]} for o in plan["objects"] if o.get("part")]
    fresh = jc.draft_plan(plan.get("description", ""), plan["family"])
    fresh["reason"] = plan["reason"].split(". Fitted to")[0]
    _fit(job_id, fresh, parts, plan.get("source") or "parts", split=target["part"])
    old_part = {o["name"]: o.get("part") for o in plan["objects"]}
    new_name = {o["part"]: o["name"] for o in fresh["objects"]}
    kept = {frozenset((old_part.get(e["object"]), old_part.get(e["child"]))): e
            for e in plan["joints"] if e.get("contact_mm") and e["source"] == "user"}
    for e in fresh["joints"]:
        pair = frozenset(o["part"] for o in fresh["objects"] if o["name"] in (e["object"], e["child"]))
        if pair in kept:
            e.update(joint=kept[pair]["joint"], size_mm=kept[pair]["size_mm"], source="user")
    for e in plan["joints"]:
        if e.get("contact_mm"):
            continue
        moved = new_name.get(old_part.get(e["object"]))
        if not moved and e.get("pin_mm"):
            moved = _nearest(fresh["objects"], e["pin_mm"])["name"]
        if moved:
            fresh["joints"].append({**e, "id": f"j{jc.next_index(fresh)}", "object": moved})
    fresh.update(source=plan.get("source"), revision=plan["revision"], guidance=plan.get("guidance", []),
                 pins=plan.get("pins", 0), builds=plan.get("builds", 0),
                 frames={k: v for k, v in (plan.get("frames") or {}).items() if not v.get("object")})
    made = [o["name"] for o in fresh["objects"] if o["part"] not in old_part.values()]
    return fresh, f"Split {name} into {', '.join(made)} and refitted the joints"


def _commit(job_id, plan, note=""):
    plan["revision"] = plan.get("revision", 1) + 1
    plan.pop("built", None)
    if note:
        plan["guidance"] = (plan.get("guidance") or [])[-19:] + [note]
    return save_plan(job_id, plan)


def _require(job_id):
    plan = load_plan(job_id)
    if not plan:
        raise ValueError("Create a joint draft first")
    return plan


def edit_plan(job_id, edit):
    plan = _require(job_id)
    if edit.get("op") == "split":
        plan, change = split_object(job_id, plan, edit.get("object"))
        return _commit(job_id, plan), [change]
    change = jc.apply_edit(plan, edit)
    return _commit(job_id, plan), [change]


def model_edits(plan, text, complete):
    """Ask the local model to turn free-form guidance into structured edits."""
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
    text = safe_text(text, 1000)
    if not text:
        raise ValueError("Write some guidance first")
    plan = copy.deepcopy(_require(job_id))
    split_changes = []
    if plan.get("source"):
        remaining = []
        for clause in jc.split_clauses(text):
            hits = jc._mentions(clause, [o["name"] for o in plan["objects"]]) if SPLIT_RE.search(clause) else []
            if SPLIT_RE.search(clause) and not hits and not jc.find_joints(clause):
                hits = [(0, 0, o["name"]) for o in plan["objects"] if o.get("part") and o["part"].replace("_", " ") in clause.lower().replace("_", " ")]
            if hits and not jc.find_joints(clause):
                try:
                    plan, note = split_object(job_id, plan, hits[0][2])
                    split_changes.append(note)
                    continue
                except ValueError as exc:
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
                unparsed = []
        except Exception:
            pass
    changes = split_changes + changes
    if changes:
        plan = _commit(job_id, plan, text)
    return plan, changes, unparsed


def pin_frame(plan, rel):
    """How coordinates in a viewed STL map onto the draft."""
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
    def dist(o):
        return sum(max(0.0, abs(p - c) - s / 2) ** 2 for p, c, s in zip(point, o["center"], o["size"]))
    return min(objects, key=lambda o: (dist(o), o["size"][0] * o["size"][1] * o["size"][2]))


def _bounds(o):
    return ([c - s / 2 for c, s in zip(o["center"], o["size"])], [c + s / 2 for c, s in zip(o["center"], o["size"])])


def _pin_args(payload):
    return (safe_text(payload.get("note") or "", 300), payload.get("joint") or "", payload.get("cardinal") or "", payload.get("vertical"))


def _place_pin(plan, payload):
    rel = _check_stl(payload.get("file") or "")
    point = [float(v) for v in payload["point"]]
    frame = pin_frame(plan, rel)
    if frame:
        point = [p - s for p, s in zip(point, frame["shift"])]
        shared = [o for o in plan["objects"] if not o.get("separate")]
        wanted = frame["object"] or payload.get("object")
        obj = next((o for o in plan["objects"] if o["name"] == wanted), None) or _nearest(shared, point)
    else:
        lo, hi = _geometry({"op": "measure", "files": [rel]})["bounds"][rel]
        name = base = Path(rel).stem
        taken, n = {o["name"] for o in plan["objects"]}, 2
        while name in taken:
            name, n = f"{base} {n}", n + 1
        obj = {"name": name, "file": rel, "shape": "mesh", "separate": True, "group": "Extras",
               "center": [round((a + b) / 2, 2) for a, b in zip(lo, hi)], "size": [round(b - a, 2) for a, b in zip(lo, hi)]}
        plan["objects"].append(obj)
    spec = jc.parse_pin(*_pin_args(payload), fallback=jc.locate(*_bounds(obj), point))
    old = next((e for e in plan["joints"] if e["id"] == payload.get("id") and e.get("pin_mm")), None)
    if payload.get("id") and not old:
        raise ValueError("That pin no longer exists")
    entry = jc.add_pin(plan, obj["name"], point, spec, payload.get("size_mm"))
    if old:
        plan["joints"].remove(entry)
        plan["pins"] -= 1
        old.update({**entry, "id": old["id"], "name": old["name"]})
        return old, "Updated " + jc.entry_label(old)
    return entry, "Added " + jc.entry_label(entry)


def apply_pins(job_id, pins):
    """Apply a batch of pins in one pass. Nothing is saved unless every pin is valid."""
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


def build(job_id, only=""):
    plan = _require(job_id)
    folder, slug = _folder(job_id)
    n = plan.get("builds", 0) + 1
    while (folder / f"{slug}-build-{n:02d}").exists():
        n += 1
    prefix = f"{slug}-build-{n:02d}"
    result = _geometry({"op": "build", "plan": plan, "out": str(folder / prefix), "prefix": prefix, "only": only})
    files = [_rel(f) for f in result["files"]]
    plan["builds"] = n
    plan["built"] = files
    for path, frame in result.get("frames", {}).items():
        plan.setdefault("frames", {})[_rel(path)] = frame
    save_plan(job_id, plan, render=False)
    store = open_store()
    for f in files:
        store.write(job_id, "file", f, f, exact=True)
    return {"files": files, "notes": result.get("notes", []), "plan": plan}


def coupon(job_id, joint, size=None):
    kind = jc.resolve_joint(joint)
    folder, slug = _folder(job_id)
    out = folder / f"{slug}-{kind}-sample.stl"
    _geometry({"op": "coupon", "joint": kind, "out": str(out), "size": size or 12})
    return _rel(out)


def draft_message(plan):
    count = len(plan["joints"])
    article = "an" if plan["family"][0] in "aeiou" else "a"
    if plan.get("source"):
        pairs = sum(1 for e in plan["joints"] if e.get("mirror"))
        odd = [o["name"] for o in plan["objects"] if o.get("pieces", 1) > 1 and not o.get("paired")]
        text = f"First joint draft: {count} joints fitted between the PartCrafter parts for {article} {plan['family']} figure."
        if pairs:
            text += f" {pairs} of them cover mirrored pairs, so one change applies to both sides."
        if odd:
            text += f" Uneven pieces found in {', '.join(odd)}. Say \"split {odd[0]}\" to separate them."
        return text + " Use Pin and note in the exploded view to mark changes, then apply them together."
    return (f"I drafted {count} joints for {article} {plan['family']} figure ({plan['body_plan']}). {plan['reason']}. "
            "Tell me what to change, for example: \"the north end of "
            f"{plan['objects'][0]['name']} needs a ball joint, and add a shield on the east side\".")


def context(job_id):
    plan = load_plan(job_id)
    if not plan:
        return ""
    lines = [jc.plan_summary(plan, 30)]
    files = [f"{o['name']}={o['file']}" for o in plan["objects"] if o.get("file")]
    if files:
        lines.append("Draft objects: " + ", ".join(files[:24]))
    if plan.get("preview"):
        lines.append(f"Joint draft preview: {plan['preview']}")
    return "\n".join(lines)
