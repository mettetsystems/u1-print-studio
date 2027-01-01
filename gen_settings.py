"""User-tunable generation settings shared by every model in the studio.

The pod UI edits these through /api/settings. They live in data/u1-settings.json,
which the pod and the host services (pipeline, image) can all read, so a change
applies to the next run without a restart.

Only values the user changed are stored. Callers ask for overrides() and fall
back to their own built-in behavior for anything absent, so an untouched
install behaves exactly as before.
"""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

MAX_SEED = 2**31 - 1


def _num(key, label, default, lo, hi, step, help, auto=False, local=False):
    return {"key": key, "label": label, "type": "int" if all(isinstance(v, int) for v in (lo, hi, step)) else "float",
            "default": default, "min": lo, "max": hi, "step": step, "help": help, "auto": auto, "local": local}


def _choice(key, label, default, options, help, auto=False):
    return {"key": key, "label": label, "type": "choice", "default": default, "options": options, "help": help, "auto": auto}


def _text(key, label, help):
    return {"key": key, "label": label, "type": "text", "default": "", "help": help, "auto": False}


def _seed(key, default, modes=("fixed", "increment", "random"), mode="fixed"):
    return [
        {"key": key, "label": "Seed", "type": "seed", "default": default, "min": 0, "max": MAX_SEED, "step": 1,
         "help": "The same seed and settings reproduce the same result.", "auto": False},
        _choice(key + "_mode", "Seed after each run", mode, list(modes), "Keep the seed, count up, or pick a new one every run."),
    ]


SIZES = [256, 384, 512, 640, 768, 896, 1024]

GROUPS = [
    {"id": "llm", "title": "Chat model", "note": "Qwen, used by the CAD agent and for writing image briefs.", "fields": [
        _num("temperature", "Temperature", 0.2, 0.0, 2.0, 0.05, "Higher is more inventive, lower is more predictable."),
        _num("brief_temperature", "Brief temperature", 0.3, 0.0, 2.0, 0.05, "Temperature used when writing the Flux image brief."),
        _num("max_turns", "Max turns", 10, 1, 40, 1, "How many model and tool rounds one request may take."),
        _num("max_tokens", "Max reply tokens", None, 128, 16384, 128, "Cap on the length of each reply.", auto=True),
        _num("top_p", "Top P", None, 0.05, 1.0, 0.05, "Limits word choice to the most likely set.", auto=True),
        _num("top_k", "Top K", None, 1, 200, 1, "Limits word choice to this many candidates.", auto=True, local=True),
        _num("repeat_penalty", "Repeat penalty", None, 0.8, 2.0, 0.05, "Above 1 discourages repeated wording.", auto=True, local=True),
        {"key": "llm_seed", "label": "Seed", "type": "seed", "default": None, "min": 0, "max": MAX_SEED, "step": 1,
         "help": "Fixes sampling so replies can be reproduced.", "auto": True},
        _num("timeout", "Timeout (s)", 180, 30, 900, 30, "How long to wait for one reply."),
        _num("retries", "Retries", 2, 0, 5, 1, "How often a failed CAD turn is retried."),
        _text("system_extra", "Extra instructions", "Added to the CAD agent's instructions on every request."),
    ]},
    {"id": "image", "title": "Flux image", "note": "FLUX.1 schnell is tuned for about 4 steps.", "fields": [
        _choice("width", "Width", None, SIZES, "Image width in pixels. Auto is 512 in developer mode and 768 otherwise. TripoSR then conditions on 512.", auto=True),
        _choice("height", "Height", None, SIZES, "Image height in pixels.", auto=True),
        _num("steps", "Steps", 4, 1, 30, 1, "Sampling steps for new images."),
        _num("cfg", "CFG", 1.0, 1.0, 8.0, 0.1, "Above 1 enables true guidance and the negative prompt, at about twice the time."),
        _num("img2img_steps", "Redraft steps", 10, 2, 40, 1, "Sampling steps when revising a selected image. At the default denoise this keeps about four Flux steps."),
        _num("denoise", "Denoise", 0.4, 0.1, 1.0, 0.01, "How much a redraft may change the selected image. 0.40 keeps identity, silhouette, background and lighting unless the revision asks otherwise."),
        *_seed("seed", 42, mode="increment"),
        _text("negative", "Negative prompt", "Things to avoid. Only used when CFG is above 1."),
        _text("style", "Prompt prefix", "Replaces the built-in studio prompt placed before your description."),
    ]},
    {"id": "recon", "title": "3D reconstruction", "note": "Mesh detail in the 3D step sets the default resolution.", "fields": [
        _num("triposr_resolution", "TripoSR grid", None, 64, 640, 32, "Marching cubes resolution. Overrides mesh detail. Above 512 uses a lot of memory.", auto=True),
        _num("foreground_ratio", "Foreground ratio", 0.85, 0.5, 1.0, 0.01, "How much of the frame the object fills for TripoSR."),
        _choice("chunk_size", "Chunk size", None, [1024, 2048, 4096, 8192, 16384], "Smaller chunks save GPU memory but run slower.", auto=True),
    ]},
    {"id": "parts", "title": "PartCrafter", "note": "More tokens and deeper grids cost GPU memory and time.", "fields": [
        _num("steps", "Steps", 50, 10, 100, 1, "Sampling steps."),
        _num("cfg", "CFG", 7.0, 1.0, 15.0, 0.5, "How closely the parts follow the image."),
        _choice("tokens", "Tokens per part", None, [512, 1024, 1536, 2048], "Detail budget for each part.", auto=True),
        _choice("octree", "Grid resolution", None, [256, 512, 1024], "Surface extraction grid.", auto=True),
        *_seed("seed", 0, ("fixed", "random")),
    ]},
    {"id": "joints", "title": "Joints", "note": "Geometry used when building joint drafts.", "fields": [
        _num("clearance", "Clearance (mm)", 0.25, 0.1, 0.6, 0.05, "Gap between moving joint surfaces."),
        _num("density", "Solid density (g/cm³)", 1.24, 0.1, 10., 0.01, "Effective density for gravity and torque estimates."),
        _num("holding_torque", "Holding capacity (N·mm)", 0, 0, 100000, 1, "Measured joint limit. Zero reports moments without judging capacity."),
        _num("build_faces", "Faces per part", 60000, 10000, 200000, 10000, "Triangle budget for each built part."),
    ]},
]
FIELDS = {g["id"]: {f["key"]: f for f in g["fields"]} for g in GROUPS}

PRESETS = {
    "Draft": {"llm": {"max_turns": 6}, "image": {"width": 512, "height": 512, "steps": 4},
              "recon": {"triposr_resolution": 256}, "parts": {"steps": 25, "tokens": 1024, "octree": 256}},
    "Balanced": {},
    "Quality": {"llm": {"max_turns": 16}, "image": {"width": 1024, "height": 1024, "steps": 6, "img2img_steps": 12},
                "recon": {"triposr_resolution": 512},
                "parts": {"steps": 60, "tokens": 2048, "octree": 1024}, "joints": {"build_faces": 120000}},
}


def path():
    override = os.environ.get("U1_SETTINGS", "").strip()
    if override:
        return Path(override)
    return Path(os.environ.get("U1_ROOT") or Path(__file__).resolve().parent) / "data" / "u1-settings.json"


def clean(field, value):
    """Validate one value. Returns None when it means 'use the default'."""
    if value is None or value == "" or value == "auto":
        return None
    kind = field["type"]
    if kind == "text":
        return " ".join(str(value).split())[:800] or None
    if kind == "choice":
        for option in field["options"]:
            if str(option) == str(value):
                return option
        raise ValueError(f"{field['label']} must be one of {', '.join(map(str, field['options']))}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field['label']} must be a number") from None
    if not math.isfinite(number) or not field["min"] <= number <= field["max"]:
        raise ValueError(f"{field['label']} must be between {field['min']} and {field['max']}")
    return round(number, 3) if kind == "float" else int(round(number))


def overrides(group=None):
    """Stored user choices, revalidated on read. Bad or missing data yields {}."""
    try:
        raw = json.loads(path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    out = {}
    for gid, fields in FIELDS.items():
        values = raw.get(gid) if isinstance(raw, dict) else None
        kept = {}
        for key, value in (values.items() if isinstance(values, dict) else ()):
            if key in fields:
                try:
                    value = clean(fields[key], value)
                except ValueError:
                    continue
                if value is not None:
                    kept[key] = value
        out[gid] = kept
    return out if group is None else out[group]


def get(group, key):
    """Effective value: the user's choice or the built-in default."""
    return overrides(group).get(key, FIELDS[group][key]["default"])


def save(changes, replace=False):
    """Merge (or replace) settings. Raises ValueError before writing anything invalid."""
    current = {g: {} for g in FIELDS} if replace else overrides()
    for gid, values in (changes or {}).items():
        if gid not in FIELDS or not isinstance(values, dict):
            raise ValueError(f"Unknown settings group '{gid}'")
        for key, value in values.items():
            field = FIELDS[gid].get(key)
            if not field:
                raise ValueError(f"Unknown setting '{key}'")
            value = clean(field, value)
            if value is None or value == field["default"]:
                current[gid].pop(key, None)
            else:
                current[gid][key] = value
    target = path()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps({g: v for g, v in current.items() if v}, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    return current


def describe():
    return {"groups": GROUPS, "values": overrides(), "presets": list(PRESETS)}


def pick_seed(group, key, fallback=None, advance=False):
    """Choose a seed for this run according to its mode."""
    chosen = overrides(group)
    fields = FIELDS[group]
    mode = chosen.get(key + "_mode", fields[key + "_mode"]["default"])
    base = chosen.get(key, fields[key]["default"])
    if mode == "random":
        return random.randint(0, MAX_SEED)
    if mode == "increment" and advance and fallback is not None:
        return (int(fallback) + 1) % MAX_SEED
    return base


def llm_params(purpose="chat", remote=False):
    """Sampling arguments for an OpenAI-compatible chat request."""
    chosen = overrides("llm")
    if purpose == "brief":
        params = {"temperature": chosen.get("brief_temperature", 0.3)}
    elif purpose == "json":
        params = {"temperature": chosen.get("temperature", 0.1)}
    else:
        params = {"temperature": chosen.get("temperature", 0.2)}
    for key, name in (("max_tokens", "max_tokens"), ("top_p", "top_p"), ("top_k", "top_k"),
                      ("repeat_penalty", "repeat_penalty"), ("llm_seed", "seed")):
        # top_k and repeat_penalty are llama.cpp extensions that hosted APIs reject.
        if key in chosen and not (remote and FIELDS["llm"][key].get("local")):
            params[name] = chosen[key]
    return params
