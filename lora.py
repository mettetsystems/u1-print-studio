"""Local Flux LoRA files for genre-specific drafts.

Role
----
This module lists, sanitizes and resolves .safetensors LoRA files that
Flux can load on top of the selected checkpoint. Uploads are renamed to a
safe stem; lookups never follow a path outside the two library folders.
check_lora() matches a file to Schnell, Klein 4B or Klein 9B from its
filename, metadata and tensor layout before Diffusers loads it.

How it is started
-----------------
It is a library. image_service.py imports list_loras, check_lora, lora_scale,
lora_trigger and resolve_lora. pod/app.py lists LoRAs and uses
LORA_LIMIT plus safe_lora_name() when the UI uploads a file.
pod/artifacts.py reuses the scale, trigger and name helpers when a
project stores its LoRA choice.

How it connects
---------------
Library folders are inputs/loras (user uploads) and models/loras
(installed weights), relative to U1_ROOT or this file's directory.
image_service.apply_lora() loads the resolved path through Diffusers.
LoRA drafts always use the local Diffusers loader, not vLLM.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

# U1_ROOT lets tests point the library at a temporary tree.
ROOT = Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parent)).resolve()
# Search order: user uploads first, then installed weights. list_loras()
# keeps the first file of a given basename.
LORA_DIRS = ("inputs/loras", "models/loras")
# Upload cap used by the pod UI (512 MiB). This module defines the limit;
# the size check itself lives in the caller.
LORA_LIMIT = 512 * 1024 * 1024


def lora_roots():
    """Absolute library directories, in search order.

    Inputs: none.
    Outputs: list of resolved Path objects (may not exist yet).
    Side effects: none.
    """
    return [(ROOT / name).resolve() for name in LORA_DIRS]


def list_loras():
    """Inventory of unique .safetensors files in the library folders.

    Inputs: none.
    Outputs: list of dicts {name, path, bytes, family}. path is relative to ROOT.
    Duplicate basenames keep the first folder's file.
    Side effects: reads the filesystem.
    Units: bytes is the file size in bytes.
    """
    items = []
    seen = set()
    for folder in lora_roots():
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.safetensors")):
            # Skip directories that happen to match the glob, and skip a
            # basename already taken from an earlier library folder.
            if not path.is_file() or path.name in seen:
                continue
            seen.add(path.name)
            item = {
                "name": path.name,
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
            }
            try:
                item["family"] = inspect_lora(path)["family"]
            except (OSError, ValueError, json.JSONDecodeError):
                item["family"] = ""
            items.append(item)
    return items


def safe_lora_name(name):
    """Turn an upload filename into a local .safetensors basename.

    Inputs: name (str or path-like). Directory components are stripped.
    Outputs: "<stem>.safetensors" with stem limited to 80 characters.
    Side effects: none. Raises ValueError if the suffix is not .safetensors.
    """
    raw = Path(str(name or "")).name
    # Keep letters, digits, dot, underscore and hyphen; everything else
    # becomes underscore so "Genre Style.safetensors" is a safe filename.
    stem = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in Path(raw).stem).strip("._")
    if not stem:
        stem = "lora"
    if Path(raw).suffix.lower() != ".safetensors":
        raise ValueError("Upload a .safetensors LoRA file")
    return stem[:80] + ".safetensors"


def resolve_lora(name):
    """Find a LoRA by basename inside the library folders.

    Inputs: name (str). Only the basename is used, so "../x.safetensors"
    cannot escape the library.
    Outputs: resolved Path to an existing file.
    Side effects: none. Raises ValueError for a missing/wrong suffix, or
    FileNotFoundError if no library folder contains that basename.
    """
    raw = Path(str(name or "")).name
    if not raw:
        raise ValueError("Choose a LoRA file")
    if Path(raw).suffix.lower() != ".safetensors":
        raise ValueError("LoRA files must be .safetensors")
    for folder in lora_roots():
        target = (folder / raw).resolve()
        # folder == target.parent rejects a symlink that resolves outside
        # the library directory.
        if folder == target.parent and target.is_file():
            return target
    raise FileNotFoundError(f"LoRA not found: {raw}")


def lora_scale(value):
    """Clamp LoRA strength to the Diffusers range the UI exposes.

    Inputs: value (number, str, None or "").
    Outputs: float in [0.0, 2.0]. None and "" become 1.0.
    Side effects: none. Raises ValueError outside the range.
    """
    scale = 1.0 if value in (None, "") else float(value)
    if not 0.0 <= scale <= 2.0:
        raise ValueError("LoRA strength must be between 0 and 2")
    return scale


# Distilled inference checkpoints. LoRAs do not need "base" in the name.
# Klein 4B and 9B differ by transformer depth, so each size has its own family.
MODEL_FAMILY = {
    "black-forest-labs/FLUX.1-schnell": "schnell",
    "black-forest-labs/FLUX.2-klein-4B": "klein4b",
    "black-forest-labs/FLUX.2-klein-9B": "klein9b",
}
FAMILY_LAYOUT = {
    "schnell": {"layers": 19, "single": 38, "joint": 4096, "hidden": 3072},
    "klein4b": {"layers": 5, "single": 20, "joint": 7680, "hidden": 3072},
    "klein9b": {"layers": 8, "single": 24, "joint": 12288, "hidden": 4096},
}


def _lora_header(path):
    """Read a safetensors JSON header without loading the tensors."""
    with Path(path).open("rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        if size <= 0 or size > 100_000_000:
            raise ValueError("LoRA header is not a safetensors file")
        return json.loads(handle.read(size))


def _name_family(name):
    text = Path(str(name or "")).stem.lower()
    if re.search(r"klein[-_]?9b|flux\.?2[-_]?klein[-_]?9b", text):
        return "klein9b"
    if re.search(r"klein[-_]?4b|flux\.?2[-_]?klein[-_]?4b", text):
        return "klein4b"
    if re.search(r"schnell|flux\.?1", text):
        return "schnell"
    return ""


def inspect_lora(path):
    """Classify a LoRA from its filename, metadata and tensor layout.

    Outputs: dict with family, tensor_family, name_family, candidates,
    layers, single and joint. Unknown files return an empty family.
    """
    path = Path(path)
    header = _lora_header(path)
    meta = header.pop("__metadata__", {}) or {}
    blob = " ".join(str(v) for v in meta.values()).lower()
    layers, singles, joints, hiddens = [], [], [], []
    for key, info in header.items():
        low = key.lower()
        match = re.search(r"transformer_blocks[._](\d+)", low)
        if match and "single" not in low:
            layers.append(int(match.group(1)))
        match = re.search(r"single_transformer_blocks[._](\d+)|single_blocks[._](\d+)", low)
        if match:
            singles.append(int(match.group(1) or match.group(2)))
        shape = info.get("shape") if isinstance(info, dict) else None
        dims = [int(v) for v in shape] if shape else []
        # 7680 and 12288 are Klein text widths. 4096 is Schnell's text width
        # and also Klein 9B's hidden width, so it is recorded separately.
        joints.extend(v for v in dims if v in {7680, 12288})
        if 4096 in dims:
            joints.append(4096)
        hiddens.extend(v for v in dims if v == 3072)
        if "lora_te2" in low or "text_encoder_2" in low:
            blob += " schnell"
    depth = (max(layers) + 1) if layers else 0
    single = (max(singles) + 1) if singles else 0
    widths = set(joints)
    joint = 0
    if 12288 in widths:
        joint = 12288
    elif 7680 in widths:
        joint = 7680
    elif 4096 in widths and (3072 in hiddens or depth > 8 or single > 24):
        joint = 4096
    hidden = 4096 if 4096 in widths and joint != 4096 else (3072 if 3072 in hiddens else 0)
    candidates = []
    for name, layout in FAMILY_LAYOUT.items():
        if depth and depth > layout["layers"]:
            continue
        if single and single > layout["single"]:
            continue
        if joint and joint != layout["joint"]:
            continue
        if hidden == 4096 and layout["hidden"] != 4096:
            continue
        candidates.append(name)
    family = ""
    if joint:
        family = next((name for name, layout in FAMILY_LAYOUT.items() if layout["joint"] == joint), "")
    elif hidden == 4096:
        family = "klein9b"
    elif depth == 19 or single == 38:
        family = "schnell"
    elif depth == 8 or single == 24:
        family = "klein9b"
    elif depth == 5 or single == 20:
        family = "klein4b"
    elif "schnell" in blob:
        family = "schnell"
    if family and family not in candidates:
        family = ""
    if not family and len(candidates) == 1 and (depth or single or joint or hidden):
        family = candidates[0]
    name_family = _name_family(path.name)
    return {
        "family": family or name_family or _name_family(blob),
        "tensor_family": family,
        "name_family": _name_family(path.name),
        "candidates": candidates,
        "layers": depth,
        "single": single,
        "joint": joint,
    }


def check_lora(name, model):
    """Accept a LoRA only when it matches the loaded base model family.

    Inputs: LoRA basename; model id currently selected by the image service.
    Outputs: resolved path.
    Side effects: reads the LoRA header. Raises ValueError on a mismatch.
    """
    path = resolve_lora(name)
    expected = MODEL_FAMILY.get(model, "")
    info = inspect_lora(path)
    labeled = info["name_family"]
    tensors = info["tensor_family"]
    if labeled and tensors and labeled != tensors:
        raise ValueError(f"{path.name} is labeled {labeled} but its weights look like {tensors}.")
    if labeled and info["candidates"] and labeled not in info["candidates"]:
        raise ValueError(f"{path.name} is labeled {labeled} but its weights do not fit that model.")
    found = labeled or tensors
    if not expected:
        raise ValueError(f"No LoRA checker for {model}")
    if not found:
        raise ValueError(f"Cannot tell which Flux model {path.name} belongs to. Rename it with schnell, klein4b or klein9b.")
    if found != expected:
        raise ValueError(f"{path.name} is a {found} LoRA. The loaded model needs a {expected} LoRA.")
    return path


def lora_trigger(value):
    """Normalize an optional trigger phrase prepended to the Flux prompt.

    Inputs: value (str or None).
    Outputs: whitespace-collapsed str, at most 120 characters.
    Side effects: none.
    """
    return " ".join(str(value or "").split())[:120]
