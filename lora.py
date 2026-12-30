"""Local Flux LoRA files for genre-specific drafts.

Role
----
This module lists, sanitizes and resolves .safetensors LoRA files that
Flux can load on top of the base checkpoint. Uploads are renamed to a
safe stem; lookups never follow a path outside the two library folders.

How it is started
-----------------
It is a library. image_service.py imports list_loras, lora_scale,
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

import os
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
    Outputs: list of dicts {name, path, bytes}. path is relative to ROOT.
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
            items.append({
                "name": path.name,
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
            })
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


def lora_trigger(value):
    """Normalize an optional trigger phrase prepended to the Flux prompt.

    Inputs: value (str or None).
    Outputs: whitespace-collapsed str, at most 120 characters.
    Side effects: none.
    """
    return " ".join(str(value or "").split())[:120]
