"""Local Flux LoRA files for genre-specific drafts."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("U1_ROOT", Path(__file__).resolve().parent)).resolve()
LORA_DIRS = ("inputs/loras", "models/loras")
LORA_LIMIT = 512 * 1024 * 1024


def lora_roots():
    return [(ROOT / name).resolve() for name in LORA_DIRS]


def list_loras():
    items = []
    seen = set()
    for folder in lora_roots():
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.safetensors")):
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
    raw = Path(str(name or "")).name
    stem = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in Path(raw).stem).strip("._")
    if not stem:
        stem = "lora"
    if Path(raw).suffix.lower() != ".safetensors":
        raise ValueError("Upload a .safetensors LoRA file")
    return stem[:80] + ".safetensors"


def resolve_lora(name):
    raw = Path(str(name or "")).name
    if not raw:
        raise ValueError("Choose a LoRA file")
    if Path(raw).suffix.lower() != ".safetensors":
        raise ValueError("LoRA files must be .safetensors")
    for folder in lora_roots():
        target = (folder / raw).resolve()
        if folder == target.parent and target.is_file():
            return target
    raise FileNotFoundError(f"LoRA not found: {raw}")


def lora_scale(value):
    scale = 1.0 if value in (None, "") else float(value)
    if not 0.0 <= scale <= 2.0:
        raise ValueError("LoRA strength must be between 0 and 2")
    return scale


def lora_trigger(value):
    return " ".join(str(value or "").split())[:120]
