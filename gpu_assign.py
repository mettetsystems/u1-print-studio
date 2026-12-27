"""Assign local NVIDIA GPUs for the image, reconstruction and PartCrafter stages."""
import os
import subprocess


def list_gpus():
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total", "--format=csv,noheader"],
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return []
    gpus = []
    for line in raw.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) < 4:
            continue
        memory = int(parts[3].split()[0])
        gpus.append({"index": parts[0], "name": parts[1], "uuid": parts[2], "memory_mb": memory})
    return gpus


def assign(gpus=None):
    gpus = list(gpus if gpus is not None else list_gpus())
    if not gpus:
        return {"image": None, "recon": None, "parts": None, "gpus": []}
    ranked = sorted(gpus, key=lambda gpu: gpu["memory_mb"], reverse=True)
    primary = ranked[0]
    secondary = ranked[1] if len(ranked) > 1 else primary
    forced = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if forced and "," not in forced:
        chosen = next((gpu for gpu in gpus if gpu["uuid"] == forced or gpu["index"] == forced), primary)
        primary = secondary = chosen
    return {
        "image": primary,
        "recon": secondary,
        "parts": primary,
        "gpus": gpus,
    }


def visible(gpu):
    return gpu["uuid"] if gpu else ""


def find_5090(gpus=None, minimum_mb=24000):
    """Return the RTX 5090 when it has enough VRAM for Qwen3-32B Q4_K_M."""
    cards = list(gpus if gpus is not None else list_gpus())
    for gpu in cards:
        if "5090" in gpu["name"] and gpu["memory_mb"] >= minimum_mb:
            return gpu
    return None


def sufficient(gpus=None):
    """True when local VRAM can run text-to-image plus 3D reconstruction."""
    cards = list(gpus if gpus is not None else list_gpus())
    if not cards:
        return False
    largest = max(gpu["memory_mb"] for gpu in cards)
    total = sum(gpu["memory_mb"] for gpu in cards)
    return largest >= 16000 or (largest >= 8000 and total >= 20000)


def route(gpus=None, ready=False):
    assignment = assign(gpus)
    hardware_ok = sufficient(assignment["gpus"])
    if hardware_ok and ready:
        path = "text-image-3d"
        reason = "Local VRAM is sufficient and the GPU pipeline is installed."
    elif hardware_ok:
        path = "code-3d"
        reason = "Local VRAM is sufficient, but the GPU pipeline is not installed yet. Use code-to-3D until make install finishes the GPU components."
    else:
        path = "code-3d"
        reason = "Local GPU resources are not sufficient for text-to-image-to-3D. Use the foundational model's code-to-3D path."
    return {
        "path": path,
        "hardware_ok": hardware_ok,
        "ready": bool(ready),
        "reason": reason,
        "gpus": assignment,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(assign(), indent=2))
