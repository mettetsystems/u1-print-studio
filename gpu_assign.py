"""Assign local NVIDIA GPUs for the image, reconstruction and PartCrafter stages.

Role
----
This module is the hardware map for the GPU pipeline. It queries
nvidia-smi, ranks cards by VRAM, and decides whether the studio can run
text-to-image plus 3D reconstruction or must stay on the code-to-3D path.

How it is started
-----------------
It is a library. `python3 gpu_assign.py` prints the current assignment as
JSON. `make test-pipeline` imports it through test_pipeline.py. The pod
launcher (pod/model_boot.py) uses find_5090() and list_gpus() when
deciding whether to start Qwen3-32B locally.

How it connects
---------------
mini_pipeline.py calls assign(), route() and visible() for every stage.
pod/agent.py and pod/graph.py call route() and sufficient() when choosing
the modeling path. CUDA_VISIBLE_DEVICES, when set to a single UUID or
index, pins every stage to that card. Memory values are megabytes as
reported by nvidia-smi.
"""
import os
import subprocess


def list_gpus():
    """Query nvidia-smi for installed NVIDIA cards.

    Inputs: none.
    Outputs: list of dicts {index, name, uuid, memory_mb}. Empty list if
    nvidia-smi is missing or fails.
    Side effects: runs nvidia-smi.
    Units: memory_mb is total VRAM in megabytes (the "MiB" token is dropped).
    """
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,uuid,memory.total", "--format=csv,noheader"],
            text=True, timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in raw.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) < 4:
            continue
        # csv field looks like "32607 MiB"; take the integer prefix.
        try:
            memory = int(parts[3].split()[0])
        except (IndexError, ValueError):
            continue
        gpus.append({"index": parts[0], "name": parts[1], "uuid": parts[2], "memory_mb": memory})
    return gpus


def assign(gpus=None):
    """Map pipeline stages onto GPUs, largest VRAM first.

    Inputs: optional gpus list in the list_gpus() shape. None queries the
    machine.
    Outputs: dict with image, recon, parts (gpu dicts or None) and gpus.
    Side effects: may call list_gpus().
    """
    gpus = list(gpus if gpus is not None else list_gpus())
    if not gpus:
        return {"image": None, "recon": None, "parts": None, "gpus": []}
    ranked = sorted(gpus, key=lambda gpu: gpu["memory_mb"], reverse=True)
    primary = ranked[0]
    # With one card, reconstruction shares it. With two, the smaller card
    # (typically the RTX 2070) runs TripoSR at lower mesh detail.
    secondary = ranked[1] if len(ranked) > 1 else primary
    forced = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if forced and "," not in forced:
        # A single UUID or index pins every stage. A comma-separated list
        # is left alone so the ranking above still applies.
        chosen = next((gpu for gpu in gpus if gpu["uuid"] == forced or gpu["index"] == forced), primary)
        primary = secondary = chosen
    return {
        "image": primary,
        "recon": secondary,
        "parts": primary,
        "gpus": gpus,
    }


def visible(gpu):
    """CUDA_VISIBLE_DEVICES value for a stage.

    Inputs: gpu dict from assign(), or None.
    Outputs: the GPU UUID, or "" when no GPU was assigned.
    Side effects: none.
    """
    # UUID is stable across nvidia-smi index reshuffles.
    return gpu["uuid"] if gpu else ""


# Existing runtime docstring is kept; extra notes follow in comments.
def find_5090(gpus=None, minimum_mb=24000):
    """Return the RTX 5090 when it has enough VRAM for Qwen3-32B Q4_K_M."""
    # Inputs: optional gpus list; minimum_mb defaults to 24000 (24 GB),
    # matching the README check for make pod.
    # Outputs: gpu dict or None. Name match is a substring "5090".
    # Units: minimum_mb is megabytes of total VRAM.
    cards = list(gpus if gpus is not None else list_gpus())
    for gpu in cards:
        if "5090" in gpu["name"] and gpu["memory_mb"] >= minimum_mb:
            return gpu
    return None


def sufficient(gpus=None):
    """True when local VRAM can run text-to-image plus 3D reconstruction."""
    # Inputs: optional gpus list.
    # Outputs: bool. No cards => False.
    # Thresholds: a single card with >= 16000 MB, or a largest card of
    # >= 8000 MB plus a combined total of >= 20000 MB (5090 + 2070 case).
    # Units: megabytes.
    cards = list(gpus if gpus is not None else list_gpus())
    if not cards:
        return False
    largest = max(gpu["memory_mb"] for gpu in cards)
    total = sum(gpu["memory_mb"] for gpu in cards)
    return largest >= 16000 or (largest >= 8000 and total >= 20000)


def route(gpus=None, ready=False):
    """Choose text-image-3d versus code-3d from hardware and install state.

    Inputs: optional gpus list; ready is True when the GPU pipeline
    environments and weights exist (mini_pipeline.pipeline_ready()).
    Outputs: dict {path, hardware_ok, ready, reason, gpus}. path is
    "text-image-3d" only when hardware is sufficient AND ready; otherwise
    "code-3d".
    Side effects: may call list_gpus() through assign().
    """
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
