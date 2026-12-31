"""Developer-mode defaults for smaller local models.

Role
----
This module is the single place that reads the developer-mode environment
flags and clamps the numeric knobs the rest of the studio shares: Flux
draft size, mesh detail, draft count, llama.cpp context, and the chat
model alias. Callers import the helpers; they do not parse U1_* flags
themselves.

How it is started
-----------------
It is a library. `make pod-dev` sets U1_DEV=1 (and usually U1_IMAGE_SIZE
and U1_DRAFT_COUNT) before starting the pod. `make test-pipeline` imports
it from test_pipeline.py. No process is launched from this file.

How it connects
---------------
image_service.py uses image_size() for Diffusers width/height.
mini_pipeline.py uses clamp_mesh_detail(), clamp_draft_count() and
draft_count() before reconstruction, PartCrafter and Flux drafts.
pod/model_boot.py uses enabled(), chat_alias() and llama_ctx() when
choosing Qwen2.5-7B-Instruct versus Qwen3-32B-Q4_K_M.
pod/artifacts.py reuses the same clamp helpers when the UI stores a
project's draft and mesh settings.
"""
import os


def enabled():
    """True when U1_DEV is one of 1/true/yes/dev (case-insensitive).

    Inputs: none; reads os.environ["U1_DEV"].
    Outputs: bool.
    Side effects: none.
    """
    # Empty or unset U1_DEV is production mode. The accepted tokens are
    # the same ones pod/run.sh and the tests use.
    return os.environ.get("U1_DEV", "").strip().lower() in {"1", "true", "yes", "dev"}


def image_size():
    """Flux square draft size in pixels.

    Inputs: none; U1_IMAGE_SIZE overrides, otherwise developer mode picks 512
    and production picks 768.
    Outputs: int in [256, 1024].
    Side effects: none.
    Units: pixels on each side of the square PNG.
    """
    raw = os.environ.get("U1_IMAGE_SIZE", "").strip()
    if raw.isdigit():
        # Clamp so a typo cannot request a 4k draft or a tiny thumbnail.
        # 1024 matches the Quality preset; TripoSR still conditions at 512.
        return max(256, min(1024, int(raw)))
    # 512 keeps Flux drafts small enough to sit beside a rebuild. 768 is
    # 1.5x TripoSR's 512 conditioner: enough extra pixels for a clean
    # silhouette after background removal, without the 896 or 1024 jump.
    return 512 if enabled() else 768


def clamp_mesh_detail(value, default=384):
    """Snap a requested mesh detail onto the four supported levels.

    Inputs: value (any, usually int or str); default used when value is not
    an integer.
    Outputs: one of 128, 256, 384, 512.
    Side effects: none.
    Units: marching-cubes / TRELLIS / PartCrafter detail, not millimetres.
    """
    try:
        detail = int(value)
    except (TypeError, ValueError):
        detail = int(default)
    allowed = (128, 256, 384, 512)
    if detail in allowed:
        return detail
    # Nearest allowed level, so 400 becomes 384 and 100 becomes 128.
    return min(allowed, key=lambda item: abs(item - detail))


def clamp_draft_count(value, default=3):
    """Clamp the Flux draft count to the UI range 1..6.

    Inputs: value (any); default used when value is not an integer.
    Outputs: int in [1, 6].
    Side effects: none.
    """
    try:
        count = int(value)
    except (TypeError, ValueError):
        count = int(default)
    # The Draft count scaler in the studio only offers 1 to 6 images.
    return max(1, min(6, count))


def draft_count():
    """Default number of Flux drafts for a prompt.

    Inputs: none; U1_DRAFT_COUNT overrides when it is all digits.
    Outputs: int in [1, 6], default 3.
    Side effects: none.
    """
    raw = os.environ.get("U1_DRAFT_COUNT", "").strip()
    if raw.isdigit():
        return clamp_draft_count(raw)
    # README: each prompt writes 3 draft images unless the scaler changes it.
    return 3


def llama_ctx():
    """llama.cpp context size as a string for the launch command.

    Inputs: none; U1_LLAMA_CTX overrides when it is all digits.
    Outputs: str of a positive integer, default "8192".
    Side effects: none.
    Units: tokens.
    """
    raw = os.environ.get("U1_LLAMA_CTX", "").strip()
    if raw.isdigit():
        return raw
    return "8192"


def chat_alias():
    """Human-readable chat model name for the current mode.

    Inputs: none; depends on enabled().
    Outputs: "Qwen2.5-7B-Instruct" in developer mode, else
    "Qwen3-32B-Q4_K_M".
    Side effects: none.
    """
    # pod-dev starts the smaller on-disk 7B model; production uses the 32B
    # Q4_K_M file when an RTX 5090 is present.
    return "Qwen2.5-7B-Instruct" if enabled() else "Qwen3-32B-Q4_K_M"
