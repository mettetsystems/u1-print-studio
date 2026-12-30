"""Developer-mode defaults for smaller local models."""
import os


def enabled():
    return os.environ.get("U1_DEV", "").strip().lower() in {"1", "true", "yes", "dev"}


def image_size():
    raw = os.environ.get("U1_IMAGE_SIZE", "").strip()
    if raw.isdigit():
        return max(256, min(896, int(raw)))
    return 512 if enabled() else 896


def clamp_mesh_detail(value, default=384):
    try:
        detail = int(value)
    except (TypeError, ValueError):
        detail = int(default)
    allowed = (128, 256, 384, 512)
    if detail in allowed:
        return detail
    return min(allowed, key=lambda item: abs(item - detail))


def clamp_draft_count(value, default=3):
    try:
        count = int(value)
    except (TypeError, ValueError):
        count = int(default)
    return max(1, min(6, count))


def draft_count():
    raw = os.environ.get("U1_DRAFT_COUNT", "").strip()
    if raw.isdigit():
        return clamp_draft_count(raw)
    return 3


def llama_ctx():
    raw = os.environ.get("U1_LLAMA_CTX", "").strip()
    if raw.isdigit():
        return raw
    return "8192"


def chat_alias():
    return "Qwen2.5-7B-Instruct" if enabled() else "Qwen3-32B-Q4_K_M"
