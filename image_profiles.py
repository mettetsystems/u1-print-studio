"""Host-side image profiles and explicit weight staging. No GPU imports at startup."""
import os
from pathlib import Path

SCHNELL = "black-forest-labs/FLUX.1-schnell"
KLEIN = "black-forest-labs/FLUX.2-klein-4B"
QUALITY = "black-forest-labs/FLUX.2-klein-9B"
PROFILES = {"fast": (KLEIN, 512), "balanced": (KLEIN, 1024),
            "quality": (QUALITY, 1024), "legacy": (SCHNELL, 1024)}


def resolve(profile):
    if profile == "auto":
        return os.environ.get("U1_IMAGE_MODEL") or SCHNELL, None
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError("Unknown image profile")
    return PROFILES[profile]


def installed(model):
    """Look only at the active cached revision or an explicit local directory."""
    local = Path(model).expanduser()
    if not local.is_dir():
        home = Path(os.getenv("HF_HOME", Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface"))
        cache = Path(os.getenv("HF_HUB_CACHE", home / "hub"))
        repo = cache / ("models--" + model.replace("/", "--"))
        try:
            revision = (repo / "refs/main").read_text().strip()
        except OSError:
            return False
        local = repo / "snapshots" / revision
    components = ["transformer", "vae", "text_encoder"]
    if model not in (KLEIN, QUALITY):
        components.append("text_encoder_2")
    return (local / "model_index.json").is_file() and all(
        any(p.is_file() and p.stat().st_size for suffix in ("*.safetensors", "*.bin")
            for p in (local / component).glob(suffix)) for component in components)


def available():
    models = {model for model, _ in PROFILES.values()}
    ready = {model for model in models if installed(model)}
    return [name for name, (model, _) in PROFILES.items() if model in ready]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=PROFILES)
    profile = parser.parse_args().profile
    model, _ = resolve(profile)
    if profile == "quality":
        print("Klein 9B uses the FLUX non-commercial license. Check your access on Hugging Face.", flush=True)
    from huggingface_hub import snapshot_download
    snapshot_download(model, allow_patterns=["model_index.json", "scheduler/*", "text_encoder*/*",
                                             "tokenizer*/*", "transformer/*", "vae/*"])
    if not installed(model):
        raise SystemExit("Incomplete image model cache for " + model)
    print("Staged", model)
