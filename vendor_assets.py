"""Offline checks for the studio host, build inputs and the resulting pod image."""
import argparse
import image_profiles
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
SERVERS = {"u1-cad", "u1-workspace", "blender", "freecad", "orca", "u1-photo"}


def present(path):
    return path.is_file() and path.stat().st_size > 0


def executable(path):
    return present(path) and os.access(path, os.X_OK)


def weights(folder):
    return any(present(p) for pattern in ("*.safetensors", "*.bin", "*.ckpt", "*.pth")
               for p in folder.rglob(pattern))


def configured_mounts(root):
    """Read only the two optional file volumes written by pod/install.sh."""
    manifest = root / "pod/pod.generated.yaml"
    if not manifest.is_file():
        return {}
    text = manifest.read_text().partition("\n  volumes:\n")[2]
    return dict(re.findall(r"- name: (orca|gguf)\s+hostPath:\s+path: ([^\n]+)", text))


def restore_orca_mount(root):
    """Upgrade only the legacy manifest layout emitted by the install wizard."""
    manifest = root / "pod/pod.generated.yaml"
    if not manifest.is_file():
        raise ValueError("No generated pod manifest. Run make install first.")
    text = manifest.read_text()
    if configured_mounts(root).get("orca"):
        return  # Preserve explicit native slicer and directory mounts.
    if re.search(r"(?m)^\s*- name: (orca|ORCA_BIN)\s*$|mountPath: /opt/orca", text):
        raise ValueError("Partial Orca configuration. Check pod/pod.generated.yaml or run make install.")
    folder = root / "vendor/orca"
    if not executable(folder / "AppRun"):
        raise ValueError("Missing executable vendor/orca/AppRun. Run make setup-orca or configure make install.")
    markers = ("  - name: studio", "    env:", "    volumeMounts:", "  volumes:")
    lines = text.splitlines()
    if any(lines.count(key) != 1 for key in markers) or [lines.index(k) for k in markers] != sorted(
            lines.index(k) for k in markers):
        raise ValueError("Unrecognized pod manifest. Review pod/pod.generated.yaml or run make install.")
    # Keep the wizard formatting used by run.sh. Insert after the headers so
    # existing sandbox settings, endpoints and optional model mounts stay intact.
    additions = {
        "    env:": "    - name: ORCA_BIN\n      value: /opt/orca/AppRun",
        "    volumeMounts:": "        - name: orca\n          mountPath: /opt/orca",
        "  volumes:": f"        - name: orca\n          hostPath:\n            path: {json.dumps(str(folder))}\n            type: Directory",
    }
    updated = "\n".join(line + ("\n" + additions[line] if line in additions else "") for line in lines) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=manifest.parent, delete=False) as handle:
        handle.write(updated)
    Path(handle.name).replace(manifest)
    print(f"Added {folder} at /opt/orca in {manifest.name}")


def valid_orca_mount(root, path):
    """Verify the studio container consumes this exact host volume and executable."""
    try:
        import yaml
    except ImportError:
        print("PyYAML is required for pod checks. Run make setup.", file=sys.stderr)
        return False
    try:
        spec = yaml.safe_load((root / "pod/pod.generated.yaml").read_text())["spec"]
        studio, = [c for c in spec["containers"] if c["name"] == "studio"]
        volume, = [v["hostPath"] for v in spec["volumes"] if v["name"] == "orca"]
        mount, = [m for m in studio["volumeMounts"] if m["name"] == "orca"]
        binary, = [e["value"] for e in studio["env"] if e["name"] == "ORCA_BIN"]
        if not path.is_absolute() or Path(volume["path"]) != path or "subPath" in mount:
            return False
        if path.is_dir():
            return (volume.get("type") == "Directory" and executable(path / "AppRun")
                    and mount["mountPath"] == "/opt/orca" and binary == "/opt/orca/AppRun")
        return (volume.get("type") == "File" and executable(path)
                and mount["mountPath"] == binary == "/opt/orca/orca-slicer")
    except (OSError, KeyError, ValueError, TypeError, yaml.YAMLError):
        return False


def check(mode, root=ROOT, require=()):
    image = mode == "image"
    required = set(require)
    failures = []
    seen = set()

    def report(name, ok, hint, mandatory=False, detail=""):
        seen.add(name)
        if ok:
            print(f"  OK        {name} {detail}")
        elif mandatory or name in required:
            failures.append(name)
            print(f"  MISSING   {name} — {hint}")
        else:
            print(f"  optional  {name} — {hint}")

    print(f"Vendor asset check ({mode})")
    manifest = root / "pod/mcp.json"
    try:
        entries = json.loads(manifest.read_text())["servers"]
        scripts = {row["name"]: row["command"][1] for row in entries}
    except (OSError, ValueError, IndexError, TypeError, KeyError):
        scripts = {}
    for name in sorted(SERVERS | scripts.keys()):
        report("mcp-" + name, name in scripts and present(root / scripts[name]), "restore pod/mcp.json and its scripts", True)
    for file in ("pod/entrypoint.sh", "pod/mcp_runtime.py", "pod/orca_runtime.py", "pod/health.js", "pod/health.css", "check_freecad_mcp.py", "image_profiles.py", ".agents/skills/u1-design-local/SKILL.md",
                 ".agents/skills/u1-design/humanoid.md"):
        report(file, present(root / file), "restore repository file", True)

    vendor = root / "vendor"
    models = root / "models"
    if image:
        report("python", sys.version_info[:2] == (3, 11), "use the Python 3.11 base image", True)
        for name, commands in (("blender", ("blender",)), ("freecad", ("freecadcmd", "FreeCADCmd", "freecad")),
                               ("llama-server", ("llama-server",))):
            binary = next((shutil.which(cmd) for cmd in commands if shutil.which(cmd)), None)
            report(name, bool(binary), "check pod/Containerfile packages", True, binary or "")
        report("orca", bool(shutil.which("orca-slicer")), "optional runtime mount /opt/orca/orca-slicer")
    else:
        report("python", executable(root / ".cad/bin/python") or bool(shutil.which("python3.11"))
               or any(executable(p) for p in (vendor / "python").rglob("python3.11")), "make setup-python", mode == "setup")
        report("cad", executable(root / ".cad/bin/python"), "make setup", mode == "setup")
        report("blender", bool(shutil.which("blender")) or (present(vendor / "roxy-blender/bpy/__init__.so")
               and executable(root / ".cad/bin/python")), "make setup-blender")
        report("freecad", any(executable(vendor / "freecad/usr/bin" / name) or shutil.which(name)
               for name in ("freecadcmd", "FreeCADCmd", "freecad", "FreeCAD")), "make setup-freecad")
        from pod.orca_runtime import orca_bin
        orca = orca_bin(root)
        report("orca", bool(orca) and orca != "com.orcaslicer.OrcaSlicer", "make setup-orca", mode == "build", orca or "")
        if mode == "build":
            report("container", present(root / "pod/Containerfile"), "restore pod/Containerfile", True)
            mounts = configured_mounts(root)
            for key, env in (("orca", "ORCA_BIN"), ("gguf", "U1_MODEL_GGUF")):
                paths = {p for p in (mounts.get(key), os.getenv(env) if key == "gguf" else None) if p}
                for raw in paths:
                    path = Path(raw.strip().strip('"'))
                    valid = valid_orca_mount(root, path) if key == "orca" else present(path)
                    report("mount-" + key, valid, f"invalid mount for {path}, check hostPath, volumeMounts and environment or run make install", True, str(path))
            if not mounts.get("orca"):
                report("mount-orca", False, "run make pod-mounts for an older installation or make install for a new one", True)
        print("Host GPU components (never copied into the image)")
        report("triposr", all(present(root / f) for f in ("vendor/TripoSR/run.py", "vendor/TripoSR/tsr/system.py",
               "models/TripoSR/model.ckpt", "models/TripoSR/config.yaml")) and executable(root / ".venv/bin/python"),
               "make setup-image")
        part = vendor / "PartCrafter"
        report("partcrafter", present(part / "scripts/inference_partcrafter.py") and
               executable(root / ".partcrafter/bin/python") and weights(part / "pretrained_weights/PartCrafter"),
               "make setup-partcrafter")
        report("rmbg", weights(part / "pretrained_weights/RMBG-1.4"), "check optional RMBG-1.4 weights and symlink")
        report("trellis", present(vendor / "TRELLIS.2/trellis2/__init__.py") and
               executable(root / ".trellis/bin/python") and weights(models / "TRELLIS.2-4B"), "make setup-trellis")
        report("trellis-helpers", all(weights(models / name) for name in ("dinov3", "RMBG-2.0", "TRELLIS-image-large")),
               "check TRELLIS helper weights")
        report("flux", executable(root / ".text/bin/python"), "make setup-text", detail="runtime only")
        report("flux-weights", image_profiles.installed(image_profiles.resolve("auto")[0]), "stage the configured Diffusers model for offline use")
        report("klein-4b", image_profiles.installed(image_profiles.KLEIN), "make setup-profile PROFILE=balanced")
        report("klein-9b", image_profiles.installed(image_profiles.QUALITY), "make setup-profile PROFILE=quality")
        report("vllm", executable(root / ".vllm/bin/vllm"), "make setup-vllm")
        from pod.model_boot import find_dev_gguf, find_qwen_gguf
        report("qwen", bool(find_qwen_gguf()), "stage the chat GGUF or configure a hosted endpoint")
        report("qwen-dev", bool(find_dev_gguf()), "stage the developer GGUF for make pod-dev")
        known = {"python", "roxy-config", "roxy-blender", "freecad", "orca", "TripoSR", "PartCrafter", "TRELLIS.2"}
        if vendor.is_dir():
            for child in sorted(vendor.iterdir()):
                if child.name not in known:
                    print(f"  untracked vendor/{child.name} (no validation rule)")
    for name in sorted(required - seen):
        report(name, False, "unknown asset name", True)
    if failures:
        print("Failed vendor checks: " + ", ".join(failures), file=sys.stderr)
    return not failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("host", "setup", "build", "image", "pod-mounts"))
    args = parser.parse_args()
    if args.mode == "pod-mounts":
        try:
            restore_orca_mount(ROOT)
        except (OSError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc
        raise SystemExit(0)
    required = os.getenv("U1_REQUIRED_ASSETS", "").replace(",", " ").split()
    raise SystemExit(0 if check(args.mode, require=required) else 1)
