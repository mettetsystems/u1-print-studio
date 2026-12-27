"""Local image → 3D → PartCrafter parts → printable joints. No printer control."""
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from gpu_assign import assign, route, visible
from pipeline import ROOT, export, source
from prompts import image_prompt


def python311():
    helper = ROOT / "python311.sh"
    if helper.is_file():
        result = subprocess.run(["bash", str(helper)], capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
    return sys.executable


def pipeline_ready():
    return (
        (ROOT / ".text/bin/python").is_file()
        and (ROOT / ".venv/bin/python").is_file()
        and (ROOT / "models/TripoSR/model.ckpt").is_file()
        and (ROOT / ".partcrafter/bin/python").is_file()
        and (ROOT / "models/PartCrafter").is_dir()
    )


def status():
    gpus = assign()
    ready = pipeline_ready()
    return {
        "gpus": gpus,
        "route": route(gpus["gpus"], ready),
        "text_env": (ROOT / ".text/bin/python").is_file(),
        "recon_env": (ROOT / ".venv/bin/python").is_file() and (ROOT / "models/TripoSR/model.ckpt").is_file(),
        "partcrafter_env": (ROOT / ".partcrafter/bin/python").is_file(),
        "partcrafter_weights": (ROOT / "models/PartCrafter").is_dir(),
        "cad_env": (ROOT / ".cad/bin/python").is_file() or _has_manifold(),
        "vllm_env": (ROOT / ".vllm/bin/vllm").is_file(),
        "image": image_status(),
        "offline_note": "make install adds the GPU components when local VRAM is sufficient.",
    }


def image_status():
    try:
        from urllib.request import urlopen
        with urlopen(image_endpoint() + "/status", timeout=2) as response:
            return json.loads(response.read().decode())
    except Exception as exc:
        return {"service": False, "error": str(exc)[:200]}


def _has_manifold():
    try:
        import manifold3d  # noqa: F401
        import trimesh  # noqa: F401
        return True
    except ImportError:
        return False


def _run(args, log, env=None):
    merged = os.environ.copy()
    merged.update(env or {})
    merged.setdefault("HF_HUB_OFFLINE", os.environ.get("U1_OFFLINE", "0"))
    with log.open("a", encoding="utf-8") as stream:
        result = subprocess.run(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=merged)
    if result.returncode:
        raise RuntimeError(f"Stage failed. See {log}")


def image_endpoint():
    return os.environ.get("U1_IMAGE_URL", "http://127.0.0.1:47834")


def generate_image(prompt, dest, gpu):
    python = ROOT / ".text/bin/python"
    if not python.is_file():
        raise RuntimeError("Run make setup-text first")
    dest = Path(dest)
    payload = json.dumps({
        "prompt": prompt,
        "filename": dest.name,
        "system": None,
    }).encode()
    try:
        from urllib.request import Request, urlopen
        req = Request(image_endpoint() + "/generate", data=payload, method="POST",
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=600) as response:
            data = json.loads(response.read().decode())
        if data.get("error"):
            raise RuntimeError(data["error"])
        return Path(data["file"])
    except RuntimeError:
        raise
    except Exception:
        env = {"CUDA_VISIBLE_DEVICES": visible(gpu), "HF_HUB_OFFLINE": "0"}
        log = dest.parent / "image.log"
        _run([str(python), str(ROOT / "reference.py"), image_prompt(prompt), str(dest)], log, env)
        return dest


def reconstruct(filename, longest_mm, resolution, folder, gpu):
    python = ROOT / ".venv/bin/python"
    if not python.is_file():
        raise RuntimeError("Run make setup-image first")
    env = {"CUDA_VISIBLE_DEVICES": visible(gpu)}
    log = folder / "recon.log"
    photo = source(filename)
    recon_dir = folder / "recon"
    recon_dir.mkdir(parents=True, exist_ok=True)
    merged_env = os.environ.copy()
    merged_env.update(env)
    with log.open("a", encoding="utf-8") as stream:
        result = subprocess.run([
            str(python), "run.py", str(photo), "--device", "cuda:0",
            "--pretrained-model-name-or-path", str(ROOT / "models/TripoSR"),
            "--mc-resolution", str(resolution), "--output-dir", str(recon_dir),
        ], cwd=ROOT / "vendor/TripoSR", stdout=stream, stderr=subprocess.STDOUT, env=merged_env)
    if result.returncode:
        raise RuntimeError(f"Stage failed. See {log}")
    import trimesh
    mesh = trimesh.load(str(folder / "recon/0/mesh.obj"), force="mesh")
    return export(mesh, longest_mm, folder)


def craft_parts(image_path, num_parts, folder, gpu):
    python = ROOT / ".partcrafter/bin/python"
    weights = ROOT / "models/PartCrafter"
    vendor = ROOT / "vendor/PartCrafter"
    if not python.is_file() or not vendor.is_dir():
        raise RuntimeError("Run make setup-partcrafter first")
    out = folder / "parts"
    env = {
        "CUDA_VISIBLE_DEVICES": visible(gpu),
        "HF_HUB_OFFLINE": "1" if weights.is_dir() else "0",
    }
    args = [
        str(python), str(vendor / "scripts/inference_partcrafter.py"),
        "--image_path", str(image_path),
        "--num_parts", str(num_parts),
        "--output_dir", str(out),
        "--tag", "kit",
        "--rmbg",
    ]
    merged_env = os.environ.copy()
    merged_env.update(env)
    with (folder / "parts.log").open("a", encoding="utf-8") as stream:
        result = subprocess.run(args, cwd=vendor, stdout=stream, stderr=subprocess.STDOUT, env=merged_env)
    if result.returncode:
        raise RuntimeError(f"Stage failed. See {folder / 'parts.log'}")
    produced = out / "kit"
    if not produced.is_dir():
        produced = out
    return produced


def export_part_stls(part_dir, longest_mm, folder):
    import numpy as np
    import trimesh
    meshes = []
    paths = sorted(part_dir.glob("part_*.glb")) + sorted(part_dir.glob("part_*.stl"))
    if not paths:
        raise RuntimeError("PartCrafter wrote no part meshes")
    loaded = [trimesh.load(str(path), force="mesh") for path in paths]
    extents = np.max([mesh.bounds[1] for mesh in loaded], axis=0) - np.min([mesh.bounds[0] for mesh in loaded], axis=0)
    scale = longest_mm / max(float(extents.max()), 1e-6)
    origin = np.min([mesh.bounds[0] for mesh in loaded], axis=0)
    exported = []
    for index, mesh in enumerate(loaded):
        mesh = mesh.copy()
        mesh.apply_translation(-origin)
        mesh.apply_scale(scale)
        path = folder / f"part_{index:02}.stl"
        mesh.export(str(path))
        meshes.append(mesh)
        exported.append(str(path))
    assembled = trimesh.util.concatenate(meshes)
    assembled_path = folder / "assembled_parts.stl"
    assembled.export(str(assembled_path))
    return exported, assembled_path, meshes


def propose_joints(meshes, kind="ball"):
    import numpy as np
    joints = []
    for i, left in enumerate(meshes):
        for j, right in enumerate(meshes[i + 1 :], i + 1):
            try:
                closest_a, closest_b = _closest_points(left, right)
            except Exception:
                continue
            gap = float(np.linalg.norm(closest_a - closest_b))
            span = max(left.extents.max(), right.extents.max())
            if gap > max(4.0, 0.08 * span):
                continue
            center = ((closest_a + closest_b) / 2).tolist()
            joints.append({
                "parts": [i, j],
                "kind": kind,
                "center_mm": [round(v, 3) for v in center],
                "gap_mm": round(gap, 3),
            })
    return joints


def _closest_points(left, right):
    import numpy as np
    a = left.sample(800) if len(left.faces) else left.vertices
    b = right.sample(800) if len(right.faces) else right.vertices
    delta = a[:, None, :] - b[None, :, :]
    dist = np.linalg.norm(delta, axis=2)
    ia, ib = np.unravel_index(dist.argmin(), dist.shape)
    return a[ia], b[ib]


def cut_joints(mesh_path, joints, folder, clearance=0.25):
    python = ROOT / ".cad/bin/python"
    if not python.is_file():
        python = Path(sys.executable)
    cuts = []
    source_mesh = Path(mesh_path)
    for index, joint in enumerate(joints):
        out = folder / f"joint_{index:02}"
        x, y, z = joint["center_mm"]
        try:
            _run([
                str(python), str(ROOT / "joints.py"), str(source_mesh), joint["kind"],
                str(x), str(y), str(z), "--clearance", str(clearance), "--out", str(out),
            ], folder / "joints.log")
            cuts.append({"joint": joint, "out": str(out), "ok": True})
            source_mesh = out / "socket.stl" if (out / "socket.stl").is_file() else source_mesh
        except Exception as exc:
            cuts.append({"joint": joint, "ok": False, "error": str(exc)[:300]})
    return cuts


def run_pipeline(prompt, longest_mm=100, resolution=256, num_parts=3, joint="ball", filename=""):
    if not 1 <= int(num_parts) <= 8:
        raise ValueError("Use 1 to 8 parts")
    if joint not in {"ball", "pivot", "snap"}:
        raise ValueError("Joint must be ball, pivot or snap")
    chosen = status()["route"]
    if chosen["path"] != "text-image-3d":
        raise RuntimeError(chosen["reason"])
    folder = ROOT / "outputs" / uuid4().hex
    folder.mkdir(parents=True)
    gpus = assign()
    report = {"folder": str(folder), "gpus": gpus, "stages": {}}
    image_name = filename
    if not image_name:
        image_name = folder.name + ".png"
        image_path = ROOT / "inputs" / image_name
        generate_image(prompt, image_path, gpus["image"])
        report["stages"]["image"] = {"file": str(image_path), "gpu": gpus["image"]}
    else:
        image_path = source(image_name)
        report["stages"]["image"] = {"file": str(image_path), "reused": True}

    try:
        recon = reconstruct(image_name, longest_mm, resolution, folder, gpus["recon"])
        report["stages"]["recon"] = recon
    except Exception as exc:
        report["stages"]["recon"] = {"ok": False, "error": str(exc)[:400]}

    parts_dir = craft_parts(image_path, int(num_parts), folder, gpus["parts"])
    part_files, assembled, meshes = export_part_stls(parts_dir, longest_mm, folder)
    joints = propose_joints(meshes, joint)
    target = Path(report["stages"].get("recon", {}).get("file") or assembled)
    cuts = cut_joints(target, joints, folder) if joints else []
    report["stages"]["parts"] = {
        "files": part_files,
        "assembled": str(assembled),
        "joints": joints,
        "cuts": cuts,
        "note": "PartCrafter splits the object into parts. Printable connectors come from the local joint helper.",
    }
    (folder / "pipeline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    if sys.argv[1:] == ["--status"]:
        print(json.dumps(status(), indent=2))
    elif sys.argv[1:] == ["--test"]:
        import trimesh
        left = trimesh.creation.box(extents=[20, 20, 20])
        right = trimesh.creation.box(extents=[20, 20, 20])
        right.apply_translation([18, 0, 0])
        joints = propose_joints([left, right], "ball")
        assert joints and joints[0]["parts"] == [0, 1]
        print("Joint proposal checks passed")
    else:
        prompt = " ".join(sys.argv[1:]).strip() or "a small owl figurine with a flat base"
        print(json.dumps(run_pipeline(prompt), indent=2))
