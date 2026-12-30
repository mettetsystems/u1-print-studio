"""Local image → 3D → PartCrafter parts → printable joints. No printer control."""
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from gpu_assign import assign, route, visible
from u1_dev import clamp_draft_count, draft_count
from pipeline import ROOT, export, source


def photo_source(name_or_path):
    raw = Path(str(name_or_path or ""))
    if raw.is_absolute() or len(raw.parts) > 1:
        target = raw if raw.is_absolute() else (ROOT / raw)
        target = target.resolve()
        try:
            rel = target.relative_to(ROOT)
        except ValueError as exc:
            raise ValueError("Use a PNG or JPEG under inputs/ or outputs/") from exc
        if (not rel.parts or rel.parts[0] not in {"inputs", "outputs"}
                or target.suffix.lower() not in {".png", ".jpg", ".jpeg"}
                or not target.is_file() or target.is_symlink()):
            raise ValueError("Use a PNG or JPEG under inputs/ or outputs/")
        return target
    return source(raw.name)
from prompts import image_prompt


def python311():
    helper = ROOT / "python311.sh"
    if helper.is_file():
        result = subprocess.run(["bash", str(helper)], capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
    return sys.executable


def triposr_ready():
    return (ROOT / ".venv/bin/python").is_file() and (ROOT / "models/TripoSR/model.ckpt").is_file()


def trellis_ready():
    weights = ROOT / "models" / "TRELLIS.2-4B"
    site = ROOT / ".trellis/lib/python3.11/site-packages"
    runtime_ok = (site / "nvdiffrast").is_dir() and (
        (site / "cumesh").is_dir() or (site / "o_voxel").is_dir() or any(site.glob("o_voxel*"))
    )
    return (
        (ROOT / ".trellis/bin/python").is_file()
        and (ROOT / "vendor/TRELLIS.2").is_dir()
        and weights.exists()
        and any(weights.rglob("*.safetensors"))
        and runtime_ok
    )


def pipeline_ready():
    return (
        (ROOT / ".text/bin/python").is_file()
        and (triposr_ready() or trellis_ready())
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
        "recon_env": triposr_ready(),
        "trellis_env": trellis_ready(),
        "recon_backends": [name for name, ok in (("triposr", triposr_ready()), ("trellis", trellis_ready())) if ok],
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


def generate_image(prompt, dest, gpu, seed=42, lora="", lora_scale=1.0, lora_trigger="", image="", strength=0.62, hold=False):
    python = ROOT / ".text/bin/python"
    if not python.is_file():
        raise RuntimeError("Run make setup-text first")
    dest = Path(dest)
    payload = json.dumps({
        "prompt": prompt,
        "filename": dest.name,
        "path": str(dest.relative_to(ROOT)) if dest.is_absolute() and ROOT in dest.parents else dest.name,
        "system": None,
        "seed": int(seed),
        "lora": lora or "",
        "lora_scale": float(lora_scale if lora_scale is not None else 1.0),
        "lora_trigger": lora_trigger or "",
        "image": image or "",
        "strength": float(strength if strength is not None else 0.62),
        "hold": bool(hold),
    }).encode()
    try:
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen
        req = Request(image_endpoint() + "/generate", data=payload, method="POST",
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=1200) as response:
            data = json.loads(response.read().decode())
        if data.get("error"):
            raise RuntimeError(data["error"])
        return Path(data["file"])
    except RuntimeError:
        raise
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error") or detail
        except json.JSONDecodeError:
            pass
        raise RuntimeError(detail or f"Image endpoint failed with HTTP {exc.code}") from exc
    except URLError:
        if lora or image:
            raise
        env = {
            "CUDA_VISIBLE_DEVICES": visible(gpu),
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "0"),
            "U1_IMAGE_BACKEND": os.environ.get("U1_IMAGE_BACKEND", "diffusers"),
        }
        log = dest.parent / "image.log"
        _run([str(python), str(ROOT / "reference.py"), image_prompt(prompt), str(dest)], log, env)
        return dest


def reconstruct(filename, longest_mm, resolution, folder, gpu, backend="triposr"):
    backend = (backend or "triposr").strip().lower()
    if backend == "trellis":
        return reconstruct_trellis(filename, longest_mm, folder, gpu)
    python = ROOT / ".venv/bin/python"
    if not python.is_file():
        raise RuntimeError("Run make setup-image first")
    env = {"CUDA_VISIBLE_DEVICES": visible(gpu)}
    log = folder / "recon.log"
    photo = photo_source(filename)
    recon_dir = folder / "recon"
    recon_dir.mkdir(parents=True, exist_ok=True)
    merged_env = os.environ.copy()
    merged_env.update(env)
    cuda_home = os.environ.get("CUDA_HOME") or str(Path.home() / "MobyAI-NVMe/runtimes/cuda-13.4.3")
    if (Path(cuda_home) / "lib").is_dir():
        merged_env["LD_LIBRARY_PATH"] = str(Path(cuda_home) / "lib") + ":" + merged_env.get("LD_LIBRARY_PATH", "")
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
    report = export(mesh, longest_mm, folder)
    report["backend"] = "triposr"
    return report


def reconstruct_trellis(filename, longest_mm, folder, gpu):
    python = ROOT / ".trellis/bin/python"
    if not python.is_file() or not trellis_ready():
        raise RuntimeError("Run make setup-trellis first")
    from gpu_coord import occupy
    photo = photo_source(filename)
    dest = folder / "preview.stl"
    log = folder / "recon.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = visible(gpu)
    with occupy("recon"):
        with log.open("a", encoding="utf-8") as stream:
            result = subprocess.run(
                [str(python), str(ROOT / "trellis_recon.py"), str(photo), str(dest), "--mm", str(longest_mm)],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
            )
        if result.returncode:
            raise RuntimeError(f"Stage failed. See {log}")
        report_path = dest.with_suffix(".json")
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {"file": str(dest)}
        report["backend"] = "trellis"
        return report


def craft_parts(image_path, num_parts, folder, gpu):
    python = ROOT / ".partcrafter/bin/python"
    weights = ROOT / "models/PartCrafter"
    vendor = ROOT / "vendor/PartCrafter"
    if not python.is_file() or not vendor.is_dir():
        raise RuntimeError("Run make setup-partcrafter first")
    from gpu_coord import occupy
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
    with occupy("parts"):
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


def project_outputs(job_id=""):
    key = str(job_id or "").strip()
    folder = ROOT / "outputs" / key if key else ROOT / "outputs"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def draft_reference(prompt, seed=42, count=None, lora="", lora_scale=1.0, lora_trigger="", job_id="", image="", strength=0.62, hold=False):
    count = draft_count() if count is None else clamp_draft_count(count)
    if not (ROOT / ".text/bin/python").is_file():
        raise RuntimeError("Run make setup-text first")
    folder = project_outputs(job_id) / uuid4().hex
    folder.mkdir(parents=True)
    gpus = assign()
    images = []
    for index in range(max(1, int(count))):
        image_name = f"{folder.name}-{index + 1}.png"
        image_path = folder / image_name if job_id else ROOT / "inputs" / image_name
        generate_image(
            prompt,
            image_path,
            gpus["image"],
            seed=int(seed) + index,
            lora=lora,
            lora_scale=lora_scale,
            lora_trigger=lora_trigger,
            image=image,
            strength=strength,
            hold=hold,
        )
        images.append(str(image_path))
    report = {
        "folder": str(folder),
        "gpus": gpus,
        "brief": prompt,
        "seed": int(seed),
        "lora": lora or "",
        "lora_scale": float(lora_scale if lora_scale is not None else 1.0),
        "lora_trigger": lora_trigger or "",
        "stages": {
            "image": {
                "file": images[0],
                "files": images,
                "gpu": gpus["image"],
                "brief": prompt,
                "lora": lora or "",
                "lora_scale": float(lora_scale if lora_scale is not None else 1.0),
                "source_image": image or "",
            }
        },
    }
    (folder / "pipeline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def finish_pipeline(report, longest_mm=100, resolution=256, num_parts=3, joint="ball", recon_backend="triposr"):
    if not 1 <= int(num_parts) <= 8:
        raise ValueError("Use 1 to 8 parts")
    if joint not in {"ball", "pivot", "snap"}:
        raise ValueError("Joint must be ball, pivot or snap")
    chosen = status()["route"]
    if chosen["path"] != "text-image-3d":
        raise RuntimeError(chosen["reason"])
    image_info = ((report or {}).get("stages") or {}).get("image") or {}
    image_path = Path(image_info.get("file") or "")
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    if not image_path.is_file():
        raise RuntimeError("Approve a Flux draft before reconstruction")
    folder = Path(report.get("folder") or (project_outputs(report.get("job_id") or "") / uuid4().hex))
    folder.mkdir(parents=True, exist_ok=True)
    gpus = assign()
    report = dict(report)
    report["gpus"] = gpus
    report["recon_backend"] = recon_backend or "triposr"
    report.setdefault("stages", {})
    image_name = image_path.name
    recon_gpu = gpus["image"] if report["recon_backend"] == "trellis" else gpus["recon"]
    try:
        recon = reconstruct(str(image_path), longest_mm, resolution, folder, recon_gpu, report["recon_backend"])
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


def run_pipeline(prompt, longest_mm=100, resolution=256, num_parts=3, joint="ball", filename="", job_id=""):
    if not 1 <= int(num_parts) <= 8:
        raise ValueError("Use 1 to 8 parts")
    if joint not in {"ball", "pivot", "snap"}:
        raise ValueError("Joint must be ball, pivot or snap")
    chosen = status()["route"]
    if chosen["path"] != "text-image-3d":
        raise RuntimeError(chosen["reason"])
    folder = project_outputs(job_id) / uuid4().hex
    folder.mkdir(parents=True)
    gpus = assign()
    report = {"folder": str(folder), "gpus": gpus, "stages": {}, "job_id": job_id}
    image_name = filename
    if not image_name:
        image_name = folder.name + ".png"
        image_path = folder / image_name if job_id else ROOT / "inputs" / image_name
        generate_image(prompt, image_path, gpus["image"])
        report["stages"]["image"] = {"file": str(image_path), "gpu": gpus["image"]}
    else:
        image_path = photo_source(image_name)
        report["stages"]["image"] = {"file": str(image_path), "reused": True}

    try:
        recon = reconstruct(str(image_path), longest_mm, resolution, folder, gpus["recon"])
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
