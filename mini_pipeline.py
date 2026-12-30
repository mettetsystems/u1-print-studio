"""Local image → 3D → PartCrafter parts. Joints come later in Agentic CAD. No printer control."""
import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

from asset_names import generation_stem, next_generation_folder, project_folder
from gpu_assign import assign, route, visible
from u1_dev import clamp_draft_count, clamp_mesh_detail, draft_count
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


def generate_image(prompt, dest, gpu, seed=42, lora="", lora_scale=1.0, lora_trigger="", image="", strength=0.62, hold=False, draft=0, drafts=0):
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
        "draft": int(draft or 0),
        "drafts": int(drafts or 0),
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
        return reconstruct_trellis(filename, longest_mm, folder, gpu, resolution)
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
            "--mc-resolution", str(clamp_mesh_detail(resolution)),
            "--chunk-size", "2048" if clamp_mesh_detail(resolution) >= 384 else "8192",
            "--output-dir", str(recon_dir),
        ], cwd=ROOT / "vendor/TripoSR", stdout=stream, stderr=subprocess.STDOUT, env=merged_env)
    if result.returncode:
        raise RuntimeError(f"Stage failed. See {log}")
    import trimesh
    mesh = trimesh.load(str(folder / "recon/0/mesh.obj"), force="mesh")
    report = export(mesh, longest_mm, folder)
    report["backend"] = "triposr"
    report["mesh_detail"] = clamp_mesh_detail(resolution)
    detail_path, preview_path = name_preview(folder, report["mesh_detail"], report["file"])
    report["file"] = str(detail_path)
    report["preview"] = str(preview_path)
    return report


def reconstruct_trellis(filename, longest_mm, folder, gpu, resolution=384):
    python = ROOT / ".trellis/bin/python"
    if not python.is_file() or not trellis_ready():
        raise RuntimeError("Run make setup-trellis first")
    from gpu_coord import occupy
    photo = photo_source(filename)
    dest = folder / f"{generation_stem(folder)}-preview.stl"
    log = folder / "recon.log"
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = visible(gpu)
    with occupy("recon"):
        with log.open("a", encoding="utf-8") as stream:
            result = subprocess.run(
                [str(python), str(ROOT / "trellis_recon.py"), str(photo), str(dest), "--mm", str(longest_mm), "--resolution", str(clamp_mesh_detail(resolution))],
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
        report["mesh_detail"] = clamp_mesh_detail(resolution)
        detail_path, preview_path = name_preview(folder, report["mesh_detail"], dest)
        report["file"] = str(detail_path)
        report["preview"] = str(preview_path)
        return report


def partcrafter_detail(resolution):
    detail = clamp_mesh_detail(resolution)
    if detail <= 128:
        return {"num_tokens": 1024, "dense_octree_depth": 8, "hierarchical_octree_depth": 9}
    if detail <= 256:
        return {"num_tokens": 1536, "dense_octree_depth": 8, "hierarchical_octree_depth": 9}
    if detail <= 384:
        return {"num_tokens": 2048, "dense_octree_depth": 8, "hierarchical_octree_depth": 9}
    return {"num_tokens": 2048, "dense_octree_depth": 9, "hierarchical_octree_depth": 10}


def craft_parts(image_path, num_parts, folder, gpu, resolution=384):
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
        "--num_tokens", str(partcrafter_detail(resolution)["num_tokens"]),
        "--dense_octree_depth", str(partcrafter_detail(resolution)["dense_octree_depth"]),
        "--hierarchical_octree_depth", str(partcrafter_detail(resolution)["hierarchical_octree_depth"]),
    ]
    merged_env = os.environ.copy()
    merged_env.update(env)
    merged_env["PYTHONPATH"] = str(vendor) + ((":" + merged_env["PYTHONPATH"]) if merged_env.get("PYTHONPATH") else "")
    with occupy("parts"):
        with (folder / "parts.log").open("a", encoding="utf-8") as stream:
            result = subprocess.run(args, cwd=vendor, stdout=stream, stderr=subprocess.STDOUT, env=merged_env)
        if result.returncode:
            raise RuntimeError(f"Stage failed. See {folder / 'parts.log'}")
        produced = out / "kit"
        if not produced.is_dir():
            produced = out
        return produced


def export_part_stls(part_dir, longest_mm, folder, resolution=384):
    """Write plain part STLs that share one Z-up frame. Joints are added later in Agentic CAD."""
    import numpy as np
    import trimesh
    paths = sorted(part_dir.glob("part_*.glb")) + sorted(part_dir.glob("part_*.stl"))
    loaded = []
    for path in paths:
        mesh = trimesh.load(str(path), force="mesh")
        if mesh.is_empty or len(mesh.faces) < 4:
            continue  # PartCrafter writes a dummy triangle when a part fails to decode.
        if path.suffix == ".glb":
            # glTF is Y-up. Stand the parts upright with Z up.
            mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        loaded.append(mesh)
    if not loaded:
        raise RuntimeError("PartCrafter wrote no part meshes")
    origin = np.min([mesh.bounds[0] for mesh in loaded], axis=0)
    extents = np.max([mesh.bounds[1] for mesh in loaded], axis=0) - origin
    scale = longest_mm / max(float(extents.max()), 1e-6)
    stem = generation_stem(folder)
    exported = []
    for index, mesh in enumerate(loaded):
        mesh.apply_translation(-origin)
        mesh.apply_scale(scale)
        path = folder / f"{stem}-part_{index:02}.stl"
        mesh.export(str(path))
        exported.append(str(path))
    assembled_path = folder / f"{stem}-assembled.stl"
    trimesh.util.concatenate(loaded).export(str(assembled_path))
    return exported, assembled_path, loaded


def project_outputs(job_id="", project_name=""):
    return project_folder(job_id, project_name)


def name_preview(folder, resolution, source_path):
    folder = Path(folder)
    preview_path = folder / f"{generation_stem(folder)}-preview.stl"
    source_path = Path(source_path)
    if source_path.resolve() != preview_path.resolve():
        source_path.replace(preview_path)
    return preview_path, preview_path


def stage_folder(report, stage):
    """Give a repeated stage, or one from an older id-named folder, the next numbered generation."""
    folder = Path(report["folder"]) if report.get("folder") else None
    job_id = report.get("job_id") or ""
    stages = report.get("stages") or {}
    used = stage in stages or (stage == "recon" and "parts" in stages)
    if folder is not None and (not job_id or (report.get("generation") and not used)):
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    if not job_id:
        folder = project_outputs() / uuid4().hex
        folder.mkdir(parents=True)
        return folder
    folder, generation = next_generation_folder(job_id, report.get("project_name") or "")
    report["folder"], report["generation"] = str(folder), generation
    return folder


def draft_reference(prompt, seed=42, count=None, lora="", lora_scale=1.0, lora_trigger="", job_id="", image="", strength=0.62, hold=False, project_name=""):
    count = draft_count() if count is None else clamp_draft_count(count)
    if not (ROOT / ".text/bin/python").is_file():
        raise RuntimeError("Run make setup-text first")
    if job_id:
        folder, generation = next_generation_folder(job_id, project_name)
    else:
        folder = project_outputs() / uuid4().hex
        folder.mkdir(parents=True)
        generation = 0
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
            draft=index + 1,
            drafts=max(1, int(count)),
        )
        images.append(str(image_path))
    report = {
        "folder": str(folder),
        "generation": generation,
        "job_id": job_id,
        "project_name": project_name or "",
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


def approved_image(report):
    image_info = ((report or {}).get("stages") or {}).get("image") or {}
    image_path = Path(image_info.get("file") or "")
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    if not image_path.is_file():
        raise RuntimeError("Approve a Flux draft before reconstruction")
    return image_path


def reconstruct_pipeline(report, longest_mm=100, resolution=384, recon_backend="triposr"):
    chosen = status()["route"]
    if chosen["path"] != "text-image-3d":
        raise RuntimeError(chosen["reason"])
    image_path = approved_image(report)
    gpus = assign()
    report = dict(report)
    report["stages"] = dict(report.get("stages") or {})
    folder = stage_folder(report, "recon")
    report["folder"] = str(folder)
    report["stages"].pop("parts", None)
    report["gpus"] = gpus
    report["recon_backend"] = recon_backend or "triposr"
    resolution = clamp_mesh_detail(resolution)
    report["mesh_detail"] = resolution
    high_detail = report["recon_backend"] != "trellis" and resolution >= 384
    recon_gpu = gpus["image"] if report["recon_backend"] == "trellis" or high_detail else gpus["recon"]
    if high_detail:
        from gpu_coord import occupy
        with occupy("recon"):
            recon = reconstruct(str(image_path), longest_mm, resolution, folder, recon_gpu, report["recon_backend"])
    else:
        recon = reconstruct(str(image_path), longest_mm, resolution, folder, recon_gpu, report["recon_backend"])
    report["stages"]["recon"] = recon
    (folder / "pipeline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def craft_pipeline(report, longest_mm=100, num_parts=9, resolution=384):
    if not 1 <= int(num_parts) <= 16:
        raise ValueError("Use 1 to 16 parts")
    chosen = status()["route"]
    if chosen["path"] != "text-image-3d":
        raise RuntimeError(chosen["reason"])
    image_path = approved_image(report)
    recon = ((report or {}).get("stages") or {}).get("recon") or {}
    recon_file = Path(recon.get("file") or "")
    if not recon_file.is_absolute():
        recon_file = ROOT / recon_file
    if not recon_file.is_file():
        raise RuntimeError("Review the reconstructed mesh before PartCrafter")
    gpus = assign()
    report = dict(report)
    report["stages"] = dict(report.get("stages") or {})
    folder = stage_folder(report, "parts")
    report["folder"] = str(folder)
    report["gpus"] = gpus
    resolution = clamp_mesh_detail(resolution or report.get("mesh_detail") or 384)
    report["mesh_detail"] = resolution
    parts_dir = craft_parts(image_path, int(num_parts), folder, gpus["parts"], resolution)
    part_files, assembled, _ = export_part_stls(parts_dir, longest_mm, folder, resolution)
    report["stages"]["parts"] = {
        "files": part_files,
        "assembled": str(assembled),
        "requested": int(num_parts),
        "up_axis": "z",
        "note": "PartCrafter made the initial parts. Joints are added in the first Agentic CAD draft.",
    }
    (folder / "pipeline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def finish_pipeline(report, longest_mm=100, resolution=384, num_parts=9, recon_backend="triposr"):
    report = reconstruct_pipeline(report, longest_mm=longest_mm, resolution=resolution, recon_backend=recon_backend)
    return craft_pipeline(report, longest_mm=longest_mm, num_parts=num_parts, resolution=resolution)


def run_pipeline(prompt, longest_mm=100, resolution=384, num_parts=9, filename="", job_id="", project_name=""):
    if not 1 <= int(num_parts) <= 16:
        raise ValueError("Use 1 to 16 parts")
    chosen = status()["route"]
    if chosen["path"] != "text-image-3d":
        raise RuntimeError(chosen["reason"])
    if job_id:
        folder, generation = next_generation_folder(job_id, project_name)
    else:
        folder = project_outputs() / uuid4().hex
        folder.mkdir(parents=True)
        generation = 0
    gpus = assign()
    report = {"folder": str(folder), "generation": generation, "project_name": project_name or "", "gpus": gpus, "stages": {}, "job_id": job_id}
    image_name = filename
    if not image_name:
        image_name = folder.name + ".png"
        image_path = folder / image_name if job_id else ROOT / "inputs" / image_name
        generate_image(prompt, image_path, gpus["image"])
        report["stages"]["image"] = {"file": str(image_path), "gpu": gpus["image"]}
    else:
        image_path = photo_source(image_name)
        report["stages"]["image"] = {"file": str(image_path), "reused": True}

    report = reconstruct_pipeline(report, longest_mm=longest_mm, resolution=resolution, recon_backend="triposr")
    return craft_pipeline(report, longest_mm=longest_mm, num_parts=num_parts, resolution=resolution)


if __name__ == "__main__":
    if sys.argv[1:] == ["--status"]:
        print(json.dumps(status(), indent=2))
    elif sys.argv[1:] == ["--test"]:
        import tempfile
        import trimesh
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            trimesh.creation.box(extents=[1, 2, 1]).export(str(src / "part_00.glb"))
            files, assembled, meshes = export_part_stls(src, 100, Path(tmp))
            assert len(files) == 1 and abs(meshes[0].extents[2] - 100) < 0.01
        print("Part export checks passed")
    else:
        prompt = " ".join(sys.argv[1:]).strip() or "a small owl figurine with a flat base"
        print(json.dumps(run_pipeline(prompt), indent=2))
