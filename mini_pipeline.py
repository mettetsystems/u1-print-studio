"""Local image → 3D → PartCrafter parts. Joints come later in Agentic CAD. No printer control.

Role
----
This is the in-process orchestrator for the GPU path: Flux draft,
TripoSR or TRELLIS reconstruction, then PartCrafter part STLs. It does
not serve HTTP; pipeline_service.py calls these functions from a worker
thread. Joints are intentionally left for Agentic CAD.

How it is started
-----------------
Library import from pipeline_service.py. CLI:
  python3 mini_pipeline.py --status
  python3 mini_pipeline.py --test          # make test-pipeline
  python3 mini_pipeline.py [prompt...]     # full run_pipeline()
Needs .text, TripoSR or TRELLIS, and PartCrafter environments for a
full run. Status works without them.

How it connects
---------------
gpu_assign.py chooses cards and the text-image-3d vs code-3d route.
u1_dev.py clamps draft count and mesh detail. asset_names.py names
project and generation folders. pipeline.py supplies ROOT, source() and
export(). prompts.image_prompt() wraps the Flux brief for the CLI
fallback. image_service.py is reached at U1_IMAGE_URL (default
http://127.0.0.1:47834). gpu_coord.occupy() serializes TRELLIS, high
detail TripoSR, and PartCrafter on the primary GPU. trellis_recon.py is
the TRELLIS worker.
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

import gen_settings
from stage_runtime import check_cancel, run_model, run_stage, timeout_for
from asset_names import generation_stem, next_generation_folder, project_folder
from gpu_assign import assign, route, visible
from u1_dev import clamp_draft_count, clamp_mesh_detail, draft_count
from pipeline import ROOT, export, source


def photo_source(name_or_path):
    """Resolve a reconstruction photo under inputs/ or outputs/.

    Inputs: name_or_path (str or Path). A bare filename is looked up in
    inputs/ via pipeline.source(). A relative or absolute path must
    resolve inside ROOT/inputs or ROOT/outputs.
    Outputs: resolved Path to an existing PNG or JPEG.
    Side effects: none. Raises ValueError for traversal, wrong suffix,
    missing file, or symlink.
    """
    raw = Path(str(name_or_path or ""))
    if raw.is_absolute() or len(raw.parts) > 1:
        target = raw if raw.is_absolute() else (ROOT / raw)
        target = target.resolve()
        try:
            rel = target.relative_to(ROOT)
        except ValueError as exc:
            raise ValueError("Use a PNG or JPEG under inputs/ or outputs/") from exc
        # First component must be inputs or outputs; reject symlinks so a
        # link cannot point at a file outside those trees.
        if (not rel.parts or rel.parts[0] not in {"inputs", "outputs"}
                or target.suffix.lower() not in {".png", ".jpg", ".jpeg"}
                or not target.is_file() or target.is_symlink()):
            raise ValueError("Use a PNG or JPEG under inputs/ or outputs/")
        return target
    return source(raw.name)
# Import sits after photo_source in the original module layout; leave it.
from prompts import image_prompt


def python311():
    """Interpreter path from python311.sh, or the current sys.executable.

    Inputs: none.
    Outputs: str path.
    Side effects: may run bash python311.sh.
    """
    helper = ROOT / "python311.sh"
    if helper.is_file():
        result = subprocess.run(["bash", str(helper)], capture_output=True, text=True)
        if result.returncode == 0:
            return result.stdout.strip()
    return sys.executable


def triposr_ready():
    """True when the TripoSR venv and checkpoint exist.

    Inputs: none.
    Outputs: bool.
    Side effects: filesystem checks only.
    """
    return (ROOT / ".venv/bin/python").is_file() and (ROOT / "models/TripoSR/model.ckpt").is_file()


def trellis_ready():
    """True when TRELLIS venv, vendor tree, weights and CUDA extensions exist.

    Inputs: none.
    Outputs: bool.
    Side effects: glob of .trellis site-packages for o_voxel*.
    """
    weights = ROOT / "models" / "TRELLIS.2-4B"
    site = ROOT / ".trellis/lib/python3.11/site-packages"
    # nvdiffrast plus either cumesh or o_voxel (directory or dist-info)
    # means the native reconstruction extensions were built.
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
    """True when Flux, at least one recon backend, and PartCrafter are installed.

    Inputs: none.
    Outputs: bool. Used as the ready flag for gpu_assign.route().
    Side effects: filesystem checks.
    """
    return (
        (ROOT / ".text/bin/python").is_file()
        and (triposr_ready() or trellis_ready())
        and (ROOT / ".partcrafter/bin/python").is_file()
        and (ROOT / "models/PartCrafter").is_dir()
    )


# ---------------------------------------------------------------------------
# Status and process helpers
# ---------------------------------------------------------------------------

def status():
    """Snapshot of GPU assignment, install flags and the image endpoint.

    Inputs: none.
    Outputs: dict consumed by pipeline_service GET /status and the studio
    status card. recon_backends lists installed reconstruction names.
    Side effects: nvidia-smi via assign(); HTTP GET to the image endpoint.
    """
    gpus = assign()
    ready = pipeline_ready()
    return {
        "gpus": gpus,
        "route": route(gpus["gpus"], ready),
        "text_env": (ROOT / ".text/bin/python").is_file(),
        "recon_env": triposr_ready(),
        "trellis_env": trellis_ready(),
        "recon_backends": ["triposr"] if triposr_ready() else [],
        "partcrafter_env": (ROOT / ".partcrafter/bin/python").is_file(),
        "partcrafter_weights": (ROOT / "models/PartCrafter").is_dir(),
        "cad_env": (ROOT / ".cad/bin/python").is_file() or _has_manifold(),
        "vllm_env": (ROOT / ".vllm/bin/vllm").is_file(),
        "image": image_status(),
        "offline_note": "make install adds the GPU components when local VRAM is sufficient.",
    }


def image_status():
    """GET the image endpoint /status, or a service:false error dict.

    Inputs: none.
    Outputs: parsed JSON, or {"service": False, "error": ...} truncated
    to 200 characters.
    Side effects: HTTP request with a 2 second timeout.
    """
    try:
        from urllib.request import urlopen
        with urlopen(image_endpoint() + "/status", timeout=2) as response:
            return json.loads(response.read().decode())
    except Exception as exc:
        return {"service": False, "error": str(exc)[:200]}


def _has_manifold():
    """True when manifold3d and trimesh import in this interpreter.

    Inputs: none.
    Outputs: bool. Used as a CAD-env fallback when .cad is missing.
    Side effects: import attempt.
    """
    try:
        import manifold3d  # noqa: F401
        import trimesh  # noqa: F401
        return True
    except ImportError:
        return False


def _run(args, log, env=None):
    """Run a stage subprocess, appending stdout/stderr to log.

    Inputs: args (argv list); log (Path); env (optional dict merged over
    os.environ).
    Outputs: none. Raises RuntimeError on non-zero exit.
    Side effects: subprocess; appends to log. Sets HF_HUB_OFFLINE from
    U1_OFFLINE when the caller did not already set HF_HUB_OFFLINE.
    """
    merged = os.environ.copy()
    merged.update(env or {})
    merged.setdefault("HF_HUB_OFFLINE", os.environ.get("U1_OFFLINE", "0"))
    with log.open("a", encoding="utf-8") as stream:
        result = run_stage("image", args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env=merged)
    if result.returncode:
        raise RuntimeError(f"Stage failed. See {log}")


def image_endpoint():
    """Loopback URL of the Flux image service.

    Inputs: none; U1_IMAGE_URL overrides the default.
    Outputs: str URL without a trailing path.
    Side effects: none.
    """
    return os.environ.get("U1_IMAGE_URL", "http://127.0.0.1:47834")


# ---------------------------------------------------------------------------
# Flux image generation
# ---------------------------------------------------------------------------

def generate_image(prompt, dest, gpu, seed=42, lora="", lora_scale=1.0, lora_trigger="", image="", strength=0.4, hold=False, draft=0, drafts=0, image_profile="auto", samples=None):
    """Ask the image endpoint for one Flux PNG, with a CLI fallback.

    Inputs: prompt; dest Path; gpu assignment dict; seed; optional LoRA
    name/scale/trigger; optional source image path for img2img; strength
    (img2img denoise, default 0.40); hold (keep Flux loaded); draft and
    drafts (1-based index and total, for progress).
    Outputs: Path to the written PNG.
    Side effects: HTTP POST /generate with a 1200 s timeout. On URLError
    without LoRA or source image, runs reference.py under .text. Requires
    .text/bin/python even when the endpoint is used.
    Units: strength is a 0..1 denoise fraction. lora_scale is 0..2.
    """
    python = ROOT / ".text/bin/python"
    if not python.is_file():
        raise RuntimeError("Run make setup-text first")
    dest = Path(dest)
    request_id = uuid4().hex
    payload = json.dumps({
        "request_id": request_id,
        "prompt": prompt,
        "filename": dest.name,
        "path": str(dest.relative_to(ROOT)) if dest.is_absolute() and ROOT in dest.parents else dest.name,
        "system": None,
        "seed": int(seed),
        "lora": lora or "",
        "lora_scale": float(lora_scale if lora_scale is not None else 1.0),
        "lora_trigger": lora_trigger or "",
        "image": image or "",
        "strength": float(strength if strength is not None else 0.4),
        "hold": bool(hold),
        "draft": int(draft or 0),
        "drafts": int(drafts or 0),
        "image_profile": image_profile,
    }).encode()
    try:
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen
        req = Request(image_endpoint() + "/generate", data=payload, method="POST",
                      headers={"Content-Type": "application/json"})
        box = {}

        def fetch():
            try:
                with urlopen(req, timeout=timeout_for("image")) as response:
                    box["data"] = json.loads(response.read().decode())
            except Exception as exc:
                box["error"] = exc

        worker = threading.Thread(target=fetch, daemon=True)
        worker.start()
        deadline = time.monotonic() + timeout_for("image")
        while worker.is_alive():
            try:
                check_cancel()
            except BaseException:
                try:
                    urlopen(Request(image_endpoint() + "/cancel", data=json.dumps({"request_id": request_id}).encode(), method="POST",
                                    headers={"Content-Type": "application/json"}), timeout=2)
                except Exception:
                    pass
                raise
            if time.monotonic() >= deadline:
                try:
                    urlopen(Request(image_endpoint() + "/cancel", data=json.dumps({"request_id": request_id}).encode(), method="POST",
                                    headers={"Content-Type": "application/json"}), timeout=2)
                except Exception:
                    pass
                raise TimeoutError(f"image timed out after {timeout_for('image')}s")
            worker.join(0.25)
        if "error" in box:
            raise box["error"]
        data = box.get("data") or {}
        if data.get("error"):
            raise RuntimeError(data["error"])
        if image_profile != "auto" and data.get("profile") != image_profile:
            raise RuntimeError("Image endpoint did not confirm the profile. Restart make image.")
        if samples is not None:
            samples.append({key: data.get(key) for key in ("model", "profile", "backend", "metrics")})
        return Path(data["file"])
    except RuntimeError:
        raise
    except HTTPError as exc:
        # Endpoint is up but rejected the job; surface its error body.
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error") or detail
        except json.JSONDecodeError:
            pass
        raise RuntimeError(detail or f"Image endpoint failed with HTTP {exc.code}") from exc
    except URLError:
        # Endpoint is down. LoRA and img2img need the live service.
        if image_profile != "auto":
            raise RuntimeError("Image endpoint unavailable. Start make image for this profile.")
        if lora or image:
            raise
        env = {
            "CUDA_VISIBLE_DEVICES": visible(gpu),
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "0"),
            "U1_IMAGE_BACKEND": os.environ.get("U1_IMAGE_BACKEND", "diffusers"),
        }
        log = dest.parent / "image.log"
        from gpu_coord import occupy
        with occupy("flux"):
            _run([str(python), str(ROOT / "reference.py"), image_prompt(prompt), str(dest)], log, env)
        return dest


# ---------------------------------------------------------------------------
# Reconstruction: TripoSR and TRELLIS
# ---------------------------------------------------------------------------

def triposr_grid(resolution):
    """Marching cubes resolution: the Settings override, else the mesh detail."""
    return gen_settings.overrides("recon").get("triposr_resolution") or clamp_mesh_detail(resolution)


def reconstruct(filename, longest_mm, resolution, folder, gpu, backend="triposr"):
    """Reconstruct an approved photo to a scaled preview STL.

    Inputs: filename (photo); longest_mm; resolution (mesh detail);
    folder (generation directory); gpu dict; backend "triposr" or
    "trellis".
    Outputs: report dict. TripoSR uses pipeline.export() then
    name_preview(); TRELLIS delegates to reconstruct_trellis().
    Side effects: CUDA subprocess; writes recon/, recon.log, STL, JSON.
    Units: longest_mm is millimetres. resolution is mesh detail.
    """
    backend = (backend or "triposr").strip().lower()
    # TRELLIS cannot load gated DINOv3/RMBG-2.0 helpers on this machine.
    # Ignore a TRELLIS request and keep the working TripoSR path.
    if backend == "trellis":
        backend = "triposr"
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
    grid = triposr_grid(resolution)
    chosen = gen_settings.overrides("recon")
    with log.open("a", encoding="utf-8") as stream:
        result = run_model("recon", [
            str(python), "run.py", str(photo), "--device", "cuda:0",
            "--pretrained-model-name-or-path", str(ROOT / "models/TripoSR"),
            "--mc-resolution", str(grid),
            "--foreground-ratio", str(chosen.get("foreground_ratio", 0.85)),
            # Denser grids use a smaller chunk so VRAM stays in range.
            "--chunk-size", str(chosen.get("chunk_size") or ("2048" if grid >= 384 else "8192")),
            "--output-dir", str(recon_dir),
        ], cwd=ROOT / "vendor/TripoSR", stdout=stream, env=merged_env)
    if result.returncode:
        raise RuntimeError(f"Stage failed. See {log}")
    import trimesh
    mesh = trimesh.load(str(folder / "recon/0/mesh.obj"), force="mesh")
    report = export(mesh, longest_mm, folder)
    report["backend"] = "triposr"
    report["mesh_detail"] = clamp_mesh_detail(resolution)
    report["grid"] = grid
    detail_path, preview_path = name_preview(folder, report["mesh_detail"], report["file"])
    report["file"] = str(detail_path)
    report["preview"] = str(preview_path)
    return report


def reconstruct_trellis(filename, longest_mm, folder, gpu, resolution=384):
    """Run trellis_recon.py under occupy("recon") and rename the preview.

    Inputs: same as reconstruct() without backend.
    Outputs: report dict with backend "trellis" and renamed file/preview.
    Side effects: claims the GPU; CUDA subprocess; writes recon.log, STL
    and JSON; name_preview() may rename the STL.
    Units: longest_mm millimetres; resolution mesh detail.
    """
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
            result = run_stage("recon",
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


# ---------------------------------------------------------------------------
# PartCrafter
# ---------------------------------------------------------------------------

def partcrafter_detail(resolution):
    """Map mesh detail onto PartCrafter token and octree depths.

    Inputs: resolution (mesh detail, clamped).
    Outputs: dict {num_tokens, dense_octree_depth, hierarchical_octree_depth}.
    Side effects: none.
    Units: tokens and octree depths are PartCrafter inference settings.
    """
    detail = clamp_mesh_detail(resolution)
    if detail <= 128:
        return {"num_tokens": 1024, "dense_octree_depth": 8, "hierarchical_octree_depth": 9}
    if detail <= 256:
        return {"num_tokens": 1536, "dense_octree_depth": 8, "hierarchical_octree_depth": 9}
    if detail <= 384:
        return {"num_tokens": 2048, "dense_octree_depth": 8, "hierarchical_octree_depth": 9}
    # 512 raises both octree depths for a denser part mesh.
    return {"num_tokens": 2048, "dense_octree_depth": 9, "hierarchical_octree_depth": 10}


def partcrafter_args(resolution):
    """PartCrafter CLI flags: mesh-detail defaults with Settings overrides on top."""
    chosen = gen_settings.overrides("parts")
    detail = dict(partcrafter_detail(resolution))
    if "tokens" in chosen:
        detail["num_tokens"] = chosen["tokens"]
    if "octree" in chosen:
        # The final grid is 2**depth cells; the dense pass runs one level coarser.
        depth = int(chosen["octree"]).bit_length() - 1
        detail.update(dense_octree_depth=depth - 1, hierarchical_octree_depth=depth)
    return {
        **detail,
        "num_inference_steps": chosen.get("steps", 50),
        "guidance_scale": chosen.get("cfg", 7.0),
        "seed": gen_settings.pick_seed("parts", "seed"),
    }


def craft_parts(image_path, num_parts, folder, gpu, resolution=384):
    """Run PartCrafter on the approved image and return the parts directory.

    Inputs: image_path; num_parts (caller already validated 1..16);
    folder; gpu dict; resolution.
    Outputs: Path to folder/parts/kit if that directory exists, else
    folder/parts.
    Side effects: occupy("parts"); subprocess; writes parts.log and GLB
    or STL parts. Sets HF_HUB_OFFLINE=1 when local weights exist.
    PYTHONPATH is prefixed with vendor/PartCrafter so the inference
    script can import its package.
    """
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
    cli = Path(args[1]).read_text(encoding="utf-8")
    for flag, value in partcrafter_args(resolution).items():
        if flag.endswith("_octree_depth") and f"--{flag}" not in cli:
            continue
        args += [f"--{flag}", str(value)]
    merged_env = os.environ.copy()
    merged_env.update(env)
    merged_env["PYTHONPATH"] = str(vendor) + ((":" + merged_env["PYTHONPATH"]) if merged_env.get("PYTHONPATH") else "")
    with occupy("parts"):
        with (folder / "parts.log").open("a", encoding="utf-8") as stream:
            result = run_model("parts", args, cwd=vendor, stdout=stream, env=merged_env)
        if result.returncode:
            raise RuntimeError(f"Stage failed. See {folder / 'parts.log'}")
        produced = out / "kit"
        if not produced.is_dir():
            produced = out
        return produced


def export_part_stls(part_dir, longest_mm, folder, resolution=384):
    """Write plain part STLs that share one Z-up frame. Joints are added later in Agentic CAD."""
    # Inputs: part_dir with part_*.glb / part_*.stl; longest_mm; folder;
    # resolution is accepted but unused (detail was applied at inference).
    # Outputs: (list of STL path strings, assembled Path, list of meshes).
    # Side effects: writes <stem>-part_NN.stl and <stem>-assembled.stl.
    # Units: longest_mm is millimetres. glTF Y-up is rotated to Z-up.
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
    # One shared origin and scale so assembled parts keep their relative
    # placement. Scale uses the longest axis of the combined bounds.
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


def part_boxes(files, meshes):
    """Measure one axis-aligned box per exported part and flag likely scraps.

    Inputs: STL paths and the matching millimetre meshes in the same order.
    Outputs: list of {file, min, max, size, center, volume_mm3, faces, useless, reason}.
    Side effects: none. Units: millimetres.
    """
    boxes = []
    volumes = []
    for mesh in meshes:
        extents = mesh.bounds[1] - mesh.bounds[0]
        volumes.append(float(max(extents[0], 0) * max(extents[1], 0) * max(extents[2], 0)))
    assembly = max((max(box) for box in (
        (mesh.bounds[1] - mesh.bounds[0]).tolist() for mesh in meshes
    )), default=1.0)
    largest = max(volumes) if volumes else 1.0
    for path, mesh, volume in zip(files, meshes, volumes):
        lo, hi = mesh.bounds
        size = (hi - lo).tolist()
        longest = max(size) if size else 0.0
        reasons = []
        if longest < 0.05 * max(assembly, 1e-6):
            reasons.append("longest side under 5% of the kit")
        if volume < 0.01 * max(largest, 1e-6):
            reasons.append("box volume under 1% of the largest part")
        if len(mesh.faces) < 12:
            reasons.append("too few triangles")
        boxes.append({
            "file": str(path),
            "min": [round(float(v), 3) for v in lo],
            "max": [round(float(v), 3) for v in hi],
            "size": [round(float(v), 3) for v in size],
            "center": [round(float(v), 3) for v in (lo + hi) / 2],
            "volume_mm3": round(volume, 3),
            "faces": int(len(mesh.faces)),
            "useless": bool(reasons),
            "reason": "; ".join(reasons),
        })
    return boxes


# ---------------------------------------------------------------------------
# Folders, drafts, and staged pipeline
# ---------------------------------------------------------------------------

def project_outputs(job_id="", project_name=""):
    """Alias for asset_names.project_folder().

    Inputs: job_id and project_name.
    Outputs: Path to outputs/ or the project's outputs folder.
    Side effects: may mkdir and write .project.
    """
    return project_folder(job_id, project_name)


def name_preview(folder, resolution, source_path):
    """Rename a reconstruction STL to <generation>-preview.stl.

    Inputs: folder; resolution (accepted, unused); source_path of the STL
    just written (preview.stl from TripoSR export, or the TRELLIS dest).
    Outputs: (preview_path, preview_path) — both entries are the same
    renamed path.
    Side effects: Path.replace() when source is not already the preview.
    """
    folder = Path(folder)
    preview_path = folder / f"{generation_stem(folder)}-preview.stl"
    source_path = Path(source_path)
    if source_path.resolve() != preview_path.resolve():
        source_path.replace(preview_path)
    return preview_path, preview_path


def stage_folder(report, stage):
    """Give a repeated stage, or one from an older id-named folder, the next numbered generation."""
    # Inputs: report dict (mutated when a new generation is allocated);
    # stage name "recon" or "parts".
    # Outputs: Path to the folder that should receive this stage's files.
    # Side effects: mkdir; may set report["folder"] and report["generation"].
    folder = Path(report["folder"]) if report.get("folder") else None
    job_id = report.get("job_id") or ""
    stages = report.get("stages") or {}
    # Repeating recon after parts, or repeating the same stage, needs a
    # new numbered folder so earlier files stay intact.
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


def draft_reference(prompt, seed=42, count=None, lora="", lora_scale=1.0, lora_trigger="", job_id="", image="", strength=0.4, hold=False, project_name="", image_profile="auto"):
    """Generate one or more Flux drafts and write pipeline.json.

    Inputs: prompt; seed (incremented per draft); count (None uses
    draft_count()); LoRA fields; job_id/project_name for numbered
    folders; optional source image and strength for img2img; hold.
    Outputs: report dict with stages.image.files.
    Side effects: mkdir generation or uuid folder; Flux calls; writes
    pipeline.json. With job_id, PNGs go in the generation folder;
    without, they go under inputs/.
    """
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
    samples = []
    for index in range(max(1, int(count))):
        check_cancel()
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
            drafts=max(1, int(count)), image_profile=image_profile, samples=samples,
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
                "image_profile": image_profile,
                "samples": samples,
                "gpu": gpus["image"],
                "brief": prompt,
                "lora": lora or "",
                "lora_scale": float(lora_scale if lora_scale is not None else 1.0),
                "source_image": image or "",
                "settings": gen_settings.overrides("image"),
            }
        },
    }
    (folder / "pipeline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def approved_image(report):
    """Return the approved Flux draft path, or raise if it is missing.

    Inputs: report dict with stages.image.file.
    Outputs: absolute Path.
    Side effects: none. Raises RuntimeError if the file is absent.
    """
    image_info = ((report or {}).get("stages") or {}).get("image") or {}
    image_path = Path(image_info.get("file") or "")
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    if not image_path.is_file():
        raise RuntimeError("Approve a Flux draft before reconstruction")
    return image_path


def reconstruct_pipeline(report, longest_mm=100, resolution=384, recon_backend="triposr"):
    """Reconstruct the approved draft. Does not run the parts stage.

    Inputs: report from draft_reference or a prior run; longest_mm;
    resolution; recon_backend "triposr" or "trellis".
    Outputs: updated report with stages.recon. Writes pipeline.json.
    Side effects: may allocate a new generation folder; GPU recon;
    drops any previous stages.parts because a new mesh invalidates parts.
    Units: longest_mm millimetres; resolution mesh detail.
    """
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
    report["recon_backend"] = "triposr"
    resolution = clamp_mesh_detail(resolution)
    report["mesh_detail"] = resolution
    # TripoSR at 384/512 stays on the image GPU; 128/256 can use the
    # secondary recon GPU.
    high_detail = triposr_grid(resolution) >= 384
    recon_gpu = gpus["image"] if high_detail else gpus["recon"]
    if visible(recon_gpu) == visible(gpus["image"]):
        from gpu_coord import occupy
        with occupy("recon"):
            recon = reconstruct(str(image_path), longest_mm, resolution, folder, recon_gpu, report["recon_backend"])
    else:
        recon = reconstruct(str(image_path), longest_mm, resolution, folder, recon_gpu, report["recon_backend"])
    recon["settings"] = gen_settings.overrides("recon")
    report["stages"]["recon"] = recon
    (folder / "pipeline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def craft_pipeline(report, longest_mm=100, num_parts=9, resolution=384):
    """Run PartCrafter after the reconstructed mesh has been reviewed.

    Inputs: report with stages.image and stages.recon; longest_mm;
    num_parts in 1..16; resolution (falls back to report mesh_detail).
    Outputs: report with stages.parts {files, assembled, requested,
    up_axis, note}.
    Side effects: may allocate a new generation; PartCrafter; STL export;
    pipeline.json.
    Units: longest_mm millimetres.
    """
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
    part_files, assembled, meshes = export_part_stls(parts_dir, longest_mm, folder, resolution)
    from concurrent.futures import ThreadPoolExecutor
    from orientation_analysis import screen
    with ThreadPoolExecutor(max_workers=1) as worker:
        analysis = worker.submit(screen, part_files, meshes, gpus)
        boxes = part_boxes(part_files, meshes)
        orientation = analysis.result()
    box_path = folder / f"{generation_stem(folder)}-part-boxes.json"
    box_path.write_text(json.dumps(boxes, indent=2) + "\n", encoding="utf-8")
    report["stages"]["parts"] = {
        "files": part_files,
        "assembled": str(assembled),
        "boxes": boxes,
        "box_file": str(box_path),
        "orientation": orientation,
        "requested": int(num_parts),
        "up_axis": "z",
        "settings": gen_settings.overrides("parts"),
        "note": "PartCrafter made the initial parts. Joints are added in the first Agentic CAD draft.",
    }
    (folder / "pipeline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def finish_pipeline(report, longest_mm=100, resolution=384, num_parts=9, recon_backend="triposr"):
    """Reconstruct then immediately craft parts. Used when review is skipped.

    Inputs: same as reconstruct_pipeline plus num_parts.
    Outputs: craft_pipeline() report.
    Side effects: both stages.
    """
    report = reconstruct_pipeline(report, longest_mm=longest_mm, resolution=resolution, recon_backend=recon_backend)
    return craft_pipeline(report, longest_mm=longest_mm, num_parts=num_parts, resolution=resolution)


def run_pipeline(prompt, longest_mm=100, resolution=384, num_parts=9, filename="", job_id="", project_name=""):
    """One-shot Flux (or reuse a photo), reconstruct with TripoSR, then parts.

    Inputs: prompt; longest_mm; resolution; num_parts 1..16; optional
    filename to skip Flux; job_id/project_name for numbered folders.
    Outputs: craft_pipeline() report.
    Side effects: full GPU pipeline. Reconstruction backend is always
    triposr on this path.
    """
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
