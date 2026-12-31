"""Run local TRELLIS.2-4B reconstruction and export a printable STL.

Role
----
This is the TRELLIS.2 CLI/worker. It loads a photo, runs Microsoft
TRELLIS.2-4B, scales the mesh so its longest axis is the requested
millimetre size, sits it on the origin, and writes an STL plus a JSON
report beside it.

How it is started
-----------------
mini_pipeline.reconstruct_trellis() launches:
  .trellis/bin/python trellis_recon.py <photo> <dest.stl> --mm N --resolution R
after claiming the GPU with occupy("recon"). Direct use:
  python trellis_recon.py image.png out.stl --mm 100 --resolution 384
Requires make setup-trellis (weights under models/TRELLIS.2-4B, vendor
code, and the .trellis venv).

How it connects
---------------
mini_pipeline.py is the only in-tree caller. pipeline.py / TripoSR is the
other reconstruction backend. The JSON report is read back by
reconstruct_trellis() and then renamed through name_preview().
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def weights_dir():
    """Local TRELLIS.2-4B weight directory.

    Inputs: none.
    Outputs: Path. Resolved when the directory exists, otherwise the
    unresolved models/TRELLIS.2-4B path.
    Side effects: none.
    """
    path = ROOT / "models" / "TRELLIS.2-4B"
    return path.resolve() if path.exists() else path


def ready():
    """True when the TRELLIS venv, vendor tree and safetensors weights exist.

    Inputs: none.
    Outputs: bool.
    Side effects: walks the weights tree looking for *.safetensors.
    """
    weights = weights_dir()
    return (
        (ROOT / ".trellis/bin/python").is_file()
        and (ROOT / "vendor/TRELLIS.2").is_dir()
        and weights.is_dir()
        and any(weights.rglob("*.safetensors"))
    )


def trellis_pipeline_type(resolution):
    """Map studio mesh detail onto a TRELLIS cascade name.

    Inputs: resolution (int-like, default 384 when falsy).
    Outputs: "1536_cascade" when detail >= 512, else "1024_cascade".
    Side effects: none.
    Units: resolution is the studio mesh-detail level (128/256/384/512),
    not a TRELLIS voxel count.
    """
    detail = int(resolution or 384)
    if detail >= 512:
        return "1536_cascade"
    if detail >= 384:
        return "1024_cascade"
    # 128 and 256 still use the 1024 cascade; TRELLIS has no smaller type
    # wired here.
    return "1024_cascade"


def reconstruct(image_path, dest_stl, longest_mm=100, resolution=384):
    """Reconstruct one image to a scaled STL and write a JSON report.

    Inputs: image_path (photo); dest_stl (output STL path); longest_mm
    (finished size of the longest bounding-box axis); resolution (mesh
    detail).
    Outputs: report dict {file, backend, dimensions_mm, triangles,
    watertight}. Also writes dest_stl and dest_stl with a .json suffix.
    Side effects: mutates sys.path, may set ATTN_BACKEND,
    OPENCV_IO_ENABLE_OPENEXR and PYTORCH_CUDA_ALLOC_CONF; loads the model
    onto CUDA; writes files; empties the CUDA cache.
    Units: longest_mm and dimensions_mm are millimetres. STL itself is
    unitless; the studio treats coordinates as millimetres.
    """
    if not ready():
        raise RuntimeError("Run make setup-trellis first")
    vendor = ROOT / "vendor" / "TRELLIS.2"
    sys.path.insert(0, str(vendor))
    attn = ROOT / ".trellis" / "attn-backend"
    if attn.is_file():
        # setup-trellis records the attention backend that compiled on
        # this machine (flash-attn, xformers, ...).
        os.environ.setdefault("ATTN_BACKEND", attn.read_text(encoding="utf-8").strip())
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    # Expandable segments reduce fragmentation when the cascade allocates
    # large voxel grids.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from PIL import Image
    import torch
    import trimesh
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    image = Image.open(image_path).convert("RGBA")
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(str(weights_dir()))
    pipeline.cuda()
    import gen_settings
    chosen = gen_settings.overrides("recon")
    pipeline_type = chosen.get("trellis_type") or trellis_pipeline_type(resolution)
    sampler = {}
    if "trellis_steps" in chosen:
        sampler["steps"] = chosen["trellis_steps"]
    if "trellis_cfg" in chosen:
        sampler["guidance_strength"] = chosen["trellis_cfg"]
    seed = gen_settings.pick_seed("recon", "trellis_seed")
    try:
        mesh = pipeline.run(image, pipeline_type=pipeline_type, seed=seed,
                            sparse_structure_sampler_params=dict(sampler), shape_slat_sampler_params=dict(sampler))[0]
    except Exception:
        # Older vendor builds may not accept pipeline_type; retry with
        # the library default.
        mesh = pipeline.run(image)[0]
    vertices = mesh.vertices.detach().cpu().numpy() if hasattr(mesh.vertices, "detach") else mesh.vertices
    faces = mesh.faces.detach().cpu().numpy() if hasattr(mesh.faces, "detach") else mesh.faces
    solid = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    if solid.is_empty or min(solid.extents) <= 0:
        raise RuntimeError("TRELLIS.2 returned an empty mesh")
    # Uniform scale so the longest axis equals longest_mm, then move the
    # minimum corner to the origin so the STL sits on Z=0 / X=0 / Y=0.
    solid.apply_scale(float(longest_mm) / max(solid.extents))
    solid.apply_translation(-solid.bounds[0])
    dest = Path(dest_stl)
    dest.parent.mkdir(parents=True, exist_ok=True)
    solid.export(str(dest))
    report = {
        "file": str(dest),
        "backend": "trellis",
        "dimensions_mm": [round(float(v), 3) for v in solid.extents],
        "triangles": int(len(solid.faces)),
        "watertight": bool(solid.is_watertight),
    }
    dest.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("stl")
    parser.add_argument("--mm", type=float, default=100)
    parser.add_argument("--resolution", type=int, default=384)
    args = parser.parse_args()
    print(json.dumps(reconstruct(args.image, args.stl, args.mm, args.resolution), indent=2))
