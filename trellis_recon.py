"""Run local TRELLIS.2-4B reconstruction and export a printable STL."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def weights_dir():
    path = ROOT / "models" / "TRELLIS.2-4B"
    return path.resolve() if path.exists() else path


def ready():
    weights = weights_dir()
    return (
        (ROOT / ".trellis/bin/python").is_file()
        and (ROOT / "vendor/TRELLIS.2").is_dir()
        and weights.is_dir()
        and any(weights.rglob("*.safetensors"))
    )


def trellis_pipeline_type(resolution):
    detail = int(resolution or 384)
    if detail >= 512:
        return "1536_cascade"
    if detail >= 384:
        return "1024_cascade"
    return "1024_cascade"


def reconstruct(image_path, dest_stl, longest_mm=100, resolution=384):
    if not ready():
        raise RuntimeError("Run make setup-trellis first")
    vendor = ROOT / "vendor" / "TRELLIS.2"
    sys.path.insert(0, str(vendor))
    attn = ROOT / ".trellis" / "attn-backend"
    if attn.is_file():
        os.environ.setdefault("ATTN_BACKEND", attn.read_text(encoding="utf-8").strip())
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from PIL import Image
    import torch
    import trimesh
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    image = Image.open(image_path).convert("RGBA")
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(str(weights_dir()))
    pipeline.cuda()
    pipeline_type = trellis_pipeline_type(resolution)
    try:
        mesh = pipeline.run(image, pipeline_type=pipeline_type)[0]
    except Exception:
        mesh = pipeline.run(image)[0]
    vertices = mesh.vertices.detach().cpu().numpy() if hasattr(mesh.vertices, "detach") else mesh.vertices
    faces = mesh.faces.detach().cpu().numpy() if hasattr(mesh.faces, "detach") else mesh.faces
    solid = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    if solid.is_empty or min(solid.extents) <= 0:
        raise RuntimeError("TRELLIS.2 returned an empty mesh")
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
