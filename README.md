# U1 Photo

Local single-photo reconstruction for a Linux RTX 5090 desktop. Produces OBJ, STL and a JSON inspection report. No printer connection, slicing, paid API or cloud inference. Photos stay on the desktop. Setup and first use need internet for dependencies and weights.

## Model choice

[TripoSR weights on Hugging Face](https://huggingface.co/stabilityai/TripoSR/tree/main) · [Direct checkpoint](https://huggingface.co/stabilityai/TripoSR/resolve/main/model.ckpt) · [Upstream code and MIT license](https://github.com/VAST-AI-Research/TripoSR)

I chose TripoSR for an accessible geometry-first pipeline. Its code and weights are MIT licensed, it outputs a mesh directly and upstream reports about 6 GB VRAM with defaults. Setup downloads config.yaml and model.ckpt automatically. Background removal may download its own weights on first use.

[Microsoft TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B) is a candidate for finer detail. Its [upstream setup](https://github.com/microsoft/TRELLIS.2) requires more GPU memory and native extensions, and its pipeline uses additional DINOv3 and RMBG models with separate access and license terms. It is not installed here. No comparative print benchmark was run.

## Desktop setup

Assumes Linux x86-64, current NVIDIA driver supporting CUDA 12.8, CUDA toolkit 12.8 with nvcc on PATH, compatible C++ compiler, Git, Python 3.11 with venv and development headers. Use the desktop terminal in this directory. The setup script creates a local virtual environment and builds upstream dependencies including torchmcubes. It tracks upstream at first clone and records that revision in .venv/triposr-revision.

```bash
nvidia-smi
nvcc --version
bash setup.sh
cp /path/to/your/photo.jpg inputs/object.jpg
.venv/bin/python pipeline.py object.jpg --mm 100 --resolution 256
```

Use a sharp three-quarter view with the whole subject visible against a plain contrasting background. Use a simple filename. The size sets the longest bounding-box axis, including any stray geometry. Try 128 for a quick check, 384 or 512 for a denser surface if memory permits. More samples cannot recover hidden details. For fitted parts use measured CAD instead.

## Optional Codex MCP

With Codex CLI on the desktop, run from the repo root after setup, then start a fresh Codex session.

```bash
codex mcp add u1-photo -- "$PWD/.venv/bin/python" "$PWD/pipeline.py" --mcp
codex mcp list
```

Example request — “Use u1-photo to generate object.jpg at 100 mm along its longest axis. Report mesh warnings and give me the STL path.” The tool accepts only a filename in inputs/. If a long job times out, use the CLI command above.

## Verify locally

Open outputs/<job>/preview.stl in Snapmaker Orca with your U1 profile. STL is unitless, so import in millimeters. Check report.json for dimensions, multiple components, open edges and inconsistent winding. Inspect even a closed mesh for thin walls, self-intersections, floating parts and invented details. Orient it, slice and review layers before printing. STL carries no color. The original mesh is in 0/mesh.obj. Check run.log if inference fails.

Run `.venv/bin/python pipeline.py --test` to check STL export without running inference. GPU setup and inference still need validation on the desktop. Inputs, generated files, dependencies and weights are excluded from Git.
