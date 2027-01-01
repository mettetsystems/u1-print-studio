#!/usr/bin/env bash
# CPU-only CadQuery and MCP environment for the desktop studio.
# Role: create or reuse .cad, install CAD/MCP packages, then run cad_tools.py --test.
# Invoked by `make setup` through desktop.sh setup-cad, and as the last step of
# `make setup-gpu` (desktop.sh setup). Also used after GPU setup on a laptop.
# python311.sh supplies the interpreter. The resulting .cad/bin/python is what
# `make run`, `make test-cad`, `make test-mcp`, and register-mcp.sh cad use.
# This script does not install CUDA, Blender, or model weights.
set -euo pipefail
cd "$(dirname "$0")"

# Create .cad only when the venv interpreter is missing. Re-running setup still
# upgrades packages below.
if [[ ! -x .cad/bin/python ]]; then
  "$(bash python311.sh)" -m venv .cad
fi

# CadQuery 2.x plus the MCP SDK, ASGI stack used by studio helpers, manifold3d
# for solids, and mesh/science libraries used by cad_tools.py and inspect paths.
.cad/bin/python -m pip install 'cadquery>=2.5,<3' 'mcp>=1.9,<2' starlette uvicorn pyyaml 'manifold3d>=4,<5' trimesh scipy networkx pillow python-multipart httpx 'langgraph>=0.2,<2' langgraph-checkpoint-sqlite 'pybullet>=3.2,<4'

# Fail if installed distributions have broken requirements.
.cad/bin/python -m pip check

# Builds example CAD parts and checks STEP round trips without starting the UI.
.cad/bin/python cad_tools.py --test
