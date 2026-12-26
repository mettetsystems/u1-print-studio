#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3.11 -m venv .cad
.cad/bin/python -m pip install 'cadquery>=2.5,<3' 'mcp>=1.9,<2' starlette uvicorn manifold3d trimesh scipy networkx
.cad/bin/python -m pip check
.cad/bin/python cad_tools.py --test
