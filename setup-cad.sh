#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .cad/bin/python ]]; then
  "$(bash python311.sh)" -m venv .cad
fi
.cad/bin/python -m pip install 'cadquery>=2.5,<3' 'mcp>=1.9,<2' starlette uvicorn manifold3d trimesh scipy networkx pillow python-multipart
.cad/bin/python -m pip check
.cad/bin/python cad_tools.py --test
