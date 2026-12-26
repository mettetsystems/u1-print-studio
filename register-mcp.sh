#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  cad)
    test -x .cad/bin/python || { echo 'Run bash setup-cad.sh first' >&2; exit 1; }
    exec codex mcp add u1-cad -- "$PWD/.cad/bin/python" "$PWD/cad_tools.py" ;;
  freecad|blender)
    command -v uvx >/dev/null || { echo 'Install uv first' >&2; exit 1; }
    package=freecad-mcp
    if [[ "$1" == blender ]]; then package=mcp-for-blender; fi
    exec codex mcp add "$1" -- uvx "$package" ;;
  orca)
    [[ "${2:-}" == /* && -x "$2" && -f "$2" ]] || { echo 'Supply absolute path to orca-slicer-mcp' >&2; exit 1; }
    exec codex mcp add orca-slicer -- "$2" ;;
  *) echo 'Choose cad, freecad, blender or orca /absolute/path/to/orca-slicer-mcp'; exit 2 ;;
esac
