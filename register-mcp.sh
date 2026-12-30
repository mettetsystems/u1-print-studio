#!/usr/bin/env bash
# Register optional Codex MCP servers for the desktop (non-pod) workflow.
# Role: dispatch on the first argument and exec `codex mcp add`.
# Invoked by `make register-cad`, `make register-freecad`, `make register-blender`,
# and `make register-orca`. GPU reconstruction is registered separately by
# `make register-gpu` (desktop.sh mcp), not by this script.
# The disconnected pod does not use Codex registration; pod/agent.py starts the
# in-pod servers listed in pod/mcp.json.
# Registration changes the user's Codex config. Restart Codex afterwards.
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  # Local CadQuery MCP. Requires .cad from make setup. cad_tools.py speaks stdio MCP.
  cad)
    test -x .cad/bin/python || { echo 'Run make setup first' >&2; exit 1; }
    exec codex mcp add u1-cad -- "$PWD/.cad/bin/python" "$PWD/cad_tools.py" ;;
  # Third-party FreeCAD or Blender MCP packages, launched with uvx.
  # uvx must already be on PATH. These talk to a running desktop app add-on,
  # unlike the headless pod servers in pod/mcp_freecad.py and pod/mcp_blender.py.
  freecad|blender)
    command -v uvx >/dev/null || { echo 'Install uv first' >&2; exit 1; }
    package=freecad-mcp
    if [[ "$1" == blender ]]; then package=mcp-for-blender; fi
    exec codex mcp add "$1" -- uvx "$package" ;;
  # Second argument must be an absolute path to an executable regular file.
  orca)
    [[ "${2:-}" == /* && -x "$2" && -f "$2" ]] || { echo 'Supply absolute path to orca-slicer-mcp' >&2; exit 1; }
    exec codex mcp add orca-slicer -- "$2" ;;
  *) echo 'Choose cad, freecad, blender or orca /absolute/path/to/orca-slicer-mcp'; exit 2 ;;
esac
