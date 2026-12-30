#!/usr/bin/env bash
# Desktop launcher for CPU-only CAD mode and the GPU studio.
# Role: dispatch setup and run modes used by Make. Invoked as:
#   bash desktop.sh setup-cad   -> make setup
#   bash desktop.sh cad         -> make run
#   bash desktop.sh setup       -> make setup-gpu
#   bash desktop.sh studio      -> make run-gpu
#   bash desktop.sh mcp         -> make register-gpu (Codex MCP command)
# CPU modes return before any NVIDIA check. GPU modes pin CUDA_VISIBLE_DEVICES
# to the first RTX 5090 UUID from nvidia-smi unless the caller already set it.
# studio.py reads U1_PORT (Makefile default 47831) and U1_CAD_ONLY.
set -euo pipefail
cd "$(dirname "$0")"

# CPU-only paths. setup-cad replaces this process with setup-cad.sh.
# cad exports U1_CAD_ONLY=1 so studio.py skips GPU job modes, then execs .cad.
case "${1:-studio}" in
  setup-cad) exec bash setup-cad.sh ;;
  cad) export U1_CAD_ONLY=1; exec .cad/bin/python studio.py ;;
esac

# GPU path: require a 5090 UUID when the user has not already chosen a device.
# awk takes the UUID field (second CSV column) from the first matching line.
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  gpu=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/RTX 5090/ {print $2;exit}')
  if [[ -z "$gpu" ]]; then echo 'No 5090 found. Set CUDA_VISIBLE_DEVICES explicitly.' >&2; exit 1; fi
  export CUDA_VISIBLE_DEVICES="$gpu"
fi

# studio: GPU UI via .venv (TripoSR env from setup.sh).
# mcp: stdio MCP wrapper around pipeline.py for Codex.
# setup: image env, then text env, then CAD env. Does not install PartCrafter,
# TRELLIS.2, or vLLM.
case "${1:-studio}" in
  studio) exec .venv/bin/python studio.py ;;
  mcp) exec .venv/bin/python pipeline.py --mcp ;;
  setup) bash setup.sh && bash setup-text.sh && bash setup-cad.sh ;;
  *) echo 'Use setup-cad, cad, setup, studio or mcp'; exit 2 ;;
esac
