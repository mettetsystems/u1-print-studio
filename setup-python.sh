#!/usr/bin/env bash
# Install a user-local Python 3.11 without changing system packages.
# Role: ensure python311.sh can resolve an interpreter for GPU and CAD venvs.
# Invoked by `make setup-python` and by pod/install.sh before GPU component
# installs. setup-cad.sh, setup.sh, setup-text.sh, setup-partcrafter.sh,
# setup-trellis.sh, and setup-vllm.sh all call python311.sh rather than this
# script; they fail with "Run make setup-python" if 3.11 is missing.
# If 3.11 is already available, this exits 0 without installing uv.
set -euo pipefail
cd "$(dirname "$0")"

# python311.sh prints the interpreter path on success. Hide that path here.
if bash python311.sh >/dev/null 2>&1; then
  echo "Python 3.11 already available: $(bash python311.sh)"
  exit 0
fi

mkdir -p vendor/python

# Install Astral uv into the user environment when it is not already on PATH.
# The installer is piped to sh; PATH is then extended so this shell can run uv.
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# Keep the standalone CPython under vendor/python so later python311.sh lookups
# find it without touching the system interpreter.
uv python install 3.11 --install-dir "$PWD/vendor/python"
echo "Python 3.11 ready: $(bash python311.sh)"
