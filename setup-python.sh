#!/usr/bin/env bash
# Install a user-local Python 3.11 without changing system packages.
set -euo pipefail
cd "$(dirname "$0")"

if bash python311.sh >/dev/null 2>&1; then
  echo "Python 3.11 already available: $(bash python311.sh)"
  exit 0
fi

mkdir -p vendor/python
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv python install 3.11 --install-dir "$PWD/vendor/python"
echo "Python 3.11 ready: $(bash python311.sh)"
