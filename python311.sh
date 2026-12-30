#!/usr/bin/env bash
# Resolve a local Python 3.11 interpreter. GPU setup stays explicit.
# Role: print one absolute or PATH-resolved python3.11 path on stdout, or exit 1.
# Invoked as `bash python311.sh` by setup-cad.sh, setup.sh, setup-text.sh,
# setup-partcrafter.sh, setup-trellis.sh, setup-vllm.sh, setup-python.sh, and
# mini_pipeline.py. Does not create venvs or install packages.
# Search order: python3.11 on PATH, vendor/python/bin, vendor/python/cpython-3.11/bin,
# then any python3.11 found under vendor/python (uv install layout).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"

# command -v may fail; || true keeps set -e from aborting the candidate list.
candidates=(
  "$(command -v python3.11 || true)"
  "$ROOT/vendor/python/bin/python3.11"
  "$ROOT/vendor/python/cpython-3.11/bin/python3.11"
)

# uv python install --install-dir may nest the interpreter. head caps the find.
if [[ -d "$ROOT/vendor/python" ]]; then
  while IFS= read -r found; do
    candidates+=("$found")
  done < <(find "$ROOT/vendor/python" -type f -name 'python3.11' 2>/dev/null | head)
fi

# First existing executable wins. Callers capture stdout as PYTHON=...
for candidate in "${candidates[@]}"; do
  if [[ -n "$candidate" && -x "$candidate" ]]; then
    echo "$candidate"
    exit 0
  fi
done

echo "Python 3.11 is required. Run make setup-python." >&2
exit 1
