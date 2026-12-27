#!/usr/bin/env bash
# Resolve a local Python 3.11 interpreter. GPU setup stays explicit.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"

candidates=(
  "$(command -v python3.11 || true)"
  "$ROOT/vendor/python/bin/python3.11"
  "$ROOT/vendor/python/cpython-3.11/bin/python3.11"
)

if [[ -d "$ROOT/vendor/python" ]]; then
  while IFS= read -r found; do
    candidates+=("$found")
  done < <(find "$ROOT/vendor/python" -type f -name 'python3.11' 2>/dev/null | head)
fi

for candidate in "${candidates[@]}"; do
  if [[ -n "$candidate" && -x "$candidate" ]]; then
    echo "$candidate"
    exit 0
  fi
done

echo "Python 3.11 is required. Run make setup-python." >&2
exit 1
