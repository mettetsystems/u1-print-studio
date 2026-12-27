#!/usr/bin/env bash
# Non-interactive GPU stack install used by the make install wizard defaults.
set -euo pipefail
cd "$(dirname "$0")"
U1_INSTALL_YES=1 bash pod/install.sh
