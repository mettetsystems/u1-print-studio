#!/usr/bin/env bash
# Non-interactive GPU stack install used by the make install wizard defaults.
# Role: wrapper around pod/install.sh that forces every yes/no prompt to its
# default. Invoked directly as `bash setup-gpu-stack.sh` from the repo root.
# `make install` calls pod/install.sh itself; this file is not a Make target.
# pod/test_pod.py only checks that this file exists.
# U1_INSTALL_YES=1 makes install.sh ask() return the default without reading stdin.
# GPU installs still depend on gpu_assign.sufficient() and U1_INSTALL_GPU.
set -euo pipefail
cd "$(dirname "$0")"
U1_INSTALL_YES=1 bash pod/install.sh
