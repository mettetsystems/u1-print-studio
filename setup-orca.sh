#!/usr/bin/env bash
# Install the verified Snapmaker Orca Linux AppImage into vendor/orca.
# Role: download the official x86_64 AppImage, check its published SHA-256,
# extract it, and leave a runnable tree for the CPU studio and the pod mount.
# Invoked by `make setup-orca` and by pod/install.sh when no slicer is staged.
# The pod cannot use a host Flatpak, so this extracted tree is the prerequisite
# binary. Does not open the GUI, select a U1 preset, or start a print.
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Install Snapmaker Orca for this platform and set ORCA_BIN."; exit 1; }

version=2.4.3
asset="Snapmaker_Orca_Linux_ubuntu_V${version}_x86_64.AppImage"
digest=6d87682e140862ebbcbb223d7854f3cc5919ba57d73f12ceeb57668d21407d94
url="https://github.com/Snapmaker/OrcaSlicer/releases/download/v${version}/${asset}"
dest="$PWD/vendor/orca"

if python3 - "$dest" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "pod")
from orca_runtime import orca_bin
raise SystemExit(0 if orca_bin(Path.cwd()) else 1)
PY
then
  echo "Snapmaker Orca already staged at $(python3 - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "pod")
from orca_runtime import orca_bin
print(orca_bin(Path.cwd()))
PY
)"
  exit 0
fi

[[ ! -e "$dest" ]] || { echo "Existing vendor/orca is incomplete. Leaving it unchanged."; exit 1; }

echo "Source: $url"
echo "Target: $dest"
echo "Package: $asset"
echo "SHA-256: $digest"

mkdir -p vendor
stage=$(mktemp -d "$PWD/vendor/orca-install.XXXXXXXX")
cleanup() { rm -rf "$stage"; }
trap cleanup EXIT
cd "$stage"
curl --fail --location --retry 3 --silent --show-error --proto '=https' "$url" -o "$asset"
echo "$digest  $asset" | sha256sum -c -
chmod +x "$asset"
./"$asset" --appimage-extract >extract.log
[[ -x squashfs-root/AppRun ]] || { echo "No AppRun in extracted $asset"; exit 1; }
mv -T squashfs-root "$dest"
echo "Installed Snapmaker Orca $version in vendor/orca"
