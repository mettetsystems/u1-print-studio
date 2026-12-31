#!/usr/bin/env bash
# Install the verified Linux console runtime inside the ignored vendor directory.
set -euo pipefail
cd "$(dirname "$0")"
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Install FreeCADCmd on PATH for this platform."; exit 1; }
version=26.3
digest=e2028091b1e4168ce75f62f49e9a6694932f7865911a712efed1368ee96c39b2
mkdir -p vendor
if [[ -x vendor/freecad/usr/bin/freecadcmd || -x vendor/freecad/usr/bin/FreeCADCmd ]]; then
  echo "FreeCAD console already installed in vendor/freecad"
  exit 0
fi
[[ ! -e vendor/freecad ]] || { echo "Existing vendor/freecad directory is incomplete. Leaving it unchanged."; exit 1; }
stage=$(mktemp -d "$PWD/vendor/freecad-install.XXXXXXXX")
cd "$stage"
curl --fail --location --retry 3 --silent --show-error --proto '=https' \
  "https://github.com/FreeCAD/FreeCAD/releases/download/$version/FreeCAD_${version}-Linux-x86_64.AppImage" -o freecad.AppImage
echo "$digest  freecad.AppImage" | sha256sum -c -
chmod +x freecad.AppImage
./freecad.AppImage --appimage-extract >extract.log
[[ -x squashfs-root/usr/bin/freecadcmd || -x squashfs-root/usr/bin/FreeCADCmd ]] || { echo "No console in $stage"; exit 1; }
mv -T squashfs-root ../freecad
rm -f freecad.AppImage extract.log
cd ..
rmdir "$stage"
echo "Installed local FreeCAD $version"
