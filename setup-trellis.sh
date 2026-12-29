#!/usr/bin/env bash
# Install TRELLIS.2-4B as a second local image-to-3D option. Downloads stay explicit.
set -euo pipefail
cd "$(dirname "$0")"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
export PIP_RETRIES="${PIP_RETRIES:-10}"
nvidia-smi
source ./cuda-env.sh
nvcc --version
PYTHON="$(bash python311.sh)"
"$PYTHON" -m venv .trellis
source .trellis/bin/activate
python -m pip install -U pip wheel 'setuptools<81' ninja packaging
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python - <<'PY'
import torch
assert torch.cuda.is_available(), "Check the NVIDIA driver"
print(torch.cuda.get_device_name(), torch.ones(1, device="cuda"))
from pathlib import Path
import torch.utils.cpp_extension as ext
path = Path(ext.__file__)
text = path.read_text(encoding="utf-8")
marker = "def _check_cuda_version("
if "U1 skip CUDA version check" not in text and marker in text:
    text = text.replace(
        marker,
        "def _check_cuda_version(*_args, **_kwargs):\n    # U1 skip CUDA version check: local nvcc is newer than the Torch wheel.\n    return\n\ndef _check_cuda_version_original(",
        1,
    )
    path.write_text(text, encoding="utf-8")
PY

if [[ ! -d vendor/TRELLIS.2 ]]; then
  git clone -b main https://github.com/microsoft/TRELLIS.2.git --recursive vendor/TRELLIS.2
fi
git -C vendor/TRELLIS.2 rev-parse HEAD > .trellis/trellis-revision

export TORCH_CUDA_ARCH_LIST=12.0
python -m pip install imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh transformers pandas lpips zstandard
python -m pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
python -m pip install pillow kornia timm huggingface_hub safetensors einops
python -m pip install psutil
# flash-attn 2.7.3 refuses to build against CUDA 13.4 while this Torch wheel is CUDA 12.8.
python -m pip install 'xformers==0.0.30' --no-deps
python - <<'PY'
import torch
assert torch.__version__.startswith("2.7.1"), torch.__version__
import xformers
print("xformers", xformers.__version__)
PY
echo "xformers" > .trellis/attn-backend

tmpdir="$(mktemp -d)"
cleanup() { rm -rf "$tmpdir"; }
trap cleanup EXIT
git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git "$tmpdir/nvdiffrast"
python -m pip install "$tmpdir/nvdiffrast" --no-build-isolation
git clone https://github.com/JeffreyXiang/CuMesh.git "$tmpdir/CuMesh" --recursive
python -m pip install "$tmpdir/CuMesh" --no-build-isolation || echo "CuMesh did not build on this compiler."
git clone https://github.com/JeffreyXiang/FlexGEMM.git "$tmpdir/FlexGEMM" --recursive
python -m pip install "$tmpdir/FlexGEMM" --no-build-isolation || echo "FlexGEMM did not build on this compiler."
python -m pip install "$PWD/vendor/TRELLIS.2/o-voxel" --no-build-isolation || echo "O-Voxel did not build on this compiler."

store="/run/media/ojoseph/git-repo/dev-data/u1-print-studio/models"
if [[ -d /run/media/ojoseph/git-repo/dev-data ]]; then
  mkdir -p "$store"
  for name in TRELLIS.2-4B TRELLIS-image-large dinov3 RMBG-2.0; do
    mkdir -p "$store/$name"
    if [[ ! -e "models/$name" ]]; then
      ln -s "$store/$name" "models/$name"
    fi
  done
fi
WEIGHTS="$(readlink -f models/TRELLIS.2-4B)"
mkdir -p "$WEIGHTS"

python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("microsoft/TRELLIS.2-4B", local_dir="${WEIGHTS}")
snapshot_download("microsoft/TRELLIS-image-large", local_dir="models/TRELLIS-image-large",
                  allow_patterns=["ckpts/ss_dec_conv3d_16l8_fp16*"])
for repo, dest in (
    ("facebook/dinov3-vitl16-pretrain-lvd1689m", "models/dinov3"),
    ("briaai/RMBG-2.0", "models/RMBG-2.0"),
):
    try:
        snapshot_download(repo, local_dir=dest)
    except Exception as exc:
        print(f"{repo} is gated or unavailable: {exc}")
print("TRELLIS.2-4B weights are ready.")
PY
