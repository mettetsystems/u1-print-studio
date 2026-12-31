#!/usr/bin/env bash
# Install TRELLIS.2-4B as a second local image-to-3D option. Downloads stay explicit.
# Role: create .trellis, install CUDA PyTorch, patch Torch's CUDA version check,
# clone microsoft/TRELLIS.2, build native extensions, optionally park weights on
# a large local disk, then snapshot_download the model and helper repos.
# Invoked only by `make setup-trellis`. The install wizard does not call this
# script. Sources cuda-env.sh for nvcc. python311.sh supplies the interpreter.
# DINOv3 and RMBG-2.0 are gated; a failed download prints and continues.
# PIP_DEFAULT_TIMEOUT and PIP_RETRIES default high for large wheels.
set -euo pipefail
# -e/-u/pipefail: abort on errors, unset variables, and failed pipeline stages.
# Work from the repository root so .trellis, vendor/, and models/ stay local.
cd "$(dirname "$0")"
# Large CUDA wheels need a longer pip timeout than the pip default.
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
# Retry transient download failures. Callers may override either pip variable.
export PIP_RETRIES="${PIP_RETRIES:-10}"
# Fail early if the NVIDIA driver tools are missing; later CUDA checks need them.
nvidia-smi
# Source so CUDA_HOME, PATH, and linker paths persist for native extension builds.
source ./cuda-env.sh
# Confirm the compiler cuda-env.sh selected is the one pip/nvcc builds will see.
nvcc --version
# python311.sh prints one Python 3.11 path or exits 1 if none is installed.
PYTHON="$(bash python311.sh)"
# Isolated venv so TRELLIS Torch pins do not disturb .venv or .partcrafter.
"$PYTHON" -m venv .trellis
# Activate so later python/pip lines use the TRELLIS interpreter.
source .trellis/bin/activate
# setuptools is capped below 81 because some native builds still expect the
# older layout. ninja speeds the CUDA extension compiles.
python -m pip install -U pip wheel 'setuptools<81' ninja packaging
# Pin Torch 2.7.1 CUDA 12.8 wheels. Later xformers and extension builds assume
# this exact Torch version.
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

# Verify CUDA, then rewrite torch.utils.cpp_extension._check_cuda_version so
# native extension builds succeed when local nvcc is newer than the Torch wheel.
# The marker string "U1 skip CUDA version check" makes the patch idempotent.
# Quoted heredoc: assert CUDA, then patch torch.utils.cpp_extension so a newer
# local nvcc does not fail the Torch version check. Comments cannot go inside.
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

# Recursive clone because TRELLIS.2 vendors submodules used by o-voxel.
# Clone only when the vendor tree is missing so a previous checkout is kept.
if [[ ! -d vendor/TRELLIS.2 ]]; then
  # --recursive pulls o-voxel and other submodules the later pip install needs.
  git clone -b main https://github.com/microsoft/TRELLIS.2.git --recursive vendor/TRELLIS.2
fi
# Record the cloned commit so a later rebuild can see which TRELLIS revision is present.
git -C vendor/TRELLIS.2 rev-parse HEAD > .trellis/trellis-revision

# Native extensions target compute capability 12.0 (RTX 5090) only.
# Native extensions compile for compute capability 12.0 (RTX 5090) only.
export TORCH_CUDA_ARCH_LIST=12.0
# GCC 16 plus nvcc 13.4 cannot compile Torch 2.7.1 List<T>::operator[]:
# nvcc rewrites decltype(impl_->list) so the existing typename no longer
# parses, and the CUDA file then fails to convert the result. Rewrite that
# one cast to ListImpl::list_type::difference_type. The marker keeps the
# patch idempotent across setup re-runs. A later torch reinstall restores
# the wheel header, so this runs on every setup-trellis.
python - <<'PY'
from pathlib import Path
import torch
path = Path(torch.__file__).resolve().parent / "include" / "ATen" / "core" / "List_inl.h"
text = path.read_text(encoding="utf-8")
old = "static_cast<typename decltype(impl_->list)::difference_type>(pos)"
new = "static_cast<c10::detail::ListImpl::list_type::difference_type>(pos)"
marker = "U1 GCC 16 List_inl patch"
if marker not in text:
    if old not in text:
        raise SystemExit(f"List_inl.h patch site missing in {path}")
    text = text.replace(old, new, 1)
    text = text.replace(
        "typename List<T>::internal_reference_type List<T>::operator[](size_type pos) {",
        "typename List<T>::internal_reference_type List<T>::operator[](size_type pos) {\n  // " + marker,
        1,
    )
    path.write_text(text, encoding="utf-8")
print("patched", path)
PY
python -m pip install imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh transformers pandas lpips zstandard
# Pin utils3d to a known commit rather than tracking the default branch.
python -m pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
python -m pip install pillow kornia timm huggingface_hub safetensors einops
python -m pip install psutil

# flash-attn 2.7.3 refuses to build against CUDA 13.4 while this Torch wheel is CUDA 12.8.
# xformers is installed without deps so it does not replace the pinned Torch.
# --no-deps keeps xformers from replacing the pinned Torch 2.7.1 wheel.
# flash-attn is skipped because 2.7.3 refuses CUDA 13.4 against this Torch CUDA 12.8.
python -m pip install 'xformers==0.0.30' --no-deps
python - <<'PY'
import torch
assert torch.__version__.startswith("2.7.1"), torch.__version__
import xformers
print("xformers", xformers.__version__)
PY

# Record the attention backend name for later TRELLIS launch code.
echo "xformers" > .trellis/attn-backend

# Temporary clone/build dir. EXIT trap removes it even if a later step fails.
tmpdir="$(mktemp -d)"
cleanup() { rm -rf "$tmpdir"; }
trap cleanup EXIT

# nvdiffrast is required. --no-build-isolation uses the venv Torch and nvcc.
git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git "$tmpdir/nvdiffrast"
python -m pip install "$tmpdir/nvdiffrast" --no-build-isolation

# CuMesh, FlexGEMM, and o-voxel may fail on this compiler; the script continues.
git clone https://github.com/JeffreyXiang/CuMesh.git "$tmpdir/CuMesh" --recursive
python -m pip install "$tmpdir/CuMesh" --no-build-isolation || echo "CuMesh did not build on this compiler."
git clone https://github.com/JeffreyXiang/FlexGEMM.git "$tmpdir/FlexGEMM" --recursive
python -m pip install "$tmpdir/FlexGEMM" --no-build-isolation || echo "FlexGEMM did not build on this compiler."
python -m pip install "$PWD/vendor/TRELLIS.2/o-voxel" --no-build-isolation || echo "O-Voxel did not build on this compiler."

# If a large local data disk is mounted, keep weights there and symlink models/.
# Existing models/<name> paths are left alone so a previous download is not replaced.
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

# Resolve the TRELLIS.2-4B directory after any symlink so snapshot_download
# writes through to the real store.
WEIGHTS="$(readlink -f models/TRELLIS.2-4B)"
mkdir -p "$WEIGHTS"

# Unquoted PY delimiter so ${WEIGHTS} expands. TRELLIS-image-large downloads
# only the sparse-structure decoder checkpoints. dinov3 and RMBG-2.0 may be gated.
# Unquoted PY so ${WEIGHTS} expands. TRELLIS-image-large downloads only the
# sparse-structure decoder checkpoints. dinov3 and RMBG-2.0 may be gated.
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
