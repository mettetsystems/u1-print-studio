#!/usr/bin/env bash
# PartCrafter environment and local weights for mesh-to-parts.
# Role: create .partcrafter, install CUDA PyTorch 2.7.1 and PartCrafter deps,
# clone vendor/PartCrafter, download wgsxm/PartCrafter weights, optionally
# download briaai/RMBG-1.4, and symlink those trees into the layout upstream
# expects under vendor/PartCrafter/pretrained_weights.
# Invoked by `make setup-partcrafter` and by pod/install.sh when the wizard
# selects PartCrafter. python311.sh supplies the interpreter. The pipeline
# service later runs PartCrafter from this venv. This script does not start it.
# PIP_DEFAULT_TIMEOUT and PIP_RETRIES default high for large wheels.
set -euo pipefail
# -e/-u/pipefail: abort on errors, unset variables, and failed pipeline stages.
cd "$(dirname "$0")"
# Large CUDA wheels need a longer pip timeout than the pip default.
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
# Retry transient download failures. Callers may override either pip variable.
export PIP_RETRIES="${PIP_RETRIES:-10}"
# python311.sh prints one Python 3.11 path or exits 1 if none is installed.
PYTHON="$(bash python311.sh)"

# Fail early if the NVIDIA driver tools are missing. Unlike setup.sh, this
# script does not source cuda-env.sh or compile native CUDA extensions.
# Fail early if NVIDIA driver tools are missing. This script does not source
# cuda-env.sh because it installs wheels and does not compile CUDA extensions.
nvidia-smi
# Isolated venv so PartCrafter pins do not disturb .venv, .text, or .trellis.
"$PYTHON" -m venv .partcrafter
# Activate so later python/pip lines use the PartCrafter interpreter.
source .partcrafter/bin/activate
# setuptools is capped below 81 for packages that still expect the older layout.
python -m pip install -U pip wheel 'setuptools<81'
# Same Torch 2.7.1 CUDA 12.8 pin used by the other GPU environments.
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

# Confirm CUDA PyTorch before cloning or downloading weights.
# Quoted heredoc: assert CUDA is visible before cloning or downloading weights.
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA PyTorch is required for PartCrafter"
print(torch.cuda.get_device_name(), torch.version.cuda)
PY

# Clone only when the vendor tree is missing so a previous checkout is kept.
if [[ ! -d vendor/PartCrafter ]]; then
  git clone https://github.com/wgsxm/PartCrafter.git vendor/PartCrafter
fi

# numpy stays below 2. The packages cover inference, mesh export, and configs.
# The pip install line is backslash-continued, so notes stay above that command.
# Runtime stack for PartCrafter inference and mesh export. numpy stays below 2.
# The install line is backslash-continued; comments cannot go inside it.
python -m pip install \
  'numpy<2' scikit-learn 'diffusers==0.35.2' transformers einops huggingface_hub \
  opencv-python trimesh omegaconf scikit-image peft jaxtyping typeguard \
  matplotlib imageio-ffmpeg pyrender colormaps accelerate pillow tqdm

# Prebuilt torch-cluster wheel matching torch 2.7.1 + CUDA 12.8.
# Prebuilt torch-cluster wheel matching torch 2.7.1 and CUDA 12.8.
python -m pip install torch-cluster -f https://data.pyg.org/whl/torch-2.7.1+cu128.html

# PartCrafter weights are required. RMBG-1.4 is optional: a gated or failed
# download prints a message and continues so part splitting can still install.
# Second quoted heredoc downloads wgsxm/PartCrafter weights. RMBG-1.4 is optional:
# a gated or failed download prints a message and continues so part splitting can still install.
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("wgsxm/PartCrafter", local_dir="models/PartCrafter")
try:
    snapshot_download("briaai/RMBG-1.4", local_dir="models/RMBG-1.4")
except Exception as exc:
    print("RMBG weights were not downloaded:", exc)
    print("Add those weights later if background removal is required.")
PY

# Upstream looks for pretrained_weights/PartCrafter and RMBG-1.4. ln -sfn
# replaces an existing symlink without following a directory target.
# Upstream looks under pretrained_weights/. ln -sfn replaces an existing symlink
# without following a directory target.
mkdir -p vendor/PartCrafter/pretrained_weights
ln -sfn "$PWD/models/PartCrafter" vendor/PartCrafter/pretrained_weights/PartCrafter
if [[ -d models/RMBG-1.4 ]]; then
  ln -sfn "$PWD/models/RMBG-1.4" vendor/PartCrafter/pretrained_weights/RMBG-1.4
fi
echo "PartCrafter environment is ready."
