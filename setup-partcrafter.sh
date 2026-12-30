#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
export PIP_RETRIES="${PIP_RETRIES:-10}"
PYTHON="$(bash python311.sh)"
nvidia-smi
"$PYTHON" -m venv .partcrafter
source .partcrafter/bin/activate
python -m pip install -U pip wheel 'setuptools<81'
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA PyTorch is required for PartCrafter"
print(torch.cuda.get_device_name(), torch.version.cuda)
PY
if [[ ! -d vendor/PartCrafter ]]; then
  git clone https://github.com/wgsxm/PartCrafter.git vendor/PartCrafter
fi
python -m pip install \
  'numpy<2' scikit-learn 'diffusers==0.35.2' transformers einops huggingface_hub \
  opencv-python trimesh omegaconf scikit-image peft jaxtyping typeguard \
  matplotlib imageio-ffmpeg pyrender colormaps accelerate pillow tqdm
python -m pip install torch-cluster -f https://data.pyg.org/whl/torch-2.7.1+cu128.html
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("wgsxm/PartCrafter", local_dir="models/PartCrafter")
try:
    snapshot_download("briaai/RMBG-1.4", local_dir="models/RMBG-1.4")
except Exception as exc:
    print("RMBG weights were not downloaded:", exc)
    print("Add those weights later if background removal is required.")
PY
mkdir -p vendor/PartCrafter/pretrained_weights
ln -sfn "$PWD/models/PartCrafter" vendor/PartCrafter/pretrained_weights/PartCrafter
if [[ -d models/RMBG-1.4 ]]; then
  ln -sfn "$PWD/models/RMBG-1.4" vendor/PartCrafter/pretrained_weights/RMBG-1.4
fi
echo "PartCrafter environment is ready."
