#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
export PIP_RETRIES="${PIP_RETRIES:-10}"
nvidia-smi
# torchmcubes needs nvcc even though the PyTorch wheels already include CUDA.
source ./cuda-env.sh
nvcc --version
PYTHON="$(bash python311.sh)"
"$PYTHON" -m venv .venv
source .venv/bin/activate
python -m pip install -U pip wheel 'setuptools<81' ninja packaging
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python - <<'PY'
import torch
assert torch.cuda.is_available(), 'Check the NVIDIA driver'
print(torch.cuda.get_device_name(), torch.ones(1, device='cuda'))
PY
if [[ ! -d vendor/TripoSR ]]; then
  git clone https://github.com/VAST-AI-Research/TripoSR.git vendor/TripoSR
fi
git -C vendor/TripoSR rev-parse HEAD > .venv/triposr-revision
archs="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | awk 'NF && !seen[$1]++ {print $1}' | paste -sd ';' -)"
export TORCH_CUDA_ARCH_LIST="${archs:-12.0}"
echo "Building torchmcubes for CUDA architectures ${TORCH_CUDA_ARCH_LIST}"
python -m pip install 'numpy<2' 'pybind11' cmake scipy networkx 'scikit-build-core>=1.0'
python -m pip install --no-build-isolation -r vendor/TripoSR/requirements.txt 'numpy<2' 'transformers<4.50' 'huggingface_hub<1' 'rembg[cpu]' 'mcp>=1.9,<2'
python -m pip install manifold3d starlette uvicorn python-multipart
python -m pip check
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('stabilityai/TripoSR', local_dir='models/TripoSR',
                  allow_patterns=['config.yaml','model.ckpt'])
PY
python pipeline.py --test
