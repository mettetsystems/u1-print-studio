#!/usr/bin/env bash
# GPU image-to-3D environment: CUDA PyTorch, TripoSR, and reconstruction weights.
# Role: create .venv, verify CUDA, clone TripoSR, build torchmcubes for every
# local GPU compute capability, download stabilityai/TripoSR config and checkpoint,
# then run pipeline.py --test (STL export without inference).
# Invoked by `make setup-image`, by desktop.sh setup (`make setup-gpu`), and by
# pod/install.sh when the wizard selects image-to-3D. Sources cuda-env.sh because
# torchmcubes compiles against nvcc even though the PyTorch wheels ship CUDA.
# python311.sh supplies the interpreter. desktop.sh studio and mcp use .venv.
# PIP_DEFAULT_TIMEOUT and PIP_RETRIES default high for large wheels.
set -euo pipefail
cd "$(dirname "$0")"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
export PIP_RETRIES="${PIP_RETRIES:-10}"

# Fail early if the NVIDIA driver tools are missing.
nvidia-smi

# torchmcubes needs nvcc even though the PyTorch wheels already include CUDA.
# Locate nvcc if it is not already on PATH. Must be sourced so exports persist.
source ./cuda-env.sh
nvcc --version

PYTHON="$(bash python311.sh)"
"$PYTHON" -m venv .venv
source .venv/bin/activate

# setuptools is capped below 81 because some native TripoSR builds still expect
# the older pkg_resources layout. ninja speeds the torchmcubes compile.
python -m pip install -U pip wheel 'setuptools<81' ninja packaging
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

# Confirm the wheel can see a CUDA device before spending time on native builds.
python - <<'PY'
import torch
assert torch.cuda.is_available(), 'Check the NVIDIA driver'
print(torch.cuda.get_device_name(), torch.ones(1, device='cuda'))
PY

# Clone upstream once. Later runs keep the existing tree and still record HEAD.
if [[ ! -d vendor/TripoSR ]]; then
  git clone https://github.com/VAST-AI-Research/TripoSR.git vendor/TripoSR
fi
git -C vendor/TripoSR rev-parse HEAD > .venv/triposr-revision

# Unique compute capabilities joined with ';' for TORCH_CUDA_ARCH_LIST so
# torchmcubes can extract meshes on both the 5090 and a secondary card such as
# a 2070. Fallback 12.0 is the 5090 capability when nvidia-smi returns nothing.
archs="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | awk 'NF && !seen[$1]++ {print $1}' | paste -sd ';' -)"
export TORCH_CUDA_ARCH_LIST="${archs:-12.0}"
echo "Building torchmcubes for CUDA architectures ${TORCH_CUDA_ARCH_LIST}"

# Build deps for torchmcubes. numpy is kept below 2 for the TripoSR stack.
python -m pip install 'numpy<2' 'pybind11' cmake scipy networkx 'scikit-build-core>=1.0'

# --no-build-isolation lets the TripoSR requirements compile against the torch
# already installed in this venv. transformers is capped below 4.50 for that
# stack. rembg[cpu] avoids a second CUDA build. mcp is for pipeline.py --mcp.
python -m pip install --no-build-isolation -r vendor/TripoSR/requirements.txt 'numpy<2' 'transformers<4.50' 'huggingface_hub<1' 'rembg[cpu]' 'mcp>=1.9,<2'

# Extra packages used by studio.py and pipeline helpers, not by upstream TripoSR.
python -m pip install manifold3d starlette uvicorn python-multipart
python -m pip check

# Download only the config and checkpoint into models/TripoSR. pipeline.py and
# pod/mcp_photo.py look for models/TripoSR/model.ckpt.
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download('stabilityai/TripoSR', local_dir='models/TripoSR',
                  allow_patterns=['config.yaml','model.ckpt'])
PY

# Import and export smoke test. Does not run reconstruction.
python pipeline.py --test
