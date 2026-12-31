#!/usr/bin/env bash
# Text-to-image environment for FLUX.1 and FLUX.2 Klein drafts.
# Role: create .text with CUDA 12.8 PyTorch, Diffusers, Transformers, PEFT (LoRA),
# and Hugging Face Hub. Invoked by `make setup-text`, by desktop.sh setup
# (`make setup-gpu`), and by pod/install.sh when the wizard selects text-to-image.
# python311.sh supplies the interpreter. image_service.py later uses .text when
# vLLM-Omni is not installed. Stage named profile weights separately with make setup-profile.
# PIP_DEFAULT_TIMEOUT and PIP_RETRIES default high because the CUDA wheels are large.
set -euo pipefail
cd "$(dirname "$0")"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
export PIP_RETRIES="${PIP_RETRIES:-10}"

# Resolve Python 3.11, then always run venv against .text (reuses an existing tree).
PYTHON="$(bash python311.sh)"
"$PYTHON" -m venv .text
source .text/bin/activate

# Official CUDA 12.8 wheels. Matches setup.sh, setup-partcrafter.sh, setup-trellis.sh.
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128

# Diffusers 0.37.1 and Transformers 4.55.4 are the Flux stack. peft loads local
# LoRA .safetensors. huggingface_hub is pinned below 1 to match the rest of the repo.
python -m pip install 'diffusers==0.37.1' 'transformers==4.55.4' accelerate sentencepiece protobuf 'huggingface_hub<1' 'peft==0.17.1'
python -c 'from diffusers import FluxPipeline, Flux2KleinPipeline, FluxImg2ImgPipeline'
