#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="$(bash python311.sh)"
"$PYTHON" -m venv .text
source .text/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'diffusers==0.35.2' 'transformers==4.55.4' accelerate sentencepiece protobuf 'huggingface_hub<1'
