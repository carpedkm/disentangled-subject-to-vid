#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Use INSTALL_TORCH=0 for a preinstalled, compatible CUDA build.
if [[ "${INSTALL_TORCH:-1}" == "1" ]]; then
  python -m pip install torch==2.7.1 torchvision==0.22.1 \
    --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu126}"
fi
python -m pip install -e ./diffusers -r requirements.txt
python -m pip check
