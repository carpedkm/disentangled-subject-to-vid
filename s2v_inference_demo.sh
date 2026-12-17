#!/usr/bin/env bash
# Original v1 pipeline. For the current models use s2v.py.
set -euo pipefail
exec python "$(dirname "$0")/src/inference.py" \
  --ref_img_path "${1:?Pass a 720x480 reference image}" \
  --checkpoint_path "${2:?Pass an extracted v1 checkpoint directory}" \
  --prompt "<cls> ${3:?Pass a text prompt}" \
  --output_dir "${4:-./test_output}"
