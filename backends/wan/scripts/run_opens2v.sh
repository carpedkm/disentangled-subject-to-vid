#!/usr/bin/env bash
# Generate the Single-Domain videos with the selected Wan preset.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OPENS2V_ROOT:?Set OPENS2V_ROOT to the directory with Single-Domain_Eval.json and Images/}"
preset="${WAN_MODEL:-wan22}"
case "$preset" in
  wan21) adapter=wan21/adapter.safetensors ;;
  wan22) adapter=wan22/step-5200.safetensors ;;
  *) echo "WAN_MODEL must be wan21 or wan22" >&2; exit 2 ;;
esac
out="${OUTPUT_ROOT:-./outputs/${preset}_opens2v}"
python_bin="${PYTHON_BIN:-python}"
"$python_bin" scripts/prepare_opens2v_single_domain_manifest.py \
  --input_json "$OPENS2V_ROOT/Single-Domain_Eval.json" \
  --input_image_folder "$OPENS2V_ROOT" --output_manifest "$out/manifest.json" \
  --seed 42 --limit "${LIMIT:--1}"
exec "$python_bin" scripts/infer.py --preset "$preset" \
  --wan_repo_root "$PWD" --manifest_json "$out/manifest.json" \
  --output_dir "$out/videos" --model_local_path "${MODEL_LOCAL_PATH:-../../models}" \
  --lora_path "${LORA_PATH:-../../checkpoints/$adapter}" --lora_alpha 1.0 \
  --gpus "${GPUS:-0}" --seed 42 --seed_mode fixed \
  --num_steps 50 --prompt_prefix '<cls> ' "$@"
