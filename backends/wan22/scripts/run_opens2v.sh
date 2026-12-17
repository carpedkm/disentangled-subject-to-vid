#!/usr/bin/env bash
# Reconstruct the native step-5200 guidance settings for the Single-Domain dataset.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OPENS2V_ROOT:?Set OPENS2V_ROOT to the directory with Single-Domain_Eval.json and Images/}"
out="${OUTPUT_ROOT:-./outputs/step5200_native_img2p5_txt5p0_full90}"
python_bin="${PYTHON_BIN:-python}"
"$python_bin" scripts/prepare_opens2v_single_domain_manifest.py \
  --input_json "$OPENS2V_ROOT/Single-Domain_Eval.json" \
  --input_image_folder "$OPENS2V_ROOT" --output_manifest "$out/manifest.json" \
  --seed 42 --limit "${LIMIT:--1}"
exec "$python_bin" scripts/wan22_fast_batch120_inference.py \
  --wan_repo_root "$PWD" --manifest_json "$out/manifest.json" \
  --output_dir "$out/videos" --model_local_path "${MODEL_LOCAL_PATH:-../../models}" \
  --lora_path "${LORA_PATH:-../../checkpoints/wan22/step-5200.safetensors}" --lora_alpha 1.0 \
  --gpus "${GPUS:-0}" --seed 42 --seed_mode fixed \
  --height 704 --width 1280 --num_frames 81 --fps 16 --num_steps 50 \
  --cfg_scale 5.0 --phantom_cfg --image_cfg_scale 2.5 --text_cfg_scale 5.0 \
  --prompt_prefix '<cls> ' --ffmpeg_crf 18 --ffmpeg_preset ultrafast "$@"
