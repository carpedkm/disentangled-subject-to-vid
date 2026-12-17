#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${VIDEO_ROOT:?Set VIDEO_ROOT to the video dataset}"
: "${IMAGE_ROOT:?Set IMAGE_ROOT to the Omini image-pair dataset}"
: "${VIDEO_METADATA:?Set VIDEO_METADATA to the video metadata JSON}"

export NCCL_TIMEOUT="${NCCL_TIMEOUT:-1200000}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export WANDB_MODE="${WANDB_MODE:-offline}"

case "${WAN_MODEL:-wan22}" in
  wan21)
    model_id=Wan-AI/Wan2.1-T2V-1.3B
    vae=Wan2.1_VAE.pth
    shape=(--height 480 --width 832)
    batches=(--video_batch_size 6 --batch_size 48 --dataset_num_workers 8)
    ;;
  wan22)
    model_id=Wan-AI/Wan2.2-TI2V-5B
    vae=Wan2.2_VAE.pth
    shape=(--height 704 --width 1280)
    batches=(--video_batch_size 4 --batch_size 56 --dataset_num_workers 18)
    ;;
  *) echo "WAN_MODEL must be wan21 or wan22" >&2; exit 2 ;;
esac

exec accelerate launch --config_file "${S2V_ACCELERATE_CONFIG:-accelerate_config.yaml}" train.py \
  --video_base_path "$VIDEO_ROOT" \
  --dataset_base_path "$IMAGE_ROOT" \
  --pexels_prompt_path "${PEXELS_PROMPT_PATH:-}" \
  --dataset_metadata_path "$VIDEO_METADATA" \
  --omini_metadata_path "${OMINI_METADATA:-$IMAGE_ROOT/metadata_omini200k_update_refined.json}" \
  --model_download_path "${MODEL_LOCAL_PATH:-./models}" \
  --model_id_with_origin_paths "${model_id}:diffusion_pytorch_model*.safetensors,${model_id}:${vae}" \
  "${shape[@]}" --dataset_repeat 1 \
  --lr_scheduler cosine_annealing_warmup --learning_rate 1e-4 --num_epochs 50 \
  --remove_prefix_in_ckpt 'pipe.dit.' --lora_base_model dit \
  --lora_target_modules 'q,k,v,o,ffn.0,ffn.2' --lora_rank 32 \
  --extra_inputs input_image_custom "${batches[@]}" \
  --save_steps 100 \
  --output_path "${TRAIN_OUTPUT:-./outputs/train_${WAN_MODEL:-wan22}}" \
  --stochastic --prob 0.2 --random_image_drop \
  --video_decode_timeout 20 --image_decode_timeout 60 --t5_embed_on_the_fly "$@"
