#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export WANDB_MODE="${WANDB_MODE:-offline}"
export TOKENIZERS_PARALLELISM=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_TIMEOUT=600

exec accelerate launch --config_file "${S2V_ACCELERATE_CONFIG:-accelerate_config.yaml}" train.py \
  --pretrained_model_name_or_path "${COG_BASE_MODEL:-THUDM/CogVideoX-5b}" \
  --instance_data_root "${IMAGE_ROOT:?Set IMAGE_ROOT}" --anno_root "${OMINI_METADATA:?Set OMINI_METADATA}" \
  --video_base_path "${VIDEO_ROOT:?Set VIDEO_ROOT}" --video_anno "${VIDEO_METADATA:?Set VIDEO_METADATA}" \
  --output_dir "${TRAIN_OUTPUT:-./outputs}" --seed 42 --rank 128 --lora_alpha 64 \
  --mixed_precision bf16 --height 480 --width 720 --fps 8 --max_num_frames 49 \
  --gradient_checkpointing --enable_tiling --enable_slicing --omini200k_fixed \
  --decode_video_on_the_fly --video_file_extensions .mp4,.mov,.mkv,.webm,.avi \
  --video_decode_fps 16 --video_decode_timeout 20 --decode_image_on_the_fly \
  --image_decode_left_dir left_images_1280 --image_decode_right_dir right_images_1280 \
  --image_decode_margin 10 --image_random_crop_margin 100 \
  --train_batch_size 32 --num_train_epochs 30 --checkpointing_steps 50 \
  --gradient_accumulation_steps 1 --learning_rate 5e-5 --lr_scheduler cosine_with_restarts \
  --lr_warmup_steps 200 --lr_num_cycles 1 --optimizer adamw --adam_beta1 0.9 \
  --adam_beta2 0.95 --max_grad_norm 1.0 --allow_tf32 --t5_first --vae_add \
  --pos_embed --pos_embed_inf_match --non_shared_pos_embed --add_special --layernorm_fix \
  --joint_train --prob_sample_video 0.2 --random_drop_full --random_drop_prob 0.5 \
  --report_to wandb --fix_ds_size --dataloader_num_workers 20 "$@"
