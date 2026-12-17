# Copyright 2024 The CogView team, Tsinghua University & ZhipuAI and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import math
import os
import shutil
import sys
from tqdm import tqdm
from pathlib import Path
from typing import List, Optional, Tuple, Optional
# from typing import List, Dict, Any, Optional

import numpy as np
import torch
import transformers
import random

from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


from transformers import AutoTokenizer, T5EncoderModel

# ADDED
import json
from transformers import CLIPProcessor, CLIPTokenizer, CLIPTextModel, CLIPVisionModel
import torch.nn as nn
from pipeline import CustomCogVideoXPipeline

import diffusers
from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler, CogVideoXPipeline
from transformer import CogVideoXTransformer3DModel
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    cast_training_params,
    free_memory,
)
from diffusers.utils import check_min_version, convert_unet_state_dict_to_peft, is_wandb_available
from diffusers.utils.torch_utils import is_compiled_module

from training.arg_parser import get_args
from training.model_utils import (
    GradientConflictTracker,
    PCGradBuffer,
    PerceiverCrossAttention,
    ProjectionLayer,
    QFormerAligner,
    ReduceProjectionLayer,
    SequenceAligner,
    SkipProjectionLayer,
    ZeroConv1D,
)
from training.datasets import CombinedDataset, CustomBatchSampler, ImageDataset, VideoDataset, S2VVideoDataset
from training.runtime_utils import (
    log_validation,
    compute_prompt_embeddings,
    prepare_rotary_positional_embeddings,
    get_optimizer,
)

if is_wandb_available():
    import wandb


# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.31.0.dev0")

logger = get_logger(__name__)

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _sorted_checkpoint_dirs(checkpoint_root: str) -> List[str]:
    if not os.path.isdir(checkpoint_root):
        return []
    checkpoint_entries: List[Tuple[int, str]] = []
    for entry in os.listdir(checkpoint_root):
        if not entry.startswith("checkpoint"):
            continue
        parts = entry.split("-")
        if len(parts) < 2:
            continue
        try:
            step_num = int(parts[1])
        except ValueError:
            continue
        checkpoint_entries.append((step_num, entry))
    checkpoint_entries.sort(key=lambda x: x[0])
    return [entry for _, entry in checkpoint_entries]


def _resolve_resume_checkpoint_dir(args, accelerator: Accelerator) -> Tuple[Optional[str], int]:
    checkpoint_dirs = _sorted_checkpoint_dirs(args.output_dir)
    auto_resume_requested = False
    if not args.resume_from_checkpoint and not args.second_stage and checkpoint_dirs:
        args.resume_from_checkpoint = "latest"
        auto_resume_requested = True

    if not args.resume_from_checkpoint:
        return None, 0

    if args.second_stage:
        checkpoint_dir = args.resume_from_checkpoint
        accelerator.print(f"Resuming from checkpoint {checkpoint_dir} for the second stage/joint training")
    else:
        if args.resume_from_checkpoint == "latest":
            checkpoint_dir = os.path.join(args.output_dir, checkpoint_dirs[-1]) if checkpoint_dirs else None
        elif os.path.isabs(args.resume_from_checkpoint):
            checkpoint_dir = args.resume_from_checkpoint
        else:
            checkpoint_dir = os.path.join(args.output_dir, os.path.basename(args.resume_from_checkpoint))

        if checkpoint_dir is None or not os.path.isdir(checkpoint_dir):
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new run."
            )
            args.resume_from_checkpoint = None
            return None, 0

        if auto_resume_requested:
            accelerator.print(
                "resume_from_checkpoint not provided; auto-resuming from the latest checkpoint in output_dir."
            )
        accelerator.print(f"Resuming from checkpoint {os.path.basename(checkpoint_dir)}")

    checkpoint_name = os.path.basename(os.path.normpath(checkpoint_dir))
    try:
        checkpoint_step = int(checkpoint_name.split("-")[1])
    except (IndexError, ValueError):
        checkpoint_step = 0
    return checkpoint_dir, checkpoint_step


def _load_transformer_checkpoint(transformer, checkpoint_dir: str, args, logger):
    lora_state_dict = CogVideoXPipeline.lora_state_dict(checkpoint_dir)
    transformer_state_dict = {
        f"{k.replace('transformer.', '')}": v
        for k, v in lora_state_dict.items()
        if k.startswith("transformer.")
    }
    transformer_state_dict = convert_unet_state_dict_to_peft(transformer_state_dict)
    incompatible_keys = set_peft_model_state_dict(
        transformer,
        transformer_state_dict,
        adapter_name="default",
    )

    if (
        (not args.vae_add)
        and (not args.cross_attend)
        and (not args.cross_attend_text)
        and (not args.qk_replace)
        and (not args.qformer)
    ):
        transformer.T5ProjectionLayer.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "T5ProjectionLayer.pth"), map_location="cpu")
        )
        transformer.CLIPTextProjectionLayer.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "CLIPTextProjectionLayer.pth"), map_location="cpu")
        )
        transformer.CLIPVisionProjectionLayer.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, "CLIPVisionProjectionLayer.pth"), map_location="cpu")
        )
        vision_model_state_dict = torch.load(
            os.path.join(checkpoint_dir, "pytorch_clip_vision_model.bin"),
            map_location="cpu",
        )
        transformer.reference_vision_encoder.load_state_dict(vision_model_state_dict)
    elif args.qformer:
        qformer_state = torch.load(os.path.join(checkpoint_dir, "QformerAligner.pth"), map_location="cpu")
        transformer.QformerAligner.load_state_dict(qformer_state)

    if args.cross_attend:
        cross_attention_state_dict = torch.load(
            os.path.join(checkpoint_dir, "perceiver_cross_attention.pth"),
            map_location="cpu",
        )
        transformer.perceiver_cross_attention.load_state_dict(cross_attention_state_dict)
    if args.cross_attend_text:
        cross_attention_state_dict_text = torch.load(
            os.path.join(checkpoint_dir, "perceiver_cross_attention_text.pth"),
            map_location="cpu",
        )
        transformer.perceiver_cross_attention_text.load_state_dict(cross_attention_state_dict_text)

    if incompatible_keys is not None:
        unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
        if unexpected_keys:
            logger.warning(
                "Loading adapter weights from state_dict led to unexpected keys not found in the model: %s",
                unexpected_keys,
            )


def _build_validation_pipeline(
    args,
    accelerator: Accelerator,
    transformer,
    text_encoder,
    clip_tokenizer,
    clip_text_encoder,
    vae,
    scheduler,
    weight_dtype,
    unwrap_model,
):
    inference_vae = vae
    if inference_vae is None:
        inference_vae = AutoencoderKLCogVideoX.from_pretrained(
            args.pretrained_model_name_or_path,
            subfolder="vae",
            revision=args.revision,
            variant=args.variant,
        )
        inference_vae.requires_grad_(False)

    if args.enable_slicing:
        inference_vae.enable_slicing()
    if args.enable_tiling:
        inference_vae.enable_tiling()
    inference_vae.to(accelerator.device, dtype=weight_dtype)

    return CustomCogVideoXPipeline.from_pretrained(
        args.pretrained_model_name_or_path,
        transformer=unwrap_model(transformer),
        text_encoder=unwrap_model(text_encoder),
        clip_tokenizer=clip_tokenizer,
        clip_text_encoder=unwrap_model(clip_text_encoder),
        vae=inference_vae,
        scheduler=scheduler,
        revision=args.revision,
        variant=args.variant,
        torch_dtype=weight_dtype,
        customization=True,
        zero_conv_add=args.zero_conv_add,
        vae_add=args.vae_add,
        cross_attend=args.cross_attend,
        cross_attend_text=args.cross_attend_text,
        qk_replace=args.qk_replace,
    )


def _run_validation_passes(
    args,
    accelerator: Accelerator,
    logger,
    pipe,
    epoch: int,
    ckpt_step: int,
    concatenated_all: bool,
    reduce_token: bool,
    train_dataset=None,
):
    if args.seen_validation:
        args.validation_reference_image = "../seen_samples/omini_right/"

    if not args.quali_sampling:
        if train_dataset is None:
            raise ValueError("train_dataset is required when running non-quali validation.")
        ref_images = os.listdir(args.validation_reference_image)
        for ref_name in ref_images:
            validation_ref_img = os.path.join(args.validation_reference_image, ref_name)
            vid_id = ref_name.split(".")[0]
            validation_prompt = train_dataset.val_instance_prompt_dict[vid_id]
            pipeline_args = {
                "prompt": validation_prompt,
                "guidance_scale": args.guidance_scale,
                "use_dynamic_cfg": args.use_dynamic_cfg,
                "validation_reference_image": validation_ref_img,
                "height": args.height_val,
                "width": args.width_val,
                "eval": True,
                "concatenated_all": concatenated_all,
                "reduce_token": reduce_token,
                "add_token": args.add_token,
                "zero_conv_add": args.zero_conv_add,
                "vae_add": args.vae_add,
                "pos_embed": args.pos_embed if args.second_stage is not True else True,
                "cross_attend": args.cross_attend,
                "cross_attend_text": args.cross_attend_text,
                "input_noise_fix": args.input_noise_fix,
                "output_dir": args.output_dir,
                "save_every_timestep": args.save_every_timestep,
                "layernorm_fix": args.layernorm_fix if args.second_stage is not True else True,
                "text_only_norm_final": args.text_only_norm_final,
                "non_shared_pos_embed": args.non_shared_pos_embed,
            }
            log_validation(
                pipe=pipe,
                args=args,
                accelerator=accelerator,
                pipeline_args=pipeline_args,
                epoch=epoch,
                ckpt_step=ckpt_step,
                phase_name=args.phase_name,
                logger=logger,
            )
        return

    if not args.test_prompt_path or not os.path.exists(args.test_prompt_path):
        raise FileNotFoundError(f"Test prompt path does not exist: {args.test_prompt_path}")

    with open(args.test_prompt_path, "r") as f:
        test_prompts = json.load(f)

    test_prompt_list = list(test_prompts.keys())
    total_prompts = len(test_prompt_list)
    print(f"[INFO] TOTAL {total_prompts} TEST PROMPTS LOADED")
    base_per_shard = total_prompts // args.quali_total_shards
    remainder = total_prompts % args.quali_total_shards
    start_idx = args.quali_shard * base_per_shard + min(args.quali_shard, remainder)
    end_idx = start_idx + base_per_shard + (1 if args.quali_shard < remainder else 0)
    print(
        f"[INFO] SHARD {args.quali_shard}/{args.quali_total_shards} "
        f"HANDLES [{start_idx}, {end_idx}) WITH {end_idx - start_idx} PROMPTS"
    )

    if args.opens2v_eval_single:
        for test_idx in tqdm(range(start_idx, end_idx)):
            test_id = test_prompt_list[test_idx]
            test_ref_img_path = test_prompts[test_id]["img_paths"][0]
            test_ref_img_path = os.path.join(os.path.dirname(args.test_prompt_path), test_ref_img_path)
            prompt = "<cls> " + test_prompts[test_id]["prompt"]
            print(f"[INFO] TEST PROMPT INDEX:{test_id} PROMPT:{prompt}")
            pipeline_args = {
                "prompt": prompt,
                "guidance_scale": args.guidance_scale,
                "use_dynamic_cfg": args.use_dynamic_cfg,
                "validation_reference_image": test_ref_img_path,
                "height": args.height_val,
                "width": args.width_val,
                "eval": True,
                "concatenated_all": concatenated_all,
                "reduce_token": reduce_token,
                "add_token": args.add_token,
                "zero_conv_add": args.zero_conv_add,
                "vae_add": args.vae_add,
                "pos_embed": args.pos_embed if args.second_stage is not True else True,
                "cross_attend": args.cross_attend,
                "cross_attend_text": args.cross_attend_text,
                "input_noise_fix": args.input_noise_fix,
                "output_dir": args.output_dir,
                "save_every_timestep": args.save_every_timestep,
                "layernorm_fix": args.layernorm_fix if args.second_stage is not True else True,
                "text_only_norm_final": args.text_only_norm_final,
                "non_shared_pos_embed": args.non_shared_pos_embed,
            }
            log_validation(
                pipe=pipe,
                args=args,
                accelerator=accelerator,
                pipeline_args=pipeline_args,
                epoch=epoch,
                ckpt_step=ckpt_step,
                phase_name=args.phase_name,
                logger=logger,
                test_prompt_subject=test_id,
                prompt_index=0,
                test_id=test_id,
            )
        return

    for test_prompt_subject in test_prompt_list[start_idx:end_idx]:
        prompts = test_prompts[test_prompt_subject]
        validation_ref_img = os.path.join(
            args.validation_reference_image,
            f"{test_prompt_subject}-Picsart-AiImageEnhancer.png",
        )
        print("[INFO] REFERENCE IMAGE PATH:", validation_ref_img)
        for prompt_index, prompt_text in enumerate(prompts[: args.num_of_prompts]):
            prompt = "<cls> " + prompt_text
            print(
                "[INFO] TEST PROMPT SUBJECT:",
                test_prompt_subject,
                " PROMPT INDEX:",
                prompt_index,
                " PROMPT:",
                prompt,
            )
            pipeline_args = {
                "prompt": prompt,
                "guidance_scale": args.guidance_scale,
                "use_dynamic_cfg": args.use_dynamic_cfg,
                "validation_reference_image": validation_ref_img,
                "height": args.height_val,
                "width": args.width_val,
                "eval": True,
                "concatenated_all": concatenated_all,
                "reduce_token": reduce_token,
                "add_token": args.add_token,
                "zero_conv_add": args.zero_conv_add,
                "vae_add": args.vae_add,
                "pos_embed": args.pos_embed if args.second_stage is not True else True,
                "cross_attend": args.cross_attend,
                "cross_attend_text": args.cross_attend_text,
                "input_noise_fix": args.input_noise_fix,
                "output_dir": args.output_dir,
                "save_every_timestep": args.save_every_timestep,
                "layernorm_fix": args.layernorm_fix if args.second_stage is not True else True,
                "text_only_norm_final": args.text_only_norm_final,
                "non_shared_pos_embed": args.non_shared_pos_embed,
            }
            log_validation(
                pipe=pipe,
                args=args,
                accelerator=accelerator,
                pipeline_args=pipeline_args,
                epoch=epoch,
                ckpt_step=ckpt_step,
                phase_name=args.phase_name,
                logger=logger,
                test_prompt_subject=test_prompt_subject,
                prompt_index=prompt_index,
            )


def _run_inference_only(
    args,
    accelerator: Accelerator,
    logger,
    transformer,
    text_encoder,
    clip_tokenizer,
    clip_text_encoder,
    vae,
    scheduler,
    weight_dtype,
    unwrap_model,
    concatenated_all: bool,
    reduce_token: bool,
):
    checkpoint_dir, ckpt_step = _resolve_resume_checkpoint_dir(args, accelerator)
    if checkpoint_dir is None:
        raise ValueError(
            "Inference requires a valid checkpoint. Set --resume_from_checkpoint or keep checkpoints in --output_dir."
        )

    accelerator.print(f"[INFO] Loading inference checkpoint from {checkpoint_dir}")
    _load_transformer_checkpoint(unwrap_model(transformer), checkpoint_dir, args, logger)

    pipe = _build_validation_pipeline(
        args=args,
        accelerator=accelerator,
        transformer=transformer,
        text_encoder=text_encoder,
        clip_tokenizer=clip_tokenizer,
        clip_text_encoder=clip_text_encoder,
        vae=vae,
        scheduler=scheduler,
        weight_dtype=weight_dtype,
        unwrap_model=unwrap_model,
    )
    try:
        _run_validation_passes(
            args=args,
            accelerator=accelerator,
            logger=logger,
            pipe=pipe,
            epoch=0,
            ckpt_step=ckpt_step,
            concatenated_all=concatenated_all,
            reduce_token=reduce_token,
        )
    finally:
        del pipe
        free_memory()
    accelerator.wait_for_everyone()


def main(args):
    print("Start")
    t5_first = args.t5_first
    concatenated_all = args.concatenated_all
    reduce_token = args.reduce_token
    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
            " Please use `huggingface-cli login` to authenticate with the Hub."
        )

    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )
    print("Log dir set")
    logging_dir = Path(args.output_dir, args.logging_dir)
    print("Acceleration config set")
    # Accelerator setup
    # FIXME -> wandb name setup
    project_name = "video_customization_consis_id_style"
    experiment_name = os.path.splitext(os.path.basename(args.output_dir))[0]
    os.environ["WANDB_NAME"] = experiment_name
    print("Before accelerator setup")
    print("Starting ProjectConfiguration setup")
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir,
        logging_dir=logging_dir,
    )
    #   name=experiment_name)
    # DistributedDataParallelKwargs setup for gradient checkpointing and unused parameters and mixed precision
    # what is distributed dataparallel kwargs here?
    # find_unused_parameters: If True, find_unused_parameters will be passed to DistributedDataParallel.
    print("Finished ProjectConfiguration setup")
    print("Before DistributedDataParallelKwargs setup")
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    print("Finished DistributedDataParallelKwargs setup")
    print("Before accelerator initialization")
    # Accelerator setup
    print("Accelerator setup")
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,  # gradient accumulation steps
        mixed_precision=args.mixed_precision,  # mixed precision training
        log_with=args.report_to,  # logging to wandb
        project_config=accelerator_project_config,  # project configuration
        # kwargs_handlers=[kwargs], # DistributedDataParallelKwargs setup
    )
    print("Accelerator setup done")

    # Disable AMP for MPS.
    if torch.backends.mps.is_available():
        accelerator.native_amp = False

    if args.report_to == "wandb":
        print("Wandb setup")
        if not is_wandb_available():
            raise ImportError("Make sure to install wandb if you want to use it for logging during training.")

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    if args.inference and args.quali_sampling and accelerator.num_processes > 1:
        manual_quali = ("--quali_shard" in sys.argv) or ("--quali_total_shards" in sys.argv)
        if not manual_quali:
            args.quali_total_shards = accelerator.num_processes
            args.quali_shard = accelerator.process_index
            accelerator.print(
                f"[INFO] Auto-assign quali shard {args.quali_shard}/{args.quali_total_shards} "
                f"(world size={accelerator.num_processes})"
            )

    # Handle the repository creation
    if accelerator.is_main_process:  # main process
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        if args.push_to_hub:
            repo_id = create_repo(
                repo_id=args.hub_model_id or Path(args.output_dir).name,
                exist_ok=True,
            ).repo_id

    # Prepare models and scheduler
    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="tokenizer", revision=args.revision
    )
    if args.add_special:
        if args.add_multiple_special:
            special_token = {"additional_special_tokens": ["<cls>", "<a>", "<b>", "<c>"]}
        else:
            special_token = {"additional_special_tokens": ["<cls>"]}
        tokenizer.add_special_tokens(special_token)

    text_encoder = T5EncoderModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision
    )
    if args.add_special:
        text_encoder.resize_token_embeddings(len(tokenizer))

    # Prepare additional model and scheduler (CLIP) for prompt encoding in customization
    clip_tokenizer = CLIPTokenizer.from_pretrained(
        "openai/clip-vit-base-patch16"
    )  # You can change to another version if needed
    clip_text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch16")
    clip_text_encoder.to(accelerator.device, dtype=torch.float16)

    # SHOULD BE MOVED TO THE COGVIDEOX MODEL PIPELINE FOR DEEPSPEED / ACCELERATOR PREPARE AT ONCE FOR FINETUNING VISION MODEL OF CLIP
    clip_processor = None if args.inference else CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
    # clip_vision_model = CLIPVisionModelWithLoRA # CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16")
    # clip_vision_base_model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16")
    # clip_vision_model = CLIPVisionModelWithLoRA(clip_vision_base_model.config)
    # clip_vision_model.to("cuda")  # If GPU is available
    ### SHOULD BE MOVED UP TO HERE FOR DEEPSPEED / ACCELERATOR PREPARE AT ONCE FOR FINETUNING CLIP VISION MODEL

    # SHOULD BE MOVED TO THE COGVIDEOX MODEL PIPELINE FOR DEEPSPEED / ACCELERATOR PREPARE AT ONCE FOR FINETUNING TEXT AND VISION PROJECTION LAYERS
    # T5ProjectionLayer = ProjectionLayer(in_features=4096, out_features=4096).to(dtype=torch.bfloat16)
    # CLIPTextProjectionLayer = ProjectionLayer(in_features=512, out_features=4096).to(dtype=torch.bfloat16)
    # CLIPVisionProjectionLayer = ProjectionLayer(in_features=768, out_features=4096).to(dtype=torch.bfloat16)

    # T5ProjectionLayer.to("cuda")
    # CLIPTextProjectionLayer.to("cuda")
    # CLIPVisionProjectionLayer.to("cuda")
    ### SHOULD BE MOVED UP TO HERE FOR DEEPSPEED / ACCELERATOR PREPARE AT ONCE FOR FINETUNING TEXT AND VISION PROJECTION LAYERS

    # CogVideoX-2b weights are stored in float16
    # CogVideoX-5b and CogVideoX-5b-I2V weights are stored in bfloat16
    print("Loading CogVideoX Transformer model")
    load_dtype = torch.bfloat16 if "5b" in args.pretrained_model_name_or_path.lower() else torch.float16
    transformer = CogVideoXTransformer3DModel.from_pretrained(  # DECLARE
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        torch_dtype=load_dtype,
        revision=args.revision,
        variant=args.variant,
        customization=True,
        concatenated_all=concatenated_all,
        reduce_token=reduce_token,
        zero_conv_add=args.zero_conv_add,
        vae_add=args.vae_add,
        cross_attend=args.cross_attend,
        cross_attend_text=args.cross_attend_text,
        cross_attn_interval=args.cross_attn_interval,
        local_reference_scale=args.local_reference_scale,
        # cross_inner_dim=args.cross_inner_dim,
        cross_attn_dim_head=args.cross_attn_dim_head,
        cross_attn_num_heads=args.cross_attn_num_head,
        qk_replace=args.qk_replace,
        qformer=args.qformer,
        second_stage=args.second_stage,
        # cross_attn_kv_dim=args.cross_attn_kv_dim,
    )
    print("Done - CogVideoX Transformer model loaded")

    # Initialize gradient conflict tracker if enabled
    if args.gradient_conflict_logging:
        gradient_tracker = GradientConflictTracker()
        logger.info("Gradient conflict tracking initialized")
    pcgrad_buffer = None
    grad_alignment_interval = max(1, getattr(args, "gradient_alignment_interval"))
    needs_pcgrad_buffer = bool(args.grad_orthog or args.capture_pre_sync_grads)
    if needs_pcgrad_buffer:
        pcgrad_buffer = PCGradBuffer(
            max_size=getattr(args, "grad_buffer_size", 8),
            force_full_orthog=args.force_full_orthog,
        )
        if args.grad_orthog:
            logger.info("PCGrad buffer initialized (force_full_orthog=%s).", args.force_full_orthog)
        elif args.capture_pre_sync_grads:
            logger.info("Pre-sync gradient capture buffer initialized (PCGrad disabled).")
    capture_pre_sync = bool(args.capture_pre_sync_grads and pcgrad_buffer is not None)
    pre_sync_state = {"buffer": None, "slices": {}, "domain": None, "handles": []}
    grad_norm_logging_enabled = bool(
        args.gradient_conflict_logging and getattr(args, "grad_norm_logging", False)
    )
    if args.grad_norm_logging and not args.gradient_conflict_logging:
        logger.warning(
            "--grad_norm_logging has no effect unless --gradient_conflict_logging is also enabled."
        )
        grad_norm_logging_enabled = False
    if grad_norm_logging_enabled and not capture_pre_sync:
        raise ValueError(
            "--grad_norm_logging requires --capture_pre_sync_grads so gradients are recorded before all-reduce."
        )
    grad_norm_state = {"warned_missing_flat": False}

    def _prepare_pre_sync_capture(domain: str) -> None:
        if not capture_pre_sync:
            return
        pre_sync_state["domain"] = domain
        buffer = pre_sync_state.get("buffer")
        if buffer is not None:
            buffer.zero_()

    def _pop_pre_sync_flat() -> Optional[torch.Tensor]:
        if not capture_pre_sync:
            return None
        buffer = pre_sync_state.get("buffer")
        flat = None
        if buffer is not None:
            flat = buffer.detach().cpu()
            buffer.zero_()
        pre_sync_state["domain"] = None
        return flat

    def _log_pre_sync_grad_norm(flat_tensor: Optional[torch.Tensor], batch_type: str, step: int) -> None:
        if not grad_norm_logging_enabled:
            return
        if flat_tensor is None:
            if not grad_norm_state["warned_missing_flat"] and accelerator.is_main_process:
                logger.warning(
                    "Grad norm logging enabled but no pre-sync gradients were captured; skipping further grad norm logs."
                )
                grad_norm_state["warned_missing_flat"] = True
            return
        norm_value = flat_tensor.to(dtype=torch.float64).norm().item()
        if accelerator.is_main_process:
            logger.info(f"Pre-sync grad norm ({batch_type}) = {norm_value:.6e}")
        if wandb is not None and wandb.run is not None:
            wandb.log({f"gradient_norm/{batch_type}": norm_value}, step=step, commit=False)

    # Initialize submodules
    if args.second_stage:
        pass
    else:
        if (
            (not args.vae_add)
            and (not args.cross_attend)
            and (not args.cross_attend_text)
            and (not args.qk_replace)
            and (not args.qformer)
        ):
            transformer.reference_vision_encoder = CLIPVisionModel.from_pretrained(
                "openai/clip-vit-base-patch16"
            )
        if args.qformer is True:
            transformer.QformerAligner = QFormerAligner(model_name="Salesforce/blip2-opt-2.7b")
            transformer.QformerAligner.qformer.requires_grad_(True)
            transformer.QformerAligner.fc.requires_grad_(True)
        else:
            if (args.vae_add or args.qk_replace) and (not args.cross_attend) and (not args.cross_attend):
                # transformer.CLIPTextProjectionLayer = None
                # transformer.CLIPVisionProjectionLayer = None
                # transformer.CLIPTextProjectionLayer2 = None
                # transformer.CLIPVisionProjectionLayer2 = None
                # transformer.T5ProjectionLayer = None
                pass
            elif (
                (not args.vae_add)
                and (not args.cross_attend)
                and (not args.cross_attend_text)
                and (not args.qk_replace)
            ):
                if args.zero_conv_add:
                    transformer.text_sequence_aligner = SequenceAligner(77, 226)
                    transformer.vision_sequence_aligner = SequenceAligner(197, 226)

                    transformer.CLIPTextProjectionLayer = ZeroConv1D(in_dim=512, out_dim=4096)
                    transformer.CLIPVisionProjectionLayer = ZeroConv1D(in_dim=768, out_dim=4096)
                    transformer.CLIPTextProjectionLayer2 = ZeroConv1D(in_dim=4096, out_dim=4096)
                    transformer.CLIPVisionProjectionLayer2 = ZeroConv1D(in_dim=4096, out_dim=4096)
                    transformer.T5ProjectionLayer = SkipProjectionLayer(4096, 4096)
                    with torch.no_grad():
                        transformer.T5ProjectionLayer.projection.weight.fill_(0.0)
                        if transformer.T5ProjectionLayer.projection.bias is not None:
                            transformer.T5ProjectionLayer.projection.bias.fill_(0.0)

                    # Learnable single parameter
                    # transformer.alpha = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float16))
                    # transformer.beta = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float16))

                    # requries grad True
                    transformer.CLIPTextProjectionLayer.requires_grad_(True)
                    transformer.CLIPVisionProjectionLayer.requires_grad_(True)
                    transformer.CLIPTextProjectionLayer2.requires_grad_(True)
                    transformer.CLIPVisionProjectionLayer2.requires_grad_(True)
                    transformer.reference_vision_encoder.requires_grad_(True)
                    transformer.T5ProjectionLayer.requires_grad_(True)

                    # transformer.alpha.requires_grad_(True)
                    # transformer.beta.requires_grad_(True)

                else:
                    if args.add_token is True:
                        transformer.T5ProjectionLayer = ProjectionLayer(in_features=4096, out_features=4096)
                        with torch.no_grad():
                            transformer.T5ProjectionLayer.projection.weight.fill_(1.0)
                            if transformer.T5ProjectionLayer.projection.bias is not None:
                                transformer.T5ProjectionLayer.projection.bias.fill_(1.0)
                        transformer.CLIPTextProjectionLayer = ProjectionLayer(
                            in_features=77, out_features=226
                        )
                        with torch.no_grad():
                            transformer.CLIPTextProjectionLayer.projection.weight.fill_(0.0)
                            if transformer.CLIPTextProjectionLayer.projection.bias is not None:
                                transformer.CLIPTextProjectionLayer.projection.bias.fill_(0.0)
                        transformer.CLIPVisionProjectionLayer = ProjectionLayer(
                            in_features=197, out_features=226
                        )
                        with torch.no_grad():
                            transformer.CLIPVisionProjectionLayer.projection.weight.fill_(0.0)
                            if transformer.CLIPVisionProjectionLayer.projection.bias is not None:
                                transformer.CLIPVisionProjectionLayer.projection.bias.fill_(0.0)
                        # Requires grad true
                        transformer.reference_vision_encoder.requires_grad_(True)
                        transformer.T5ProjectionLayer.requires_grad_(True)
                        transformer.CLIPTextProjectionLayer.requires_grad_(True)
                        transformer.CLIPVisionProjectionLayer.requires_grad_(True)
                    else:
                        if reduce_token is not True:
                            transformer.T5ProjectionLayer = SkipProjectionLayer(
                                in_features=4096, out_features=4096
                            )
                            with torch.no_grad():
                                transformer.T5ProjectionLayer.projection.weight.fill_(0.0)
                                if transformer.T5ProjectionLayer.projection.bias is not None:
                                    transformer.T5ProjectionLayer.projection.bias.fill_(0.0)
                            # Requires grad true
                            transformer.reference_vision_encoder.requires_grad_(True)
                            transformer.T5ProjectionLayer.requires_grad_(True)

                            # if concatenated_all:
                            transformer.CLIPTextProjectionLayer = ProjectionLayer(
                                in_features=512, out_features=4096
                            )
                            with torch.no_grad():
                                transformer.CLIPTextProjectionLayer.projection.weight.fill_(0.0)
                                if transformer.CLIPTextProjectionLayer.projection.bias is not None:
                                    transformer.CLIPTextProjectionLayer.projection.bias.fill_(0.0)
                            transformer.CLIPVisionProjectionLayer = ProjectionLayer(
                                in_features=768, out_features=4096
                            )
                            with torch.no_grad():
                                transformer.CLIPVisionProjectionLayer.projection.weight.fill_(0.0)
                                if transformer.CLIPVisionProjectionLayer.projection.bias is not None:
                                    transformer.CLIPVisionProjectionLayer.projection.bias.fill_(0.0)
                            # Requires grad true
                            transformer.CLIPTextProjectionLayer.requires_grad_(True)
                            transformer.CLIPVisionProjectionLayer.requires_grad_(True)
                        else:
                            transformer.reference_vision_encoder = CLIPVisionModel.from_pretrained(
                                "openai/clip-vit-base-patch16"
                            )
                            transformer.T5ProjectionLayer = ReduceProjectionLayer(
                                in_features=500, out_features=226
                            )
                            with torch.no_grad():
                                transformer.T5ProjectionLayer.projection.weight.fill_(0.0)
                                if transformer.T5ProjectionLayer.projection.bias is not None:
                                    transformer.T5ProjectionLayer.projection.bias.fill_(0.0)
                            # Requires grad true
                            transformer.reference_vision_encoder.requires_grad_(True)
                            transformer.T5ProjectionLayer.requires_grad_(True)
            elif args.cross_attend or args.cross_attend_text:
                if args.cross_attend:
                    print("Loading PERCEIVER CROSS ATTENTION")
                    perceiver_cross_attention = None
                    local_reference_scale = args.local_reference_scale
                    num_cross_attn = 42 // args.cross_attn_interval
                    cross_inner_dim = 3072
                    cross_attn_dim_head = args.cross_attn_dim_head
                    cross_attn_num_head = args.cross_attn_num_head
                    # cross_attn_kv_dim =  int(cross_inner_dim / 3 * 2)
                    cross_attn_kv_dim = 3072
                    transformer.perceiver_cross_attention = nn.ModuleList(
                        [
                            PerceiverCrossAttention(
                                dim=cross_inner_dim,
                                dim_head=cross_attn_dim_head,
                                heads=cross_attn_num_head,
                                kv_dim=cross_attn_kv_dim,
                            ).to(dtype=torch.bfloat16)
                            for _ in range(num_cross_attn)
                        ]
                    )
                    transformer.perceiver_cross_attention.requires_grad_(True)
                if args.cross_attend_text:
                    print("Loading PERCEIVER CROSS ATTENTION FOR TEXT")
                    perceiver_cross_attention_text = None
                    local_reference_scale = args.local_reference_scale
                    num_cross_attn = 42 // args.cross_attn_interval
                    cross_inner_dim = 3072
                    cross_attn_dim_head = args.cross_attn_dim_head
                    cross_attn_num_head = args.cross_attn_num_head
                    cross_attn_kv_dim = 3072
                    transformer.perceiver_cross_attention_text = nn.ModuleList(
                        [
                            PerceiverCrossAttention(
                                dim=cross_inner_dim,
                                dim_head=cross_attn_dim_head,
                                heads=cross_attn_num_head,
                                kv_dim=cross_attn_kv_dim,
                            ).to(dtype=torch.bfloat16)
                            for _ in range(num_cross_attn)
                        ]
                    )
    # Print out parameter names to verify # FOR DEBUGGING
    # for name, param in transformer.named_parameters():
    #     if param.requires_grad:
    #         print(f"{name}: {param.size()}")

    ## ADCDITIONAL projection l
    use_runtime_vae = (
        args.inference or (not args.use_latent) or getattr(args, "decode_image_on_the_fly", False)
    )
    if use_runtime_vae:
        print("Loading CogVideoX VAE model")
        vae = AutoencoderKLCogVideoX.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision, variant=args.variant
        )
        if args.enable_slicing:
            vae.enable_slicing()
        if args.enable_tiling:
            vae.enable_tiling()
        vae.requires_grad_(False)
        print("Done - CogVideoX VAE model loaded")
    else:
        vae = None
        print("Not loading CogVideoX VAE model --> using VAE latents directly!..")
    print("Loading CogVideoX Scheduler model")
    scheduler = CogVideoXDPMScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )

    # We only train the additional adapter LoRA layers
    text_encoder.requires_grad_(False)
    transformer.requires_grad_(False)

    # Do Not Train CLIP text encoder
    clip_text_encoder.requires_grad_(False)
    # Train CLIP image encoder
    # SHOULD BE MOVED TO THE COGVIDEOX MODEL PIPELINE FOR DEEPSPEED / ACCELERATOR PREPARE AT ONCE FOR FINETUNING VISION MODEL OF CLIP
    # clip_vision_model.requires_grad_(True)
    ### SHOULD BE MOVED UP TO HERE FOR DEEPSPEED / ACCELERATOR PREPARE AT ONCE FOR FINETUNING VISION MODEL OF CLIP

    # For mixed precision training we cast all non-trainable weights (vae, text_encoder and transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.state.deepspeed_plugin:
        # DeepSpeed is handling precision, use what's in the DeepSpeed config
        if (
            "fp16" in accelerator.state.deepspeed_plugin.deepspeed_config
            and accelerator.state.deepspeed_plugin.deepspeed_config["fp16"]["enabled"]
        ):
            weight_dtype = torch.float16
        if (
            "bf16" in accelerator.state.deepspeed_plugin.deepspeed_config
            and accelerator.state.deepspeed_plugin.deepspeed_config["bf16"]["enabled"]
        ):
            weight_dtype = torch.float16
    else:
        if accelerator.mixed_precision == "fp16":
            weight_dtype = torch.float16
        elif accelerator.mixed_precision == "bf16":
            weight_dtype = torch.bfloat16

    if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
        # due to pytorch#99272, MPS does not yet support bfloat16.
        raise ValueError(
            "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
        )

    text_encoder.to(accelerator.device, dtype=weight_dtype)
    transformer.to(accelerator.device, dtype=weight_dtype)
    if use_runtime_vae:
        vae.to(accelerator.device, dtype=weight_dtype)

    if args.gradient_checkpointing and not args.inference:
        transformer.enable_gradient_checkpointing()

    # now we will add new LoRA weights to the attention layers
    # transformer_lora_config = LoraConfig(
    #     r=args.rank,
    #     lora_alpha=args.lora_alpha,
    #     init_lora_weights=True,
    #     target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    # )
    unfreeze_modules = [
        "perceiver_cross_attention",
        "perceiver_cross_attention_text",
        "QformerAligner.qformer",
        "QformerAligner.fc",
    ]
    transformer_lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.lora_alpha,
        init_lora_weights=True,
        target_modules=[
            "to_k",
            "to_q",
            "to_v",
            "to_out.0",
            "proj",
            "text_proj",
            "norm1.linear",
            "norm2.linear",
            "ff.net.2",
        ],  # "time_embedding.linear_1", "time_embedding.linear_2"],
        exclude_modules=unfreeze_modules,
    )
    # need to also train cross_attention layer separately wholely, not with LoRA

    transformer.add_adapter(transformer_lora_config)
    print(transformer.active_adapters)

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    if args.inference:
        _run_inference_only(
            args=args,
            accelerator=accelerator,
            logger=logger,
            transformer=transformer,
            text_encoder=text_encoder,
            clip_tokenizer=clip_tokenizer,
            clip_text_encoder=clip_text_encoder,
            vae=vae,
            scheduler=scheduler,
            weight_dtype=weight_dtype,
            unwrap_model=unwrap_model,
            concatenated_all=concatenated_all,
            reduce_token=reduce_token,
        )
        return

    # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
    def save_model_hook(models, weights, output_dir):
        if accelerator.is_main_process:
            transformer_lora_layers_to_save = None
            vision_model_lora_layers_to_save = None

            for model in models:
                # Use 'unwrap_model' to handle any wrapped model cases
                unwrapped_model = unwrap_model(model)
                print(f"Unwrapped model class: {unwrapped_model.__class__}")  # Add this line for debugging
                # Check for CogVideoX transformer
                if isinstance(unwrapped_model, type(unwrap_model(transformer))):
                    transformer_lora_layers_to_save = get_peft_model_state_dict(model)

                    if (
                        (not args.vae_add)
                        and (not args.cross_attend)
                        and (not args.cross_attend_text)
                        and (not args.qk_replace)
                        and (not args.qformer)
                    ):
                        # Save ProjectionLayer state_dicts
                        projection_layers_state_dict = {
                            "T5ProjectionLayer": unwrapped_model.T5ProjectionLayer.state_dict(),
                            "CLIPTextProjectionLayer": unwrapped_model.CLIPTextProjectionLayer.state_dict(),
                            "CLIPVisionProjectionLayer": unwrapped_model.CLIPVisionProjectionLayer.state_dict(),
                        }
                        if args.zero_conv_add:
                            projection_layers_state_dict["CLIPTextProjectionLayer2"] = (
                                unwrapped_model.CLIPTextProjectionLayer2.state_dict()
                            )
                            projection_layers_state_dict["CLIPVisionProjectionLayer2"] = (
                                unwrapped_model.CLIPVisionProjectionLayer2.state_dict()
                            )
                        # Save CLIPVisionModel state_dict
                        vision_model_state_dict = unwrapped_model.reference_vision_encoder.state_dict()
                    elif args.qformer is True:
                        qformer_state = unwrapped_model.QformerAligner.state_dict()
                    if args.cross_attend or args.cross_attend_text:
                        if args.cross_attend:
                            cross_attention_layer_state_dict = (
                                unwrapped_model.perceiver_cross_attention.state_dict()
                            )
                        if args.cross_attend_text:
                            cross_attention_layer_state_dict_text = (
                                unwrapped_model.perceiver_cross_attention_text.state_dict()
                            )

                # Raise an error for unexpected models
                else:
                    raise ValueError(f"Unexpected save model: {unwrapped_model.__class__}")

                # Ensure to pop weight so that the corresponding model is not saved again
                weights.pop()

            # Save LoRA weights for CogVideoX
            # if args.second_stage:
            #     CogVideoXPipeline.save_lora_weights(
            #         output_dir,
            #         weight_name="pytorch_lora_weights_transformer_second_stage.safetensors",
            #         transformer_lora_layers=transformer_lora_layers_to_save,
            #     )
            # else:
            if transformer_lora_layers_to_save:
                CogVideoXPipeline.save_lora_weights(
                    output_dir,
                    weight_name="pytorch_lora_weights_transformer.safetensors",
                    transformer_lora_layers=transformer_lora_layers_to_save,
                )
            if (
                (not args.vae_add)
                and (not args.cross_attend)
                and (not args.cross_attend_text)
                and (not args.qk_replace)
                and (not args.qformer)
            ):
                # Save Projection Layer weights
                for name, state_dict in projection_layers_state_dict.items():
                    save_path = os.path.join(output_dir, f"{name}.pth")
                    torch.save(state_dict, save_path)

                # Save CLIPVisionModel weights
                if vision_model_state_dict is not None:
                    save_path = os.path.join(output_dir, "pytorch_clip_vision_model.bin")
                    torch.save(vision_model_state_dict, save_path)
            elif args.qformer is True:
                # Save QFormer weights
                save_path = os.path.join(output_dir, "QformerAligner.pth")
                torch.save(qformer_state, save_path)
            if args.cross_attend or args.cross_attend_text:
                if args.cross_attend:
                    save_path = os.path.join(output_dir, "perceiver_cross_attention.pth")
                    torch.save(cross_attention_layer_state_dict, save_path)
                if args.cross_attend_text:
                    save_path = os.path.join(output_dir, "perceiver_cross_attention_text.pth")
                    torch.save(cross_attention_layer_state_dict_text, save_path)

    def load_model_hook(models, input_dir):
        """Load LoRA weights for transformer and vision models"""
        transformer_ = None

        # Extract models while emptying the list
        while len(models) > 0:
            model = models.pop()
            if isinstance(model, type(unwrap_model(transformer))):
                transformer_ = model
            else:
                raise ValueError(f"Unexpected save model: {model.__class__}")
        if transformer_ is not None:
            _load_transformer_checkpoint(transformer_, input_dir, args, logger)

    print("Registering save and load hooks")
    accelerator.register_save_state_pre_hook(save_model_hook)
    accelerator.register_load_state_pre_hook(load_model_hook)

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate
            * args.gradient_accumulation_steps
            * args.train_batch_size
            * accelerator.num_processes
        )

    # Make sure the trainable params are in float32.
    if args.mixed_precision == "fp16":
        # only upcast trainable parameters (LoRA) into fp32
        cast_training_params([transformer], dtype=torch.float32)

    transformer_lora_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    transformer_parameters_with_lr = {"params": transformer_lora_parameters, "lr": args.learning_rate}

    # Add the parameters of the projection layers with their learning rates
    if (
        (not args.vae_add)
        and (not args.cross_attend)
        and (not args.cross_attend_text)
        and (not args.qk_replace)
        and (not args.qformer)
    ):
        if concatenated_all is True:
            projection_parameters = [
                {"params": transformer.T5ProjectionLayer.parameters(), "lr": args.learning_rate},
            ]
        else:
            projection_parameters = [
                {"params": transformer.T5ProjectionLayer.parameters(), "lr": args.learning_rate},
                {"params": transformer.CLIPTextProjectionLayer.parameters(), "lr": args.learning_rate},
                {"params": transformer.CLIPVisionProjectionLayer.parameters(), "lr": args.learning_rate},
            ]
        # Add the parameters of the CLIP Vision Model
        clip_vision_parameters_with_lr = {
            "params": transformer.reference_vision_encoder.parameters(),
            "lr": args.learning_rate,  # You might consider using a smaller LR here
        }

        if args.zero_conv_add:
            # learnable_weights = [transformer.alpha, transformer.beta]
            learnable_weights = [
                {"params": transformer.CLIPTextProjectionLayer2.parameters(), "lr": args.learning_rate},
                {"params": transformer.CLIPVisionProjectionLayer2.parameters(), "lr": args.learning_rate},
            ]

        # Combine all parameters to optimize
        params_to_optimize = [
            transformer_parameters_with_lr,
            clip_vision_parameters_with_lr,
        ] + projection_parameters
        if args.zero_conv_add:
            # params_to_optimize.append({"params": learnable_weights, "lr": args.learning_rate})
            params_to_optimize = params_to_optimize + learnable_weights
    elif args.cross_attend or args.cross_attend_text:
        cross_attention_parameters = []
        if args.cross_attend:
            cross_attention_parameters += [
                {"params": transformer.perceiver_cross_attention.parameters(), "lr": args.learning_rate},
            ]
        if args.cross_attend_text:
            cross_attention_parameters += [
                {"params": transformer.perceiver_cross_attention_text.parameters(), "lr": args.learning_rate},
            ]
        params_to_optimize = [transformer_parameters_with_lr] + cross_attention_parameters
    elif args.qformer:
        qformer_parameters = [
            {"params": transformer.QformerAligner.parameters(), "lr": args.learning_rate},
        ]
        params_to_optimize = [transformer_parameters_with_lr] + qformer_parameters
    else:
        params_to_optimize = [transformer_parameters_with_lr]

    regularization_params = []
    if args.l1_penalty > 0.0 or args.l2_penalty > 0.0 or args.anchor_l2_penalty > 0.0:
        seen_param_ids = set()
        for param_group in params_to_optimize:
            for param in param_group["params"]:
                param_id = id(param)
                if (not param.requires_grad) or (param_id in seen_param_ids):
                    continue
                seen_param_ids.add(param_id)
                regularization_params.append(param)
        if len(regularization_params) == 0:
            logger.warning(
                "Regularization was requested (L1/L2/anchored L2) but no trainable parameters were found."
            )

    # Check for DeepSpeed optimizer and scheduler configuration
    use_deepspeed_optimizer = (
        accelerator.state.deepspeed_plugin is not None
        and "optimizer" in accelerator.state.deepspeed_plugin.deepspeed_config
    )
    use_deepspeed_scheduler = (
        accelerator.state.deepspeed_plugin is not None
        and "scheduler" in accelerator.state.deepspeed_plugin.deepspeed_config
    )
    if args.inference:
        use_deepspeed_scheduler = False

    # Create the optimizer
    print("Getting optimizer")
    optimizer = get_optimizer(args, params_to_optimize, use_deepspeed=use_deepspeed_optimizer, logger=logger)

    print("Dataset and DataLoader")

    # Dataset and DataLoader
    def worker_init_fn(worker_id):
        seed = torch.initial_seed() % 2**32
        np.random.seed(seed)
        random.seed(seed)

    if args.joint_train is True:  # FIXME - add argument for joint training
        image_dataset = ImageDataset(
            instance_data_root=args.instance_data_root,
            dataset_name=args.dataset_name,
            anno_path=args.anno_root,
            cache_dir=args.cache_dir,
            id_token=args.id_token,
            subset_cnt=args.subset_cnt,
            use_latent=args.use_latent,
            vae_add=args.vae_add,
            cross_attend=args.cross_attend,
            cross_attend_text=args.cross_attend_text,
            seen_validation=args.seen_validation,
            add_special=args.add_special,
            add_multiple_special=args.add_multiple_special,
            add_specific_loc=args.add_specific_loc,
            wo_shuffle=args.wo_shuffle,
            add_new_split=args.add_new_split,
            qk_replace=args.qk_replace,
            qformer=args.qformer,
            noise_mix=args.noise_mix,
            omini200k_fixed=args.omini200k_fixed,
            decode_image_on_the_fly=args.decode_image_on_the_fly,
            image_decode_margin=args.image_decode_margin,
            image_random_crop_margin=args.image_random_crop_margin,
            image_decode_deterministic=args.image_decode_deterministic,
            image_decode_timeout=args.image_decode_timeout,
            image_decode_left_dir=args.image_decode_left_dir,
            image_decode_right_dir=args.image_decode_right_dir,
            image_decode_debug_dir=args.image_decode_debug_dir,
        )
        if args.s2v is True:
            video_dataset = S2VVideoDataset(
                video_instance_root=args.video_instance_root,
                video_anno=args.video_anno,
                video_ref_root=args.video_ref_root,
                height=args.height,
                width=args.width,
                fps=args.fps,
                max_num_frames=args.max_num_frames,
                image_dataset_len=len(image_dataset),
                video_count=args.video_count,
                decode_video_on_the_fly=args.decode_video_on_the_fly,
                video_base_path=args.video_base_path,
                video_file_extensions=args.video_file_extensions,
                target_decode_fps=args.video_decode_fps,
                video_decode_timeout=args.video_decode_timeout,
            )
        else:
            video_dataset = VideoDataset(
                video_instance_root=args.video_instance_root,
                video_anno=args.video_anno,
                video_ref_root=args.video_ref_root,
                height=args.height,
                width=args.width,
                seen_validation=args.seen_validation,
                joint_train=args.joint_train,
                image_dataset_len=len(image_dataset),
                video_count=args.video_count,
                decode_video_on_the_fly=args.decode_video_on_the_fly,
                video_base_path=args.video_base_path,
                video_file_extensions=args.video_file_extensions,
                target_decode_fps=args.video_decode_fps,
                video_decode_timeout=args.video_decode_timeout,
            )
        # SHOULD ALSO UPDATE COMBINED_DATASET-> We do not need prob samp video iside the dataset, as we have it inside custom batch sampler
        train_dataset = CombinedDataset(
            video_dataset, image_dataset, args.prob_sample_video
        )  # FIXME - add argument for prob_sample_video

        def collate_fn(examples):
            examples = examples[0]
            batch_type = examples[0].get("batch_type", "image")
            videos = [example["instance_video"] for example in examples]
            prompts = [example["instance_prompt"] for example in examples]
            ref_images = [example["instance_ref_image"] for example in examples]
            needs_vae = any(example.get("needs_vae", False) for example in examples)
            # if args.use_latent:
            videos = torch.cat(videos, dim=0)
            if batch_type == "video" and args.decode_video_on_the_fly:
                ref_images = (
                    torch.stack(ref_images, dim=0).to(memory_format=torch.contiguous_format).float()
                )  # B, C, H, T
            else:
                ref_images = torch.cat(ref_images, dim=0).to(memory_format=torch.contiguous_format).float()
            # else:
            # videos = torch.stack(videos, dim=0)
            videos = videos.to(memory_format=torch.contiguous_format).float()
            batch = {
                "videos": videos,
                "prompts": prompts,
                "ref_images": ref_images,
                "batch_type": batch_type,
            }
            if needs_vae:
                batch["needs_vae"] = True
            return batch

        def worker_init_fn(worker_id):
            seed = torch.initial_seed() % 2**32
            np.random.seed(seed)
            random.seed(seed)

        train_dataloader = DataLoader(
            train_dataset,
            shuffle=False,
            sampler=CustomBatchSampler(
                len(video_dataset),
                len(image_dataset),
                batch_size=args.train_batch_size,
                p=args.prob_sample_video,
                fix_ds_size=args.fix_ds_size,
                video_batch_size=args.video_batch_size,
            ),
            collate_fn=collate_fn,
            num_workers=args.dataloader_num_workers,
            prefetch_factor=4,
            worker_init_fn=worker_init_fn,
        )
    else:
        if args.second_stage is True:
            print("Loading VideoDataset for Second Stage")
            train_dataset = VideoDataset(
                video_instance_root=args.video_instance_root,
                video_anno=args.video_anno,
                video_ref_root=args.video_ref_root,
                height=args.height,
                width=args.width,
                seen_validation=args.seen_validation,
                decode_video_on_the_fly=args.decode_video_on_the_fly,
                video_base_path=args.video_base_path,
                video_file_extensions=args.video_file_extensions,
                target_decode_fps=args.video_decode_fps,
                video_decode_timeout=args.video_decode_timeout,
            )

            # Load ImageDataset for gradient conflict calculation in second stage
            if args.gradient_conflict_logging:
                print("Loading ImageDataset for gradient conflict calculation")
                image_dataset_for_gradient = ImageDataset(
                    instance_data_root=args.instance_data_root,
                    dataset_name=args.dataset_name,
                    anno_path=args.anno_root,
                    cache_dir=args.cache_dir,
                    id_token=args.id_token,
                    subset_cnt=min(args.subset_cnt, 100)
                    if args.subset_cnt != -1
                    else 100,  # Limit samples for gradient calc
                    use_latent=args.use_latent,
                    vae_add=args.vae_add,
                    cross_attend=args.cross_attend,
                    cross_attend_text=args.cross_attend_text,
                    seen_validation=args.seen_validation,
                    add_special=args.add_special,
                    add_multiple_special=args.add_multiple_special,
                    add_specific_loc=args.add_specific_loc,
                    wo_shuffle=args.wo_shuffle,
                    add_new_split=args.add_new_split,
                    qk_replace=args.qk_replace,
                    qformer=args.qformer,
                    noise_mix=args.noise_mix,
                    omini200k_fixed=args.omini200k_fixed,
                    decode_image_on_the_fly=args.decode_image_on_the_fly,
                    image_decode_margin=args.image_decode_margin,
                    image_random_crop_margin=args.image_random_crop_margin,
                    image_decode_deterministic=args.image_decode_deterministic,
                    image_decode_timeout=args.image_decode_timeout,
                    image_decode_left_dir=args.image_decode_left_dir,
                    image_decode_right_dir=args.image_decode_right_dir,
                    image_decode_debug_dir=None,
                )

                def image_gradient_collate_fn(examples):
                    videos = [example["instance_video"] for example in examples]
                    prompts = [example["instance_prompt"] for example in examples]
                    if "instance_ref_image" in examples[0]:
                        ref_images = [example["instance_ref_image"] for example in examples]
                    else:
                        ref_images = None
                    needs_vae = any(example.get("needs_vae", False) for example in examples)

                    if args.use_latent:
                        videos = torch.cat(videos, dim=0)
                    else:
                        videos = torch.stack(videos)
                    videos = videos.to(memory_format=torch.contiguous_format).float()

                    batch = {
                        "videos": videos,
                        "prompts": prompts,
                    }
                    if ref_images is not None:
                        if (
                            (not args.vae_add)
                            and (not args.cross_attend)
                            and (not args.cross_attend_text)
                            and (not args.qk_replace)
                        ):
                            batch["ref_images"] = ref_images
                        else:
                            batch["ref_images"] = (
                                torch.cat(ref_images, dim=0).to(memory_format=torch.contiguous_format).float()
                            )
                    else:
                        batch["ref_images"] = None
                    batch["batch_type"] = "image"
                    if needs_vae:
                        batch["needs_vae"] = True
                    return batch

                image_dataloader_for_gradient = DataLoader(
                    image_dataset_for_gradient,
                    batch_size=1,  # Small batch size for gradient calculation
                    shuffle=True,
                    collate_fn=image_gradient_collate_fn,
                    num_workers=min(args.dataloader_num_workers, 2),
                )
                image_gradient_iter = iter(image_dataloader_for_gradient)
                logger.info(
                    f"Loaded image dataset with {len(image_dataset_for_gradient)} samples for gradient conflict tracking"
                )

            def collate_fn(examples):
                videos = [example["instance_video"] for example in examples]
                prompts = [example["instance_prompt"] for example in examples]
                ref_images = (
                    [example["instance_ref_image"] for example in examples]
                    if "instance_ref_image" in examples[0]
                    else None
                )
                needs_vae = any(example.get("needs_vae", False) for example in examples)

                if args.use_latent:
                    videos = torch.cat(videos, dim=0)
                else:
                    videos = torch.stack(videos)
                videos = videos.to(memory_format=torch.contiguous_format).float()

                batch = {
                    "videos": videos,
                    "prompts": prompts,
                    "batch_type": "video",
                }
                if ref_images is not None:
                    batch["ref_images"] = (
                        torch.cat(ref_images, dim=0).to(memory_format=torch.contiguous_format).float()
                    )
                else:
                    batch["ref_images"] = None
                if needs_vae:
                    batch["needs_vae"] = True
                return batch
        else:
            train_dataset = ImageDataset(
                instance_data_root=args.instance_data_root,
                dataset_name=args.dataset_name,
                anno_path=args.anno_root,
                cache_dir=args.cache_dir,
                id_token=args.id_token,
                subset_cnt=args.subset_cnt,
                use_latent=args.use_latent,
                vae_add=args.vae_add,
                cross_attend=args.cross_attend,
                cross_attend_text=args.cross_attend_text,
                seen_validation=args.seen_validation,
                add_special=args.add_special,
                add_multiple_special=args.add_multiple_special,
                add_specific_loc=args.add_specific_loc,
                wo_shuffle=args.wo_shuffle,
                add_new_split=args.add_new_split,
                qk_replace=args.qk_replace,
                qformer=args.qformer,
                noise_mix=args.noise_mix,
                omini200k_fixed=args.omini200k_fixed,
                decode_image_on_the_fly=args.decode_image_on_the_fly,
                image_decode_margin=args.image_decode_margin,
                image_random_crop_margin=args.image_random_crop_margin,
                image_decode_deterministic=args.image_decode_deterministic,
                image_decode_timeout=args.image_decode_timeout,
                image_decode_left_dir=args.image_decode_left_dir,
                image_decode_right_dir=args.image_decode_right_dir,
                image_decode_debug_dir=args.image_decode_debug_dir,
            )

            # Load VideoDataset for gradient conflict calculation in first stage (image-only training)
            if args.gradient_conflict_logging:
                print("Loading VideoDataset for gradient conflict calculation in first stage")
                video_dataset_for_gradient = VideoDataset(
                    video_instance_root=args.video_instance_root,
                    video_anno=args.video_anno,
                    video_ref_root=args.video_ref_root,
                    height=args.height,
                    width=args.width,
                    seen_validation=args.seen_validation,
                    video_count=min(args.video_count, 100)
                    if args.video_count != -1
                    else 100,  # Limit samples for gradient calc
                    decode_video_on_the_fly=args.decode_video_on_the_fly,
                    video_base_path=args.video_base_path,
                    video_file_extensions=args.video_file_extensions,
                    target_decode_fps=args.video_decode_fps,
                    video_decode_timeout=args.video_decode_timeout,
                )

                def video_gradient_collate_fn(examples):
                    videos = [example["instance_video"] for example in examples]
                    prompts = [example["instance_prompt"] for example in examples]
                    ref_images = [example["instance_ref_image"] for example in examples]
                    needs_vae = any(example.get("needs_vae", False) for example in examples)
                    videos = torch.cat(videos, dim=0)
                    ref_images = (
                        torch.cat(ref_images, dim=0).to(memory_format=torch.contiguous_format).float()
                    )
                    videos = videos.to(memory_format=torch.contiguous_format).float()
                    batch = {
                        "videos": videos,
                        "prompts": prompts,
                        "ref_images": ref_images,
                        "batch_type": "video",
                    }
                    if needs_vae:
                        batch["needs_vae"] = True
                    return batch

                video_dataloader_for_gradient = DataLoader(
                    video_dataset_for_gradient,
                    batch_size=1,  # Small batch size for gradient calculation
                    shuffle=True,
                    collate_fn=video_gradient_collate_fn,
                    num_workers=min(args.dataloader_num_workers, 2),
                )
                video_gradient_iter = iter(video_dataloader_for_gradient)
                logger.info(
                    f"Loaded video dataset with {len(video_dataset_for_gradient)} samples for gradient conflict tracking"
                )

            def collate_fn(examples):
                videos = [example["instance_video"] for example in examples]
                prompts = [example["instance_prompt"] for example in examples]
                if "instance_ref_image" in examples[0]:
                    ref_images = [example["instance_ref_image"] for example in examples]
                else:
                    ref_images = None

                needs_vae = any(example.get("needs_vae", False) for example in examples)
                # Stack the videos
                if args.use_latent:
                    videos = torch.cat(videos, dim=0)
                else:
                    videos = torch.cat(videos, dim=0)
                videos = videos.to(memory_format=torch.contiguous_format).float()

                batch = {
                    "videos": videos,
                    "prompts": prompts,
                }
                if ref_images is not None:
                    if (
                        (not args.vae_add)
                        and (not args.cross_attend)
                        and (not args.cross_attend_text)
                        and (not args.qk_replace)
                    ):
                        batch["ref_images"] = ref_images
                    else:
                        batch["ref_images"] = (
                            torch.cat(ref_images, dim=0).to(memory_format=torch.contiguous_format).float()
                        )
                else:
                    batch["ref_images"] = None
                batch["batch_type"] = "image"
                if needs_vae:
                    batch["needs_vae"] = True
                return batch

        train_dataloader = DataLoader(
            train_dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=args.dataloader_num_workers,
            prefetch_factor=4,
            worker_init_fn=worker_init_fn,
        )

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    if use_deepspeed_scheduler:
        from accelerate.utils import DummyScheduler

        lr_scheduler = DummyScheduler(
            name=args.lr_scheduler,
            optimizer=optimizer,
            total_num_steps=args.max_train_steps * accelerator.num_processes,
            num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        )
    else:
        lr_scheduler = get_scheduler(
            args.lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
            num_training_steps=args.max_train_steps * accelerator.num_processes,
            num_cycles=args.lr_num_cycles,
            power=args.lr_power,
        )

    # Prepare everything with our `accelerator`.
    transformer, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer, optimizer, train_dataloader, lr_scheduler
    )
    if capture_pre_sync and pcgrad_buffer is not None:
        base_model = accelerator.unwrap_model(transformer)
        slices = {}
        offset = 0
        for name, param in base_model.named_parameters():
            if not param.requires_grad:
                continue
            slices[name] = (offset, offset + param.numel())
            offset += param.numel()
        pre_sync_state["buffer"] = torch.zeros(offset, device=accelerator.device, dtype=torch.float32)
        pre_sync_state["slices"] = slices
        handles = []

        def _make_hook(start_idx: int, end_idx: int):
            def _hook(grad):
                domain = pre_sync_state["domain"]
                buf = pre_sync_state["buffer"]
                if domain is not None and buf is not None and grad is not None:
                    buf[start_idx:end_idx].add_(grad.detach().reshape(-1).to(buf.device, dtype=buf.dtype))
                return grad

            return _hook

        for name, param in base_model.named_parameters():
            if not param.requires_grad or name not in slices:
                continue
            start, end = slices[name]
            handles.append(param.register_hook(_make_hook(start, end)))
        pre_sync_state["handles"] = handles

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_name = args.tracker_name or "cogvideox-lora"
        accelerator.init_trackers(
            tracker_name, config={k: v for k, v in vars(args).items() if k != "hub_token"}
        )

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    num_trainable_parameters = sum(param.numel() for model in params_to_optimize for param in model["params"])

    logger.info("***** Running training *****")
    logger.info(f"  Num trainable parameters = {num_trainable_parameters}")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    print("***** Running training *****")
    print(f"  Num trainable parameters = {num_trainable_parameters}")
    print(f"  Num examples = {len(train_dataset)}")
    print(f"  Num batches each epoch = {len(train_dataloader)}")
    print(f"  Num epochs = {args.num_train_epochs}")
    print(f"  Instantaneous batch size per device = {args.train_batch_size}")
    print(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    print(f"  Gradient accumulation steps = {args.gradient_accumulation_steps}")
    global_step = 0
    first_epoch = 0

    def _sorted_checkpoint_dirs(checkpoint_root: str) -> List[str]:
        if not os.path.isdir(checkpoint_root):
            return []
        checkpoint_entries: List[Tuple[int, str]] = []
        for entry in os.listdir(checkpoint_root):
            if not entry.startswith("checkpoint"):
                continue
            parts = entry.split("-")
            if len(parts) < 2:
                continue
            try:
                step_num = int(parts[1])
            except ValueError:
                continue
            checkpoint_entries.append((step_num, entry))
        checkpoint_entries.sort(key=lambda x: x[0])
        return [entry for _, entry in checkpoint_entries]

    checkpoint_dirs = _sorted_checkpoint_dirs(args.output_dir)

    auto_resume_requested = False
    if not args.resume_from_checkpoint and not args.second_stage and checkpoint_dirs:
        args.resume_from_checkpoint = "latest"
        auto_resume_requested = True

    # Potentially load in the weights and states from a previous save
    if not args.resume_from_checkpoint:
        initial_global_step = 0
    else:
        if not args.second_stage:
            if args.resume_from_checkpoint != "latest":
                path = os.path.basename(args.resume_from_checkpoint)
            else:
                # Get the mos recent checkpoint
                path = checkpoint_dirs[-1] if checkpoint_dirs else None

            if path is None:
                accelerator.print(
                    f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
                )
                args.resume_from_checkpoint = None
                initial_global_step = 0
            else:
                if auto_resume_requested:
                    accelerator.print(
                        "resume_from_checkpoint not provided; auto-resuming from the latest checkpoint in output_dir."
                    )
                accelerator.print(f"Resuming from checkpoint {path}")
                accelerator.load_state(os.path.join(args.output_dir, path))
                global_step = int(path.split("-")[1])

                initial_global_step = global_step
                first_epoch = global_step // num_update_steps_per_epoch
        else:
            accelerator.print(
                f"Resuming from checkpoint {args.resume_from_checkpoint} for the second stage/joint training"
            )
            accelerator.load_state(args.resume_from_checkpoint)
            global_step = 0
            initial_global_step = 0
            first_epoch = 0

    anchored_regularization_params = []
    if args.anchor_l2_penalty > 0.0:
        if regularization_params:
            anchored_regularization_params = [
                (param, param.detach().clone()) for param in regularization_params
            ]
            logger.info(
                "Anchored L2 regularization enabled on %d trainable tensors.",
                len(anchored_regularization_params),
            )
        else:
            logger.warning(
                "Anchored L2 penalty was requested but no trainable parameters were available to anchor."
            )

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )
    if use_runtime_vae:
        vae_scale_factor_spatial = 2 ** (len(vae.config.block_out_channels) - 1)
    else:
        vae_scale_factor_spatial = 8  # 5B

    # For DeepSpeed training
    model_config = transformer.module.config if hasattr(transformer, "module") else transformer.config
    # from tqdm import tqdm
    for epoch in range(first_epoch, args.num_train_epochs):
        transformer.train()
        # update random seed
        # set_seed(args.seed + epoch)
        for step, batch in enumerate(train_dataloader):
            batch_type = batch.get("batch_type", "image")
            current_batch_is_image = batch_type == "image"
            if capture_pre_sync:
                _prepare_pre_sync_capture(batch_type)
            else:
                pre_sync_state["domain"] = None
            if (epoch == first_epoch and step == 0) and args.inference:
                break
            # set_seed(args.seed + epoch)
            models_to_accumulate = [transformer]

            saved_pcgrad_this_step = False
            captured_flat_cpu = None
            with accelerator.accumulate(models_to_accumulate):
                # videos = batch["videos"].to(accelerator.device, dtype=vae.dtype)
                # print('Batch shape: ', batch["videos"].shape)
                videos = batch["videos"].to(accelerator.device, dtype=weight_dtype)
                # videos = videos.permute(0, 2, 1, 3, 4).to(dtype=weight_dtype)  # -> results in [B, F, C, H, W]
                batch_requires_vae = (not args.use_latent) or batch.get("needs_vae", False)
                if batch_requires_vae:
                    if not use_runtime_vae or vae is None:
                        raise RuntimeError(
                            "VAE unavailable even though a batch requested on-the-fly encoding. "
                            "Enable --decode_image_on_the_fly only when the VAE is loaded."
                        )
                    vae.eval()
                    with torch.no_grad():
                        latent_dist = vae.encode(videos).latent_dist  # vae requires B, C, F, H, W..
                    model_input = latent_dist.sample() * vae.config.scaling_factor
                    model_input = model_input.permute(0, 2, 1, 3, 4)
                else:  # if use latent vectors directly loaded with pre-extracted numpy files
                    if args.second_stage:
                        model_input = videos
                    else:
                        latent_dist = videos * 0.7
                        model_input = latent_dist

                prompts = batch["prompts"]
                needs_runtime_ref = batch.get("needs_vae", False)
                ref_images_batch = batch.get("ref_images")

                if args.second_stage:
                    if args.second_stage_ref_image:
                        images = ref_images_batch.permute(0, 2, 1, 3, 4).to(
                            dtype=weight_dtype
                        )  # [B, F, C, H, W]
                    else:
                        pass
                else:
                    if train_dataset.dataset_name == "customization":
                        if (
                            (not args.vae_add)
                            and (not args.cross_attend)
                            and (not args.cross_attend_text)
                            and (not args.qk_replace)
                            and (not args.qformer)
                        ):
                            image_processor = clip_processor.image_processor
                            images = image_processor(ref_images_batch, return_tensors="pt").to(
                                accelerator.device
                            )
                        elif args.qformer:
                            images = torch.stack(batch["ref_images"], dim=0).to(
                                accelerator.device, dtype=weight_dtype
                            )
                        else:
                            if needs_runtime_ref:
                                ref_images = ref_images_batch.to(accelerator.device, dtype=weight_dtype)
                                ref_images = (ref_images / 255.0) * 2.0 - 1.0
                                ref_images = ref_images.unsqueeze(
                                    2
                                )  # [B, C, 1, H, W] for video 1, 480, 720 became 1, 480, 1, 720
                                # ref_images = ref_images.permute(0, 2, 1, 3, 4)  # [B, 1, C, H, W]
                                vae.eval()
                                with torch.no_grad():
                                    ref_latent = vae.encode(ref_images).latent_dist
                                images = ref_latent.sample() * vae.config.scaling_factor
                                images = images.permute(0, 2, 1, 3, 4)
                            else:
                                images = ref_images_batch.permute(0, 2, 1, 3, 4).to(
                                    dtype=weight_dtype
                                )  # [B, F, C, H, W]
                                images = images * 0.7

                # encode prompts
                prompt_embeds, clip_prompt_embeds = compute_prompt_embeddings(
                    tokenizer,
                    text_encoder,
                    clip_tokenizer,
                    clip_text_encoder,
                    prompts,  # Now correctly passing 'prompts'
                    model_config.max_text_seq_length,
                    accelerator.device,
                    weight_dtype,
                    requires_grad=False,
                )
                # Process images
                if args.second_stage and (not args.joint_train):
                    if args.second_stage_ref_image:
                        image_input = images
                    else:
                        image_input = None
                else:
                    if (
                        (not args.vae_add)
                        and (not args.cross_attend)
                        and (not args.cross_attend_text)
                        and (not args.qk_replace)
                        and (not args.qformer)
                    ):
                        if images is not None and "pixel_values" in images:
                            image_input = images["pixel_values"].to(
                                device=accelerator.device, dtype=weight_dtype
                            )
                    else:
                        image_input = images
                    # # Projection through the linear layer to match dimension
                    # prompt_embeds = torch.cat([prompt_embeds, clip_prompt_embeds, image_embeds], dim=1) # FIXME (Learn additional separate projection layer to match the dimension)

                # Sample noise that will be added to the latents
                noise = torch.randn_like(model_input)
                batch_size, num_frames, num_channels, height, width = model_input.shape

                # Sample a random timestep for each image
                timesteps = torch.randint(
                    0, scheduler.config.num_train_timesteps, (batch_size,), device=model_input.device
                )
                timesteps = timesteps.long()
                if args.joint_train:
                    # print('NUM_FRAMES IN JOINT_TRAINING NOW : ', num_frames, '@ STEP ', step)
                    image_rotary_emb_src = prepare_rotary_positional_embeddings(
                        height=args.height,
                        width=args.width,
                        num_frames=num_frames + 1,
                        vae_scale_factor_spatial=vae_scale_factor_spatial,
                        patch_size=model_config.patch_size,
                        attention_head_dim=model_config.attention_head_dim,
                        device=accelerator.device,
                    )
                    ref_image_rotary_emb = (
                        image_rotary_emb_src[0][:1350, ...],
                        image_rotary_emb_src[1][:1350, ...],
                    )
                    image_rotary_emb = (
                        image_rotary_emb_src[0][1350:, ...],
                        image_rotary_emb_src[1][1350:, ...],
                    )
                else:
                    if args.pos_embed_inf_match and (not args.second_stage):
                        if args.non_shared_pos_embed:
                            image_rotary_emb_src = (
                                prepare_rotary_positional_embeddings(
                                    height=args.height,
                                    width=args.width,
                                    num_frames=14,
                                    vae_scale_factor_spatial=vae_scale_factor_spatial,
                                    patch_size=model_config.patch_size,
                                    attention_head_dim=model_config.attention_head_dim,
                                    device=accelerator.device,
                                )
                                if model_config.use_rotary_positional_embeddings
                                else None
                            )
                            if args.random_pos:
                                # Randomly select a location for the positional embeddings between 0 and 49 (inclusive)
                                random_loc = random.randint(0, 12)
                                ref_image_rotary_emb = (
                                    image_rotary_emb_src[0][1350 * random_loc : 1350 * (random_loc + 1), ...],
                                    image_rotary_emb_src[1][1350 * random_loc : 1350 * (random_loc + 1), ...],
                                )
                                image_rotary_emb = (
                                    image_rotary_emb_src[0][
                                        1350 * (random_loc + 1) : 1350 * (random_loc + 2), ...
                                    ],
                                    image_rotary_emb_src[1][
                                        1350 * (random_loc + 1) : 1350 * (random_loc + 2), ...
                                    ],
                                )
                            else:
                                image_rotary_emb = (
                                    image_rotary_emb_src[0][1350:2700, ...],
                                    image_rotary_emb_src[1][1350:2700, ...],
                                )
                                ref_image_rotary_emb = (
                                    image_rotary_emb_src[0][:1350, ...],
                                    image_rotary_emb_src[1][:1350, ...],
                                )
                        else:
                            # Prepare rotary embeds
                            image_rotary_emb = (
                                prepare_rotary_positional_embeddings(
                                    height=args.height,
                                    width=args.width,
                                    num_frames=25,
                                    vae_scale_factor_spatial=vae_scale_factor_spatial,
                                    patch_size=model_config.patch_size,
                                    attention_head_dim=model_config.attention_head_dim,
                                    device=accelerator.device,
                                )
                                if model_config.use_rotary_positional_embeddings
                                else None
                            )
                            # Get the first one only for training
                            image_rotary_emb = (
                                image_rotary_emb[0][:1350, ...],
                                image_rotary_emb[1][:1350, ...],
                            )
                    else:
                        if args.second_stage_ref_image:
                            image_rotary_emb = (
                                prepare_rotary_positional_embeddings(
                                    height=args.height,
                                    width=args.width,
                                    num_frames=args.max_num_frames // 4 + 2,
                                    vae_scale_factor_spatial=vae_scale_factor_spatial,
                                    patch_size=model_config.patch_size,
                                    attention_head_dim=model_config.attention_head_dim,
                                    device=accelerator.device,
                                )
                                if model_config.use_rotary_positional_embeddings
                                else None
                            )
                            ref_image_rotary_emb = (
                                image_rotary_emb[0][:1350, ...],
                                image_rotary_emb[1][:1350, ...],
                            )
                            image_rotary_emb = (
                                image_rotary_emb[0][1350:, ...],
                                image_rotary_emb[1][1350:, ...],
                            )

                        else:
                            # Prepare rotary embeds
                            image_rotary_emb = (
                                prepare_rotary_positional_embeddings(
                                    height=args.height,
                                    width=args.width,
                                    num_frames=args.max_num_frames // 4 + 1,
                                    vae_scale_factor_spatial=vae_scale_factor_spatial,
                                    patch_size=model_config.patch_size,
                                    attention_head_dim=model_config.attention_head_dim,
                                    device=accelerator.device,
                                )
                                if model_config.use_rotary_positional_embeddings
                                else None
                            )
                    # Add noise to the model input according to the noise magnitude at each timestep
                    # (this is the forward diffusion process)

                if args.input_noise_fix:
                    # print('Shape of model_input: ', model_input.shape)
                    # print('Shape of image_input: ', image_input.shape)
                    # Concatenate model_input and image_input along the batch dimension
                    concat_input = torch.cat([model_input, image_input], dim=0)

                    # Generate noise for the concatenated input
                    concat_noise = torch.randn_like(concat_input)

                    # Apply noise to the concatenated input
                    noisy_concat_input = scheduler.add_noise(concat_input, concat_noise, timesteps)

                    # Split back into model_input and image_input
                    noisy_model_input, noisy_image_input = torch.chunk(noisy_concat_input, chunks=2, dim=0)
                else:
                    noisy_model_input = scheduler.add_noise(model_input, noise, timesteps)
                # Predict the noise residual
                # print('SHAPE OF NOISY MODEL INPUT >>>', noisy_model_input.shape)
                # print('SHAPE OF IMAGE ROTARY EMB >>>', image_rotary_emb[0].shape)
                if args.joint_train:
                    pass
                else:
                    if args.second_stage:
                        if not args.second_stage_ref_image:
                            ref_image_rotary_emb = None
                        else:
                            pass
                    else:
                        if args.non_shared_pos_embed:
                            ref_image_rotary_emb = ref_image_rotary_emb
                        else:
                            ref_image_rotary_emb = image_rotary_emb
                model_output = transformer(
                    hidden_states=noisy_model_input,
                    ref_img_states=noisy_image_input if args.input_noise_fix else image_input,
                    encoder_hidden_states=prompt_embeds,
                    clip_prompt_embeds=clip_prompt_embeds,
                    timestep=timesteps,
                    image_rotary_emb=image_rotary_emb,
                    ref_image_rotary_emb=ref_image_rotary_emb,
                    return_dict=False,
                    customization=True,
                    t5_first=t5_first,
                    concatenated_all=concatenated_all,
                    reduce_token=reduce_token,
                    add_token=args.add_token,
                    zero_conv_add=args.zero_conv_add,
                    vae_add=args.vae_add,
                    pos_embed=args.pos_embed,
                    cross_attend=args.cross_attend,
                    cross_attend_text=args.cross_attend_text,
                    layernorm_fix=args.layernorm_fix,
                    text_only_norm_final=args.text_only_norm_final,
                    second_stage_ref_image=args.second_stage_ref_image,
                    joint_train=args.joint_train,
                    random_drop_full=args.random_drop_full,
                    random_drop_prob=args.random_drop_prob,
                    random_pad_zero=args.random_pad_zero,
                )[0]
                model_pred = scheduler.get_velocity(model_output, noisy_model_input, timesteps)

                alphas_cumprod = scheduler.alphas_cumprod[timesteps]
                weights = 1 / (1 - alphas_cumprod)
                while len(weights.shape) < len(model_pred.shape):
                    weights = weights.unsqueeze(-1)

                target = model_input

                reconstruction_loss = torch.mean(
                    (weights * (model_pred - target) ** 2).reshape(batch_size, -1), dim=1
                )
                reconstruction_loss = reconstruction_loss.mean()

                l1_reg = torch.zeros((), device=reconstruction_loss.device, dtype=reconstruction_loss.dtype)
                l2_reg = torch.zeros((), device=reconstruction_loss.device, dtype=reconstruction_loss.dtype)
                anchor_l2_reg = torch.zeros(
                    (), device=reconstruction_loss.device, dtype=reconstruction_loss.dtype
                )

                if args.l1_penalty > 0.0 and regularization_params:
                    for param in regularization_params:
                        l1_reg = l1_reg + param.abs().sum()
                if args.l2_penalty > 0.0 and regularization_params:
                    for param in regularization_params:
                        l2_reg = l2_reg + param.pow(2).sum()
                if args.anchor_l2_penalty > 0.0 and anchored_regularization_params:
                    for param, anchor_param in anchored_regularization_params:
                        anchor_l2_reg = anchor_l2_reg + (param - anchor_param).pow(2).sum()

                regularization_loss = (
                    args.l1_penalty * l1_reg
                    + args.l2_penalty * l2_reg
                    + args.anchor_l2_penalty * anchor_l2_reg
                )
                loss = reconstruction_loss + regularization_loss
                accelerator.backward(loss)
                captured_flat_cpu = _pop_pre_sync_flat()
                _log_pre_sync_grad_norm(captured_flat_cpu, batch_type, global_step)
                if pcgrad_buffer is not None and accelerator.sync_gradients:
                    if capture_pre_sync and captured_flat_cpu is not None:
                        pcgrad_buffer.save_pre_sync_flat_tensor(captured_flat_cpu, batch_type)
                        saved_pcgrad_this_step = True
                    elif not capture_pre_sync:
                        pcgrad_buffer.save_grad(transformer, accelerator, batch_type)
                        saved_pcgrad_this_step = True

                # Store gradients and calculate conflict if enabled
                if args.gradient_conflict_logging:
                    tracker_flat = captured_flat_cpu
                    # Handle different training stages
                    if args.second_stage:
                        # Second stage: video-only training, need to compute image gradients
                        # Store video gradients from current batch
                        gradient_tracker.store_gradients(
                            transformer,
                            is_image_batch=current_batch_is_image,
                            flat_tensor=tracker_flat,
                        )

                        # Periodically compute image gradients for conflict calculation
                        if (
                            global_step > 0 and global_step % 5 == 0 and "image_gradient_iter" in locals()
                        ):  # Every 5 steps
                            # Save current optimizer state
                            optimizer.zero_grad()

                            # Get a batch from image dataset
                            try:
                                image_batch = next(image_gradient_iter)
                            except (StopIteration, NameError):
                                image_gradient_iter = iter(image_dataloader_for_gradient)
                                image_batch = next(image_gradient_iter)

                            # Process image batch for gradient calculation
                            with accelerator.accumulate(transformer):
                                _prepare_pre_sync_capture("image")
                                # Move batch to device
                                image_batch["videos"] = image_batch["videos"].to(
                                    accelerator.device, dtype=weight_dtype
                                )
                                if "ref_images" in image_batch:
                                    image_batch["ref_images"] = image_batch["ref_images"].to(
                                        accelerator.device, dtype=weight_dtype
                                    )

                                # Get image batch size and num frames
                                img_batch_size, _, img_num_frames, _, _ = image_batch["videos"].shape

                                # Encode prompts for image batch
                                img_prompt_embeds, img_clip_prompt_embeds = compute_prompt_embeddings(
                                    tokenizer,
                                    text_encoder,
                                    clip_tokenizer,
                                    clip_text_encoder,
                                    image_batch["prompts"],
                                    model_config.max_text_seq_length,
                                    accelerator.device,
                                    weight_dtype,
                                    requires_grad=False,
                                )

                                # Prepare image positional embeddings
                                img_image_rotary_emb = prepare_rotary_positional_embeddings(
                                    height=args.height,
                                    width=args.width,
                                    num_frames=img_num_frames,
                                    vae_scale_factor_spatial=8,  # Default value for 5B model
                                    patch_size=model_config.patch_size,
                                    attention_head_dim=model_config.attention_head_dim,
                                    device=accelerator.device,
                                )
                                img_image_rotary_emb = (
                                    img_image_rotary_emb[0].to(dtype=weight_dtype),
                                    img_image_rotary_emb[1].to(dtype=weight_dtype),
                                )

                                # Sample timestep and noise for image
                                img_timesteps = torch.randint(
                                    0,
                                    scheduler.config.num_train_timesteps,
                                    (img_batch_size,),
                                    device=accelerator.device,
                                ).long()
                                img_noise = torch.randn_like(image_batch["videos"])
                                img_noisy_model_input = scheduler.add_noise(
                                    image_batch["videos"], img_noise, img_timesteps
                                )

                                # Fix reference image dimension order
                                ref_img_states = image_batch.get("ref_images", None)
                                if ref_img_states is not None:
                                    if accelerator.is_main_process:
                                        logger.info(
                                            f"DEBUG: ref_images shape before processing: {ref_img_states.shape}"
                                        )

                                    # Convert from [B, C, F, H, W] to [B, F, C, H, W] format expected by patch_embed
                                    if ref_img_states.ndim == 5:
                                        if ref_img_states.shape[2] == 1:  # [B, C, F, H, W] -> [B, F, C, H, W]
                                            ref_img_states = ref_img_states.permute(0, 2, 1, 3, 4)
                                        elif ref_img_states.shape[1] == 1:  # [B, F, C, H, W] already correct
                                            pass
                                        else:  # Need to check which dimension is frames
                                            if accelerator.is_main_process:
                                                logger.info(
                                                    f"DEBUG: Ambiguous shape {ref_img_states.shape}, assuming [B, C, F, H, W]"
                                                )
                                            ref_img_states = ref_img_states.permute(0, 2, 1, 3, 4)

                                        if accelerator.is_main_process:
                                            logger.info(
                                                f"DEBUG: ref_images shape after permute: {ref_img_states.shape}"
                                            )
                                            logger.info(
                                                f"DEBUG: Expected unpacking: batch={ref_img_states.shape[0]}, frames={ref_img_states.shape[1]}, channels={ref_img_states.shape[2]}, h={ref_img_states.shape[3]}, w={ref_img_states.shape[4]}"
                                            )

                                # Forward pass for image
                                img_model_output = transformer(
                                    hidden_states=img_noisy_model_input,
                                    ref_img_states=ref_img_states,
                                    encoder_hidden_states=img_prompt_embeds,
                                    clip_prompt_embeds=img_clip_prompt_embeds,
                                    timestep=img_timesteps,
                                    image_rotary_emb=img_image_rotary_emb,
                                    ref_image_rotary_emb=img_image_rotary_emb,
                                    return_dict=False,
                                    customization=True,
                                    second_stage_ref_image=False,
                                    joint_train=False,
                                )[0]

                                img_model_pred = scheduler.get_velocity(
                                    img_model_output, img_noisy_model_input, img_timesteps
                                )

                                # Calculate loss for image
                                img_alphas_cumprod = scheduler.alphas_cumprod[img_timesteps]
                                img_weights = 1 / (1 - img_alphas_cumprod)
                                while len(img_weights.shape) < len(img_model_pred.shape):
                                    img_weights = img_weights.unsqueeze(-1)

                                img_target = image_batch["videos"]
                                img_loss = torch.mean(
                                    (img_weights * (img_model_pred - img_target) ** 2).reshape(
                                        img_batch_size, -1
                                    ),
                                    dim=1,
                                )
                                img_loss = img_loss.mean()

                                # Backward to get image gradients (without optimizer step)
                                accelerator.backward(img_loss)

                                # Store image gradients
                                img_flat_cpu = _pop_pre_sync_flat()
                                _log_pre_sync_grad_norm(img_flat_cpu, "image", global_step)
                                gradient_tracker.store_gradients(
                                    transformer,
                                    is_image_batch=True,
                                    flat_tensor=img_flat_cpu,
                                )

                                # Clear gradients before continuing with main training
                                optimizer.zero_grad()
                    elif args.joint_train:
                        # Joint training: use num_frames to determine batch type
                        is_image_batch = num_frames == 1
                        gradient_tracker.store_gradients(
                            transformer,
                            is_image_batch,
                            flat_tensor=tracker_flat,
                        )
                    else:
                        # First stage: image-only training, need to compute video gradients
                        # Store image gradients from current batch
                        gradient_tracker.store_gradients(
                            transformer,
                            is_image_batch=True,
                            flat_tensor=tracker_flat,
                        )

                        # Periodically compute video gradients for conflict calculation
                        if (
                            global_step > 0 and global_step % 3 == 0 and "video_gradient_iter" in locals()
                        ):  # Every 5 steps
                            # Save current optimizer state
                            optimizer.zero_grad()

                            # Get a batch from video dataset
                            try:
                                video_batch = next(video_gradient_iter)
                            except (StopIteration, NameError):
                                video_gradient_iter = iter(video_dataloader_for_gradient)
                                video_batch = next(video_gradient_iter)

                            # Process video batch for gradient calculation
                            with accelerator.accumulate(transformer):
                                _prepare_pre_sync_capture("video")
                                # Move batch to device
                                video_batch["videos"] = video_batch["videos"].to(
                                    accelerator.device, dtype=weight_dtype
                                )
                                if "ref_images" in video_batch:
                                    video_batch["ref_images"] = video_batch["ref_images"].to(
                                        accelerator.device, dtype=weight_dtype
                                    )

                                # For first stage, extract single frame from video
                                # Print shape for debugging
                                vid_shape = video_batch["videos"].shape
                                if accelerator.is_main_process:
                                    logger.info(f"Video batch shape for gradient calculation: {vid_shape}")

                                # The loaded video latents are typically [C, F, H, W] where C=16 channels
                                # After batching, they become [B, C, F, H, W]
                                # if len(vid_shape) == 5:
                                # Shape is [batch, channels, frames, height, width]
                                # vid_batch_size, vid_channels, vid_num_frames_orig, vid_height, vid_width = vid_shape
                                # Take the middle frame while preserving all channels
                                # middle_frame_idx = vid_num_frames_orig // 2
                                # video_batch["videos"] = video_batch["videos"][:, :, middle_frame_idx:middle_frame_idx+1, :, :]
                                # elif len(vid_shape) == 4:
                                # Might be [batch, channels, height, width] already (single frame)
                                # or [channels, frames, height, width] (unbatched)
                                # if vid_shape[0] == 1:  # Likely batched single frame
                                #     # Add temporal dimension
                                #     video_batch["videos"] = video_batch["videos"].unsqueeze(2)
                                # else:
                                #     # Assume it's [channels, frames, height, width] - take middle frame
                                #     vid_channels, vid_num_frames_orig, vid_height, vid_width = vid_shape
                                # middle_frame_idx = vid_num_frames_orig // 2
                                # video_batch["videos"] = video_batch["videos"][:, middle_frame_idx:middle_frame_idx+1, :, :].unsqueeze(0)

                                # Also handle reference image
                                if "ref_images" in video_batch and video_batch["ref_images"] is not None:
                                    ref_shape = video_batch["ref_images"].shape
                                    if len(ref_shape) == 5 and ref_shape[2] > 1:  # [B, C, F, H, W]
                                        video_batch["ref_images"] = video_batch["ref_images"][:, :, 0:1, :, :]
                                    elif len(ref_shape) == 4:
                                        # Add temporal dimension if needed
                                        if ref_shape[1] == 16:  # Likely [B, C, H, W]
                                            video_batch["ref_images"] = video_batch["ref_images"].unsqueeze(2)
                                        # else assume it's already correct

                                # Verify final shape
                                final_shape = video_batch["videos"].shape
                                if len(final_shape) != 5:
                                    # Force to 5D if not already
                                    if len(final_shape) == 4:
                                        video_batch["videos"] = video_batch["videos"].unsqueeze(2)

                                # Get video batch size and num frames (now should be 1)
                                vid_batch_size, vid_channels, vid_num_frames, vid_height, vid_width = (
                                    video_batch["videos"].shape
                                )

                                ### ADDED VAE # B, C, F, H, W ..
                                vae.eval()
                                with torch.no_grad():
                                    latent_dist = vae.encode(
                                        video_batch["videos"]
                                    ).latent_dist  # vae requires B, C, F, H, W..
                                model_input = latent_dist.sample() * vae.config.scaling_factor
                                model_input = model_input.permute(0, 2, 1, 3, 4)

                                if accelerator.is_main_process:
                                    logger.info(f"Final video shape for gradient calc: {model_input.shape}")

                                # For first stage with single frame, keep 5D but with temporal=1
                                # The model still expects shape [B, F, C, H, W] even for single frames
                                # Transform from [B, C, F, H, W] to [B, F, C, H, W]
                                # video_batch["videos"] = video_batch["videos"].permute(0, 2, 1, 3, 4).to(dtype=weight_dtype)

                                ## process with vae
                                ref_images = video_batch["ref_images"].to(
                                    accelerator.device, dtype=weight_dtype
                                )
                                ref_images = (ref_images / 255.0) * 2.0 - 1.0
                                ref_images = ref_images.unsqueeze(0).unsqueeze(
                                    2
                                )  # [B, C, 1, H, W] for video 1, 480, 720 became 1, 480, 1, 720
                                # ref_images = ref_ima
                                # ref_images = ref_images.permute(0, 2, 1, 3, 4)  # [B, 1, C, H, W]
                                vae.eval()
                                with torch.no_grad():
                                    ref_latent = vae.encode(ref_images).latent_dist
                                images = ref_latent.sample() * vae.config.scaling_factor
                                images = images.permute(0, 2, 1, 3, 4)

                                # Encode prompts for video batch
                                vid_prompt_embeds, vid_clip_prompt_embeds = compute_prompt_embeddings(
                                    tokenizer,
                                    text_encoder,
                                    clip_tokenizer,
                                    clip_text_encoder,
                                    video_batch["prompts"],
                                    model_config.max_text_seq_length,
                                    accelerator.device,
                                    weight_dtype,
                                    requires_grad=False,
                                )

                                # Prepare video positional embeddings for single frame
                                # For single frame input, we need embeddings that match what the model expects
                                # Generate embeddings for 1 frame (same as image training)
                                vid_image_rotary_emb = prepare_rotary_positional_embeddings(
                                    height=args.height,
                                    width=args.width,
                                    num_frames=14,  # including ref frame
                                    vae_scale_factor_spatial=8,  # Default value for 5B model
                                    patch_size=model_config.patch_size,
                                    attention_head_dim=model_config.attention_head_dim,
                                    device=accelerator.device,
                                )
                                # Convert to correct dtype
                                ref_image_rotary_emb = (
                                    vid_image_rotary_emb[0][:1350].to(dtype=weight_dtype),
                                    vid_image_rotary_emb[1][:1350].to(dtype=weight_dtype),
                                )
                                vid_image_rotary_emb = (
                                    vid_image_rotary_emb[0][1350:].to(dtype=weight_dtype),
                                    vid_image_rotary_emb[1][1350:].to(dtype=weight_dtype),
                                )

                                # Sample timestep and noise for video
                                vid_timesteps = torch.randint(
                                    0,
                                    scheduler.config.num_train_timesteps,
                                    (vid_batch_size,),
                                    device=accelerator.device,
                                ).long()
                                vid_noise = torch.randn_like(model_input)
                                vid_noisy_model_input = scheduler.add_noise(
                                    model_input, vid_noise, vid_timesteps
                                )

                                # Debug: Check the actual shape
                                if accelerator.is_main_process:
                                    logger.info(f"Video noisy input shape: {vid_noisy_model_input.shape}")
                                    logger.info(f"Rotary emb shape: {vid_image_rotary_emb[0].shape}")
                                    logger.info(
                                        f"Expected sequence length for single frame: {vid_image_rotary_emb[0].shape[0]}"
                                    )

                                # Forward pass for video (treated as single frame in first stage)
                                vid_model_output = transformer(
                                    hidden_states=vid_noisy_model_input,
                                    ref_img_states=images,
                                    encoder_hidden_states=vid_prompt_embeds,
                                    clip_prompt_embeds=vid_clip_prompt_embeds,
                                    timestep=vid_timesteps,
                                    image_rotary_emb=vid_image_rotary_emb,
                                    ref_image_rotary_emb=ref_image_rotary_emb,
                                    return_dict=False,
                                    customization=True,
                                    second_stage_ref_image=False,  # Not second stage, so False
                                    joint_train=False,
                                    vae_add=args.vae_add,
                                    pos_embed=args.pos_embed,
                                    cross_attend=args.cross_attend,
                                    cross_attend_text=args.cross_attend_text,
                                )[0]

                                vid_model_pred = scheduler.get_velocity(
                                    vid_model_output, vid_noisy_model_input, vid_timesteps
                                )

                                # Calculate loss for video
                                vid_alphas_cumprod = scheduler.alphas_cumprod[vid_timesteps]
                                vid_weights = 1 / (1 - vid_alphas_cumprod)
                                while len(vid_weights.shape) < len(vid_model_pred.shape):
                                    vid_weights = vid_weights.unsqueeze(-1)

                                vid_target = model_input
                                vid_loss = torch.mean(
                                    (vid_weights * (vid_model_pred - vid_target) ** 2).reshape(
                                        vid_batch_size, -1
                                    ),
                                    dim=1,
                                )
                                vid_loss = vid_loss.mean()

                                # Backward to get video gradients (without optimizer step)
                                accelerator.backward(vid_loss)

                                # Store video gradients
                                vid_flat_cpu = _pop_pre_sync_flat()
                                _log_pre_sync_grad_norm(vid_flat_cpu, "video", global_step)
                                gradient_tracker.store_gradients(
                                    transformer,
                                    is_image_batch=False,
                                    flat_tensor=vid_flat_cpu,
                                )

                                # Clear gradients before continuing with main training
                                optimizer.zero_grad()

                    # Calculate and log conflict every step
                    if global_step > 0 and global_step % 6 == 0:
                        conflict_score = gradient_tracker.calculate_conflict()
                        if accelerator.is_main_process:
                            logger.info(
                                f"Step {global_step}: Gradient conflict score = {conflict_score:.4f} (negative = conflict, positive = alignment)"
                            )
                            if wandb.run is not None:
                                wandb.log({"gradient_conflict": conflict_score}, step=global_step)

                if (
                    args.grad_orthog
                    and pcgrad_buffer is not None
                    and accelerator.sync_gradients
                    and saved_pcgrad_this_step
                ):
                    pcgrad_buffer.apply_gradient_orthogonalization(
                        transformer,
                        accelerator,
                        average=not args.force_full_orthog,
                    )

                if accelerator.sync_gradients:
                    params_to_clip = transformer.parameters()
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)

                if accelerator.state.deepspeed_plugin is None:
                    optimizer.step()
                    optimizer.zero_grad()

                lr_scheduler.step()
            pre_sync_state["domain"] = None

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                if (
                    args.grad_orthog
                    and pcgrad_buffer is not None
                    and pcgrad_buffer.has_both_domains()
                    and (global_step % grad_alignment_interval == 0)
                ):
                    alignment = pcgrad_buffer.compute_alignment()
                    if alignment is not None:
                        tensor = torch.tensor([alignment], device=accelerator.device, dtype=torch.float32)
                        gathered = accelerator.gather(tensor)
                        if accelerator.is_main_process:
                            avg_alignment = gathered.float().mean().item()
                            logger.info(f"PCGrad alignment cosine: {avg_alignment:.6f}")
                            if wandb is not None and wandb.run is not None:
                                wandb.log(
                                    {"pcgrad_alignment": avg_alignment, "global_step": global_step},
                                    commit=False,
                                )

                if accelerator.is_main_process:
                    if global_step % args.checkpointing_steps == 0:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]

                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(f"Removing checkpoints: {', '.join(removing_checkpoints)}")

                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")

            logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            if args.l1_penalty > 0.0 or args.l2_penalty > 0.0 or args.anchor_l2_penalty > 0.0:
                logs["recon_loss"] = reconstruction_loss.detach().item()
                logs["reg_loss"] = regularization_loss.detach().item()
                if args.l1_penalty > 0.0:
                    logs["l1_raw"] = l1_reg.detach().item()
                if args.l2_penalty > 0.0:
                    logs["l2_raw"] = l2_reg.detach().item()
                if args.anchor_l2_penalty > 0.0:
                    logs["anchor_l2_raw"] = anchor_l2_reg.detach().item()
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

        run_distributed_inference = args.inference and args.quali_sampling and accelerator.num_processes > 1
        if accelerator.is_main_process or run_distributed_inference:
            if args.inference or (
                args.validation_prompt is not None and (epoch + 1) % args.validation_epochs == 0
            ):
                # Create pipeline
                print("Doing INFERENCE")
                vae = AutoencoderKLCogVideoX.from_pretrained(
                    args.pretrained_model_name_or_path,
                    subfolder="vae",
                    revision=args.revision,
                    variant=args.variant,
                )
                if args.enable_slicing:
                    vae.enable_slicing()
                if args.enable_tiling:
                    vae.enable_tiling()
                vae.requires_grad_(False)
                vae.to(accelerator.device, dtype=weight_dtype)
                pipe = CustomCogVideoXPipeline.from_pretrained(
                    args.pretrained_model_name_or_path,
                    transformer=unwrap_model(transformer),
                    text_encoder=unwrap_model(text_encoder),
                    clip_tokenizer=clip_tokenizer,
                    clip_text_encoder=unwrap_model(clip_text_encoder),
                    vae=unwrap_model(vae),
                    scheduler=scheduler,
                    revision=args.revision,
                    variant=args.variant,
                    torch_dtype=weight_dtype,
                    customization=True,
                    zero_conv_add=args.zero_conv_add,
                    vae_add=args.vae_add,
                    cross_attend=args.cross_attend,
                    cross_attend_text=args.cross_attend_text,
                    qk_replace=args.qk_replace,
                )

                # validation_prompts = args.validation_prompt.split(args.validation_prompt_separator)
                # for validation_prompt in validation_prompts:
                if args.seen_validation:
                    args.validation_reference_image = "../seen_samples/omini_right/"
                if not args.quali_sampling:  # do it as
                    val_len = len(os.listdir(args.validation_reference_image))
                    for i in range(val_len):
                        validation_ref_img = os.path.join(
                            args.validation_reference_image, os.listdir(args.validation_reference_image)[i]
                        )
                        vid_id = os.listdir(args.validation_reference_image)[i].split(".")[0]
                        validation_prompt = train_dataset.val_instance_prompt_dict[vid_id]
                        pipeline_args = {
                            "prompt": validation_prompt,
                            "guidance_scale": args.guidance_scale,
                            "use_dynamic_cfg": args.use_dynamic_cfg,
                            "validation_reference_image": validation_ref_img,
                            "height": 480,
                            "width": 720,
                            "eval": True,
                            "concatenated_all": concatenated_all,
                            "reduce_token": reduce_token,
                            "add_token": args.add_token,
                            "zero_conv_add": args.zero_conv_add,
                            "vae_add": args.vae_add,
                            "pos_embed": args.pos_embed if args.second_stage is not True else True,
                            "cross_attend": args.cross_attend,
                            "cross_attend_text": args.cross_attend_text,
                            "input_noise_fix": args.input_noise_fix,
                            "output_dir": args.output_dir,
                            "save_every_timestep": args.save_every_timestep,
                            "layernorm_fix": args.layernorm_fix if args.second_stage is not True else True,
                            "text_only_norm_final": args.text_only_norm_final,
                            "non_shared_pos_embed": args.non_shared_pos_embed,
                        }
                        ckpt_step = int(os.path.basename(args.resume_from_checkpoint).split("-")[1])
                        validation_outputs = log_validation(
                            pipe=pipe,
                            args=args,
                            accelerator=accelerator,
                            pipeline_args=pipeline_args,
                            epoch=epoch,
                            ckpt_step=ckpt_step,
                            phase_name=args.phase_name,
                            logger=logger,
                        )
                elif args.quali_sampling and args.opens2v_eval_single:
                    if not os.path.exists(args.test_prompt_path):
                        assert f"{args.test_prompt_path} Path for test prompt not existing"
                    with open(args.test_prompt_path, "r") as f:
                        test_prompts = json.load(f)
                    test_prompt_list = list(test_prompts.keys())
                    total_prompts = len(test_prompt_list)
                    print(f"[INFO] TOTAL {total_prompts} TEST PROMPTS LOADED")
                    base_per_shard = total_prompts // args.quali_total_shards
                    remainder = total_prompts % args.quali_total_shards
                    start_idx = args.quali_shard * base_per_shard + min(args.quali_shard, remainder)
                    end_idx = start_idx + base_per_shard + (1 if args.quali_shard < remainder else 0)
                    print(
                        f"[INFO] SHARD {args.quali_shard}/{args.quali_total_shards} "
                        f"HANDLES [{start_idx}, {end_idx}) WITH {end_idx - start_idx} PROMPTS"
                    )
                    for test_id in tqdm(range(start_idx, end_idx)):
                        test_id = test_prompt_list[test_id]
                        test_ref_img_path = test_prompts[test_id]["img_paths"][0]
                        test_ref_img_path = os.path.join(
                            os.path.dirname(args.test_prompt_path), test_ref_img_path
                        )
                        print(f"[INFO] TEST REFERENCE IMAGE PATH: {test_ref_img_path}")
                        prompts = test_prompts[test_id]["prompt"]
                        prompts = "<cls> " + prompts
                        print(f"[INFO] TEST PROMPT INDEX:{test_id} PROMPT:{prompts}")

                        pipeline_args = {
                            "prompt": prompts,
                            "guidance_scale": args.guidance_scale,
                            "use_dynamic_cfg": args.use_dynamic_cfg,
                            "validation_reference_image": test_ref_img_path,
                            "height": 480,
                            "width": 720,
                            "eval": True,
                            "concatenated_all": concatenated_all,
                            "reduce_token": reduce_token,
                            "add_token": args.add_token,
                            "zero_conv_add": args.zero_conv_add,
                            "vae_add": args.vae_add,
                            "pos_embed": args.pos_embed if args.second_stage is not True else True,
                            "cross_attend": args.cross_attend,
                            "cross_attend_text": args.cross_attend_text,
                            "input_noise_fix": args.input_noise_fix,
                            "output_dir": args.output_dir,
                            "save_every_timestep": args.save_every_timestep,
                            "layernorm_fix": args.layernorm_fix if args.second_stage is not True else True,
                            "text_only_norm_final": args.text_only_norm_final,
                            "non_shared_pos_embed": args.non_shared_pos_embed,
                        }
                        ckpt_step = int(os.path.basename(args.resume_from_checkpoint).split("-")[1])
                        validation_outputs = log_validation(
                            pipe=pipe,
                            args=args,
                            accelerator=accelerator,
                            pipeline_args=pipeline_args,
                            epoch=epoch,
                            ckpt_step=ckpt_step,
                            phase_name=args.phase_name,
                            logger=logger,
                            test_prompt_subject=test_id,
                            prompt_index=0,
                            test_id=test_id,
                        )
                elif args.quali_sampling and not args.opens2v_eval_single:
                    if not os.path.exists(args.test_prompt_path):
                        assert f"{args.test_prompt_path} Path for test prompt not existing"
                    with open(args.test_prompt_path, "r") as f:
                        test_prompts = json.load(f)
                    test_prompt_list = list(test_prompts.keys())
                    total_prompts = len(test_prompt_list)
                    print(f"[INFO] TOTAL {total_prompts} TEST PROMPTS LOADED")
                    base_per_shard = total_prompts // args.quali_total_shards
                    remainder = total_prompts % args.quali_total_shards
                    start_idx = args.quali_shard * base_per_shard + min(args.quali_shard, remainder)
                    end_idx = start_idx + base_per_shard + (1 if args.quali_shard < remainder else 0)
                    print(
                        f"[INFO] SHARD {args.quali_shard}/{args.quali_total_shards} "
                        f"HANDLES [{start_idx}, {end_idx}) WITH {end_idx - start_idx} PROMPTS"
                    )
                    for test_prompt_subject in test_prompt_list[
                        start_idx:end_idx
                    ]:  # ['subject1', 'subject2', ...]
                        # for test_prompt_subject in tqdm():
                        prompts = test_prompts[test_prompt_subject]
                        for i in range(len(prompts)):
                            if i >= args.num_of_prompts:
                                continue
                            prompt = "<cls> " + prompts[i]
                            print(
                                "[INFO] TEST PROMPT SUBJECT:",
                                test_prompt_subject,
                                " PROMPT INDEX:",
                                i,
                                " PROMPT:",
                                prompt,
                            )
                            validation_ref_img = os.path.join(
                                args.validation_reference_image,
                                f"{test_prompt_subject}" + "-Picsart-AiImageEnhancer.png",
                            )
                            # validation_ref_img = os.path.join(args.validation_reference_image, f'{test_prompt_subject}' + ".png")
                            print("[INFO] REFERENCE IMAGE PATH:", validation_ref_img)
                            pipeline_args = {
                                "prompt": prompt,
                                "guidance_scale": args.guidance_scale,
                                "use_dynamic_cfg": args.use_dynamic_cfg,
                                "validation_reference_image": validation_ref_img,
                                "height": 480,
                                "width": 720,
                                "eval": True,
                                "concatenated_all": concatenated_all,
                                "reduce_token": reduce_token,
                                "add_token": args.add_token,
                                "zero_conv_add": args.zero_conv_add,
                                "vae_add": args.vae_add,
                                "pos_embed": args.pos_embed if args.second_stage is not True else True,
                                "cross_attend": args.cross_attend,
                                "cross_attend_text": args.cross_attend_text,
                                "input_noise_fix": args.input_noise_fix,
                                "output_dir": args.output_dir,
                                "save_every_timestep": args.save_every_timestep,
                                "layernorm_fix": args.layernorm_fix
                                if args.second_stage is not True
                                else True,
                                "text_only_norm_final": args.text_only_norm_final,
                                "non_shared_pos_embed": args.non_shared_pos_embed,
                            }
                            ckpt_step = int(os.path.basename(args.resume_from_checkpoint).split("-")[1])
                            validation_outputs = log_validation(
                                pipe=pipe,
                                args=args,
                                accelerator=accelerator,
                                pipeline_args=pipeline_args,
                                epoch=epoch,
                                ckpt_step=ckpt_step,
                                phase_name=args.phase_name,
                                logger=logger,
                                test_prompt_subject=test_prompt_subject,
                                prompt_index=i,
                            )
                else:
                    assert "Please specify quali_sampling mode"

        if args.inference:  # do inference_only, so no training
            break
    if args.inference:
        # exit program
        sys.exit(0)

    # Save the lora layers
    accelerator.wait_for_everyone()
    # Modified final inference section
    if accelerator.is_main_process:
        transformer = unwrap_model(transformer)
        dtype = (
            torch.float16
            if args.mixed_precision == "fp16"
            else torch.bfloat16
            if args.mixed_precision == "bf16"
            else torch.float32
        )
        transformer = transformer.to(dtype)
        transformer_lora_layers = get_peft_model_state_dict(transformer)

        # Match the filename used for intermediate checkpoints and public inference.
        CogVideoXPipeline.save_lora_weights(
            save_directory=args.output_dir,
            weight_name="pytorch_lora_weights_transformer.safetensors",
            transformer_lora_layers=transformer_lora_layers,
        )

        # Save projection layers and vision encoder separately
        if args.push_to_hub:
            upload_folder(
                repo_id=repo_id,
                folder_path=args.output_dir,
                allow_patterns=["pytorch_lora_weights_transformer.safetensors"],
                commit_message="Save CogVideoX subject-to-video adapter",
            )
    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    print("Code executed")
    args = get_args()
    if getattr(args, "decode_video_on_the_fly", False):
        args.use_latent = False
        print("decode_video_on_the_fly enabled: forcing --use_latent to False.")
    main(args)
