import argparse


def get_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script for CogVideoX.")

    # Model information
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )

    # Dataset information
    parser.add_argument(
        "--s2v",
        action="store_true",
        default=False,
        help="Whether to use the subject-to-video dataset instead of I2V or not.",
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default="customization",
        help=(
            "The name of the Dataset (from the HuggingFace hub) containing the training data of instance images (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that 🤗 Datasets can understand."
        ),
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--instance_data_root",
        type=str,
        default=None,
        help=("A folder containing the training ref image data."),
    )
    parser.add_argument(
        "--anno_root",
        type=str,
        default=None,
        help=("A folder containing the training annotation data."),
    )
    parser.add_argument(
        "--omini200k_fixed",
        action="store_true",
        help="Use the Omini200k 1280px directory layout (left_images_1280/right_images_1280 plus cogvideox_vae_latents).",
    )
    parser.add_argument(
        "--decode_video_on_the_fly",
        action="store_true",
        help="Decode raw videos and run them through the VAE inside the training loop instead of loading precomputed latents.",
    )
    parser.add_argument(
        "--video_base_path",
        type=str,
        default="./data/videos",
        help="Root directory that stores the original video files (used when --decode_video_on_the_fly is set).",
    )
    parser.add_argument(
        "--video_file_extensions",
        type=str,
        default=".mp4,.mkv,.mov,.webm,.avi",
        help="Comma-separated list of video file extensions to search when decoding videos on the fly.",
    )
    parser.add_argument(
        "--video_decode_fps",
        type=float,
        default=16.0,
        help="Target FPS when sampling frames from raw videos on the fly.",
    )
    parser.add_argument(
        "--video_decode_timeout",
        type=int,
        default=0,
        help="Timeout (in seconds) before aborting a video decode attempt. 0 disables the timeout.",
    )
    parser.add_argument(
        "--decode_image_on_the_fly",
        action="store_true",
        help="Load 1280p stills directly (left/right) and crop with margins before passing them through the VAE during training.",
    )
    parser.add_argument(
        "--image_decode_margin",
        type=int,
        default=10,
        help="Pixels trimmed from each border before resizing when --decode_image_on_the_fly is set.",
    )
    parser.add_argument(
        "--image_random_crop_margin",
        type=int,
        default=100,
        help="Maximum vertical offset (in pixels) for the random crop when decoding images on the fly.",
    )
    parser.add_argument(
        "--image_decode_deterministic",
        action="store_true",
        help="Disable random vertical crop jitter when decoding images on the fly.",
    )
    parser.add_argument(
        "--image_decode_timeout",
        type=int,
        default=0,
        help="Timeout (in seconds) before aborting an image decode attempt. 0 disables the timeout.",
    )
    parser.add_argument(
        "--image_decode_left_dir",
        type=str,
        default="left_images_1280",
        help="Subdirectory (under instance_data_root) that stores the high-res left images used for on-the-fly decoding.",
    )
    parser.add_argument(
        "--image_decode_right_dir",
        type=str,
        default="right_images_1280",
        help="Subdirectory (under instance_data_root) that stores the high-res right images used for on-the-fly decoding.",
    )
    parser.add_argument(
        "--image_decode_debug_dir",
        type=str,
        default=None,
        help="Optional directory to save the first few cropped images when --decode_image_on_the_fly is used.",
    )
    # parser.add_argument(
    #     "--video_column",
    #     type=str,
    #     default="video",
    #     help="The column of the dataset containing videos. Or, the name of the file in `--instance_data_root` folder containing the line-separated path to video data.",
    # )
    # parser.add_argument(
    #     "--caption_column",
    #     type=str,
    #     default="text",
    #     help="The column of the dataset containing the instance prompt for each video. Or, the name of the file in `--instance_data_root` folder containing the line-separated instance prompts.",
    # )
    parser.add_argument(
        "--id_token",
        type=str,
        default=None,
        help="Identifier token appended to the start of each prompt if provided.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=16,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )

    # Validation
    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        help="One or more prompt(s) that is used during validation to verify that the model is learning. Multiple validation prompts should be separated by the '--validation_prompt_seperator' string.",
    )
    parser.add_argument(
        "--validation_prompt_separator",
        type=str,
        default=":::",
        help="String that separates multiple validation prompts",
    )
    parser.add_argument(
        "--num_validation_videos",
        type=int,
        default=2,
        help="Number of videos that should be generated during validation per `validation_prompt`.",
    )
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=1,
        help=(
            "Run validation every X epochs. Validation consists of running the prompt `args.validation_prompt` multiple times: `args.num_validation_videos`."
        ),
    )
    parser.add_argument(
        "--validation_reference_image",
        type=str,
        default="val_samples/",
        help="The path of the reference image for validation",
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=6.0,
        help="The guidance scale to use while sampling validation videos.",
    )
    parser.add_argument(
        "--use_dynamic_cfg",
        action="store_true",
        default=False,
        help="Whether or not to use the default cosine dynamic guidance schedule when sampling validation videos.",
    )

    # Training information
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--rank",
        type=int,
        default=128,
        help=("The dimension of the LoRA update matrices."),
    )
    parser.add_argument(
        "--lora_alpha",
        type=float,
        default=128,
        help=(
            "The scaling factor to scale LoRA weight update. The actual scaling factor is `lora_alpha / rank`"
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="cogvideox-lora",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="All input videos are resized to this height.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=720,
        help="All input videos are resized to this width.",
    )
    parser.add_argument(
        "--height_val",
        type=int,
        default=480,
        help="All input videos are resized to this height.",
    )
    parser.add_argument(
        "--width_val",
        type=int,
        default=720,
        help="All input videos are resized to this width.",
    )
    parser.add_argument("--fps", type=int, default=16, help="All input videos will be used at this FPS.")
    parser.add_argument(
        "--max_num_frames",
        type=int,
        default=49,
        help="All input videos will be truncated to these many frames.",
    )
    parser.add_argument(
        "--skip_frames_start",
        type=int,
        default=0,
        help="Number of frames to skip from the beginning of each input video. Useful if training data contains intro sequences.",
    )
    parser.add_argument(
        "--skip_frames_end",
        type=int,
        default=0,
        help="Number of frames to skip from the end of each input video. Useful if training data contains outro sequences.",
    )
    parser.add_argument(
        "--random_flip",
        action="store_true",
        help="whether to randomly flip videos horizontally",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=4, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--video_batch_size",
        type=int,
        default=4,
        help="Batch size (per device) for the video samples in the training dataloader.",
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides `--num_train_epochs`.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints can be used both as final"
            " checkpoints in case they are better than the last checkpoint, and are also suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument(
        "--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler."
    )
    parser.add_argument(
        "--enable_slicing",
        action="store_true",
        default=False,
        help="Whether or not to use VAE slicing for saving memory.",
    )
    parser.add_argument(
        "--enable_tiling",
        action="store_true",
        default=False,
        help="Whether or not to use VAE tiling for saving memory.",
    )

    # Optimizer
    parser.add_argument(
        "--optimizer",
        type=lambda s: s.lower(),
        default="adam",
        choices=["adam", "adamw", "prodigy"],
        help=("The optimizer type to use."),
    )
    parser.add_argument(
        "--use_8bit_adam",
        action="store_true",
        help="Whether or not to use 8-bit Adam from bitsandbytes. Ignored if optimizer is not set to AdamW",
    )
    parser.add_argument(
        "--adam_beta1",
        type=float,
        default=0.9,
        help="The beta1 parameter for the Adam and Prodigy optimizers.",
    )
    parser.add_argument(
        "--adam_beta2",
        type=float,
        default=0.95,
        help="The beta2 parameter for the Adam and Prodigy optimizers.",
    )
    parser.add_argument(
        "--prodigy_beta3",
        type=float,
        default=None,
        help="Coefficients for computing the Prodigy optimizer's stepsize using running averages. If set to None, uses the value of square root of beta2.",
    )
    parser.add_argument(
        "--prodigy_decouple", action="store_true", help="Use AdamW style decoupled weight decay"
    )
    parser.add_argument(
        "--adam_weight_decay", type=float, default=1e-04, help="Weight decay to use for unet params"
    )
    parser.add_argument(
        "--adam_epsilon",
        type=float,
        default=1e-08,
        help="Epsilon value for the Adam optimizer and Prodigy optimizers.",
    )
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument(
        "--l1_penalty",
        type=float,
        default=0.0,
        help="Coefficient for L1 regularization added to the main training loss.",
    )
    parser.add_argument(
        "--l2_penalty",
        type=float,
        default=0.0,
        help="Coefficient for L2 regularization added to the main training loss.",
    )
    parser.add_argument(
        "--anchor_l2_penalty",
        type=float,
        default=0.0,
        help="Coefficient for anchored L2 regularization that penalizes drift from initial trainable weights.",
    )
    parser.add_argument(
        "--gradient_conflict_logging",
        action="store_true",
        help="Enable gradient conflict calculation and logging between image and video gradients.",
    )
    parser.add_argument(
        "--grad_norm_logging",
        action="store_true",
        help="Log pre-all-reduce gradient norms for each modality when gradient conflict logging is enabled.",
    )
    parser.add_argument(
        "--grad_orthog",
        action="store_true",
        help="Apply PCGrad-style orthogonalization between image and video gradients.",
    )
    parser.add_argument(
        "--force_full_orthog",
        action="store_true",
        help="Always remove projected components (full orthogonalization) instead of only conflicting ones.",
    )
    parser.add_argument(
        "--gradient_alignment_interval",
        type=int,
        default=10,
        help="Interval (in steps) for logging gradient alignment when --grad_orthog is enabled.",
    )
    parser.add_argument(
        "--grad_buffer_size",
        type=int,
        default=8,
        help="Number of historical gradient samples to keep per modality for PCGrad.",
    )
    parser.add_argument(
        "--capture_pre_sync_grads",
        action="store_true",
        help="Capture gradients before DDP all-reduce (useful for stochastic batches that differ per GPU).",
    )
    parser.add_argument(
        "--prodigy_use_bias_correction", action="store_true", help="Turn on Adam's bias correction."
    )
    parser.add_argument(
        "--prodigy_safeguard_warmup",
        action="store_true",
        help="Remove lr from the denominator of D estimate to avoid issues during warm-up stage.",
    )

    # Other information
    parser.add_argument("--tracker_name", type=str, default=None, help="Project tracker name")
    parser.add_argument(
        "--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub."
    )
    parser.add_argument(
        "--hub_token", type=str, default=None, help="The token to use to push to the Model Hub."
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help="Directory where logs are stored.",
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default=None,
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument(
        "--t5_first",
        action="store_true",
        help="Whether to concatenate the prompt of the t5 encoder with clip encoders first or not",
    )
    parser.add_argument("--subset_cnt", type=int, default=-1, help="Number of videos to use for training")
    parser.add_argument(
        "--concatenated_all",
        action="store_true",
        help="Whether to concatenate encoders and use the concatenated feature itself",
    )
    parser.add_argument("--reduce_token", action="store_true", help="Whether to reduce the token embeddings")
    parser.add_argument("--add_token", action="store_true", help="Whether to add the token embeddings")

    parser.add_argument("--zero_conv_add", action="store_true", help="Whether to use zero conv")

    parser.add_argument("--cross_pairs", action="store_true", help="Whether to use cross pairs or not")

    parser.add_argument("--sub_driven", action="store_true", help="Whether to use sub driven or not")
    parser.add_argument("--wo_bg", action="store_true", help="Whether to use without bg or not")
    parser.add_argument("--use_latent", action="store_true", help="Whether to use latent directly loaded")
    parser.add_argument(
        "--latent_data_root",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--quick_poc_subset", action="store_true", help="Whether to use quick poc subset or not"
    )
    parser.add_argument("--inference", action="store_true", help="Whether to use quick poc subset or not")
    parser.add_argument(
        "--vae_add", action="store_true", help="Whether to use vae latent of reference image directly or not"
    )
    parser.add_argument(
        "--load_to_ram", action="store_true", help="Whether to load the dataset to RAM or not"
    )
    parser.add_argument(
        "--seen_validation", action="store_true", help="Whether to use seen validation or not"
    )
    parser.add_argument(
        "--pos_embed",
        action="store_true",
        help="Whether to use positional embedding or not on reference image",
    )
    parser.add_argument("--cross_attend", action="store_true", help="Whether to use cross attention or not")
    parser.add_argument(
        "--cross_attend_text", action="store_true", help="Whether to use cross attention on text or not"
    )
    parser.add_argument(
        "--cross_attn_interval", type=int, default=2, help="Whether to use cross attention interval or not"
    )
    parser.add_argument(
        "--local_reference_scale",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--cross_attn_dim_head",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--cross_attn_num_head",
        type=int,
        default=16,
    )
    parser.add_argument("--add_special", action="store_true", help="Whether to add special token or not")
    parser.add_argument(
        "--add_multiple_special", action="store_true", help="Whether to add multiple special tokens or not"
    )
    parser.add_argument(
        "--add_specific_loc",
        action="store_true",
        help="Whether to add special token to speicifc location or not",
    )
    parser.add_argument("--wo_shuffle", action="store_true", help="Whether to shuffle the dataset or not")
    parser.add_argument("--add_new_split", action="store_true", help="Whether to add new split or not")
    parser.add_argument("--qk_replace", action="store_true", help="Whether to replace qk or not")
    parser.add_argument(
        "--input_noise_fix", action="store_true", help="Whether to use input noise fix or not"
    )
    parser.add_argument(
        "--save_every_timestep", action="store_true", help="Whether to save every timestep or not"
    )
    parser.add_argument("--qformer", action="store_true", help="Whether to use qformer or not")
    parser.add_argument("--layernorm_fix", action="store_true", help="Whether to use fixed layernorm or not")
    parser.add_argument(
        "--text_only_norm_final", action="store_true", help="Whether to norm final feature or not"
    )
    parser.add_argument(
        "--pos_embed_inf_match",
        action="store_true",
        help="Whether to use positional embedding for inference match or not",
    )
    parser.add_argument(
        "--second_stage", action="store_true", help="Whether to use second stage video training or not"
    )
    parser.add_argument(
        "--second_stage_ref_image", action="store_true", help="Whether to use second stage ref image or not"
    )
    parser.add_argument(
        "--video_anno",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--video_instance_root",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--non_shared_pos_embed",
        action="store_true",
        help="Whether to use non shared positional embedding or not",
    )
    parser.add_argument(
        "--random_pos", action="store_true", help="Whether to use random positional embedding or not"
    )
    parser.add_argument(
        "--video_ref_root",
        type=str,
        default=None,
    )
    parser.add_argument("--joint_train", action="store_true", help="Whether to use joint training or not")
    parser.add_argument(
        "--prob_sample_video",
        type=float,
        default=0.05,
    )
    parser.add_argument("--random_drop_full", action="store_true", help="Whether to use random drop or not")
    parser.add_argument(
        "--random_drop_prob",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--random_pad_zero", action="store_true", help="Whether to use random pad zero or not"
    )
    parser.add_argument(
        "--inference_num_frames",
        type=int,
        default=49,
    )
    parser.add_argument("--image_man", action="store_true", help="Whether to use image manipulation or not")
    parser.add_argument(
        "--phase_name",
        type=str,
        default="validation",
    )
    parser.add_argument("--noise_mix", action="store_true", help="Whether to use noise mix or not")
    parser.add_argument(
        "--video_count",
        type=int,
        default=-1,
    )
    parser.add_argument("--fix_ds_size", action="store_true", help="Whether to fix the dataset size or not")
    ## quali sampling
    parser.add_argument("--quali_sampling", action="store_true", help="Whether to use quali sampling or not")
    ## only when quali sampling is on  # phase_name???
    parser.add_argument(
        "--quali_shard",
        type=int,
        default=0,
    )
    parser.add_argument("--quali_total_shards", type=int, default=4)
    parser.add_argument(
        "--num_of_prompts",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--test_prompt_path",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--quali_output_dir",
        type=str,
        default=None,
        help="Optional output root for qualitative samples. Defaults to <output_dir>/quali_samples.",
    )
    parser.add_argument(
        "--quali_save_frames",
        action="store_true",
        help="Also save per-frame PNGs for qualitative samples. By default only MP4 files are written.",
    )
    parser.add_argument(
        "--opens2v_eval_single", action="store_true", help="Whether to use opens2v eval single or not"
    )
    parser.add_argument(
        "--fill_side_full",
        action="store_true",
        help="whether to fill in the whole part of the reference image resolution with padding",
    )
    parser.add_argument(
        "--skip_validation_frames",
        action="store_true",
        help="Skip exporting per-frame images during validation/quali sampling to reduce I/O overhead.",
    )
    parser.add_argument(
        "--trial", type=int, default=0, help="whether to use multiple trials during sampling process"
    )
    return parser.parse_args()
