import logging
import os
from functools import lru_cache
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from diffusers.models.embeddings import get_3d_rotary_pos_embed
from diffusers.pipelines.cogvideo.pipeline_cogvideox import get_resize_crop_region_for_grid
from diffusers.training_utils import free_memory
from diffusers.utils import (
    export_to_video,
    export_to_video_with_frames,
    is_wandb_available,
)
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5Tokenizer

if is_wandb_available():
    import wandb
else:
    wandb = None

LOGGER = logging.getLogger(__name__)


def _get_quali_root(args) -> str:
    if getattr(args, "quali_output_dir", None):
        return args.quali_output_dir
    return os.path.join(args.output_dir, "quali_samples")


@lru_cache(maxsize=1)
def _get_clip_processor():
    from transformers import CLIPProcessor

    return CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")


def _get_validation_ref_cache(pipe):
    cache = getattr(pipe, "_validation_ref_cache", None)
    if cache is None:
        cache = {}
        setattr(pipe, "_validation_ref_cache", cache)
    return cache


def _prepare_validation_reference_states(pipe, args, accelerator, validation_reference_image, log):
    import torch.nn.functional as F

    if validation_reference_image is None:
        return None

    use_clip_reference = (
        not args.vae_add and not args.cross_attend and not args.cross_attend_text and not args.qk_replace
    )
    cache_key = (
        validation_reference_image,
        "clip" if use_clip_reference else "vae",
        bool(args.opens2v_eval_single),
        bool(args.fill_side_full),
        args.height_val,
        args.width_val,
    )
    ref_cache = _get_validation_ref_cache(pipe)
    if cache_key in ref_cache:
        return ref_cache[cache_key]

    ref_image = Image.open(validation_reference_image).convert("RGB")
    if use_clip_reference:
        clip_processor = _get_clip_processor()
        processed_image = clip_processor.image_processor(images=ref_image, return_tensors="pt")
        pixel_values = processed_image["pixel_values"].to(
            device=accelerator.device, dtype=pipe.transformer.dtype
        )
        target_height = 224
        target_width = 224

        if pixel_values.shape[-2:] != (target_height, target_width):
            resize = transforms.Resize(
                (target_height, target_width),
                interpolation=transforms.InterpolationMode.BILINEAR,
            )
            pixel_values = resize(pixel_values)

        ref_cache[cache_key] = pixel_values
        return pixel_values

    def _image_to_vae_input(image: Image.Image) -> torch.Tensor:
        ref_tensor = np.array(image)
        ref_tensor = np.expand_dims(ref_tensor, axis=0)
        ref_tensor = torch.from_numpy(ref_tensor).float() / 255.0 * 2.0 - 1.0
        ref_tensor = ref_tensor.permute(0, 3, 1, 2)
        ref_tensor = F.interpolate(
            ref_tensor,
            size=(args.height_val, args.width_val),
            mode="bilinear",
            align_corners=False,
        )
        return (
            ref_tensor.unsqueeze(0)
            .permute(0, 2, 1, 3, 4)
            .to(device=accelerator.device, dtype=pipe.transformer.dtype)
        )

    if args.opens2v_eval_single:
        if args.fill_side_full:
            width, height = ref_image.size
            ratio = min(args.width_val / width, args.height_val / height)
            new_size = (int(width * ratio), int(height * ratio))
            ref_image = ref_image.resize(new_size, Image.LANCZOS)
            new_image = Image.new("RGB", (args.width_val, args.height_val), (255, 255, 255))
            paste_x = (args.width_val - new_size[0]) // 2
            paste_y = (args.height_val - new_size[1]) // 2
            new_image.paste(ref_image, (paste_x, paste_y))
            ref_image = new_image
        else:
            max_side = 380
            width, height = ref_image.size
            if max(width, height) > max_side:
                if width >= height:
                    new_width = max_side
                    new_height = int(height * max_side / width)
                else:
                    new_height = max_side
                    new_width = int(width * max_side / height)
                ref_image = ref_image.resize((new_width, new_height), Image.LANCZOS)

            new_image = Image.new("RGB", (args.width_val, args.height_val), (255, 255, 255))
            paste_x = (args.width_val - ref_image.size[0]) // 2
            paste_y = (args.height_val - ref_image.size[1]) // 2
            new_image.paste(ref_image, (paste_x, paste_y))
            ref_image = new_image

    ref_image = _image_to_vae_input(ref_image)
    with torch.no_grad():
        ref_image_latents = pipe.vae.encode(ref_image).latent_dist
        ref_image_latents = ref_image_latents.sample() * pipe.vae.config.scaling_factor
    ref_image_latents = ref_image_latents.permute(0, 2, 1, 3, 4)
    log.info("Processed reference image latents, shape: %s", ref_image_latents.shape)
    ref_cache[cache_key] = ref_image_latents
    return ref_image_latents


def save_model_card(
    repo_id: str,
    videos=None,
    base_model: str = None,
    validation_prompt=None,
    repo_folder=None,
    fps=8,
):
    """Generate a lightweight model card with validation samples."""

    widget_dict = []
    if videos is not None:
        for i, video in enumerate(videos):
            output_path = os.path.join(repo_folder, f"final_video_{i}.mp4")
            export_to_video(video, output_path, fps=fps)
            widget_dict.append(
                {"text": validation_prompt if validation_prompt else " ", "output": {"url": f"video_{i}.mp4"}}
            )

    model_description = f"""
# CogVideoX LoRA - {repo_id}

<Gallery />

## Model description

These are {repo_id} LoRA weights for {base_model}.

The weights were trained using the [CogVideoX Diffusers trainer](https://github.com/huggingface/diffusers/blob/main/examples/cogvideo/train_cogvideox_lora.py).

Was LoRA for the text encoder enabled? No.

## Download model

[Download the *.safetensors LoRA]({repo_id}/tree/main) in the Files & versions tab.

## Use it with the [🧨 diffusers library](https://github.com/huggingface/diffusers)

```py
from diffusers import CogVideoXPipeline
import torch

pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-5b", torch_dtype=torch.bfloat16).to("cuda")
pipe.load_lora_weights("{repo_id}", weight_name="pytorch_lora_weights.safetensors", adapter_name=["cogvideox-lora"])

# The LoRA adapter weights are determined by what was used for training.
# In this case, we assume `--lora_alpha` is 32 and `--rank` is 64.
# It can be made lower or higher from what was used in training to decrease or amplify the effect
# of the LoRA upto a tolerance, beyond which one might notice no effect at all or overflows.
pipe.set_adapters(["cogvideox-lora"], [32 / 64])

video = pipe("{validation_prompt}", guidance_scale=6, use_dynamic_cfg=True).frames[0]
```

For more details, including weighting, merging and fusing LoRAs, check the [documentation on loading LoRAs in diffusers](https://huggingface.co/docs/diffusers/main/en/using-diffusers/loading_adapters)

## License

Please adhere to the licensing terms as described [here](https://huggingface.co/THUDM/CogVideoX-5b/blob/main/LICENSE) and [here](https://huggingface.co/THUDM/CogVideoX-2b/blob/main/LICENSE).
"""
    model_card = load_or_create_model_card(
        repo_id_or_path=repo_id,
        from_training=True,
        license="other",
        base_model=base_model,
        prompt=validation_prompt,
        model_description=model_description,
        widget=widget_dict,
    )
    tags = [
        "text-to-video",
        "diffusers-training",
        "diffusers",
        "lora",
        "cogvideox",
        "cogvideox-diffusers",
        "template:sd-lora",
    ]

    model_card = populate_model_card(model_card, tags=tags)
    model_card.save(os.path.join(repo_folder, "README.md"))


def log_validation(
    pipe,
    args,
    accelerator,
    pipeline_args,
    epoch,
    ckpt_step: int = 0,
    is_final_validation: bool = False,
    phase_name: str = "validation",
    logger: Optional[logging.Logger] = None,
    test_prompt_subject: Optional[str] = None,
    prompt_index: Optional[int] = None,
    test_id: Optional[int] = None,
):
    """Run validation inference and log to trackers/W&B."""

    log = logger or LOGGER
    log.info(
        "Running validation... \n Generating %s videos with prompt: %s.",
        args.num_validation_videos,
        pipeline_args["prompt"],
    )

    pipe = pipe.to(accelerator.device)
    pipe.transformer.eval()
    pipe.vae.eval()
    pipe.text_encoder.eval()
    if hasattr(pipe, "clip_text_encoder"):
        pipe.clip_text_encoder.eval()
    if args.quali_sampling:
        quali_root = _get_quali_root(args)
        if args.opens2v_eval_single:
            if args.fill_side_full:
                quali_output_dir = os.path.join(
                    quali_root,
                    f"checkpoint-{ckpt_step}-opens2veval-single-full-seed-{args.seed}-resample-trial-{args.trial}",
                )
            else:
                quali_output_dir = os.path.join(
                    quali_root,
                    f"checkpoint-{ckpt_step}-opens2veval-single-seed-{args.seed}-resample-trial-{args.trial}",
                )
            if test_id is not None:
                filename = os.path.join(quali_output_dir, f"{test_id}.mp4")
            else:
                filename = None
        else:
            quali_output_dir = os.path.join(
                quali_root,
                f"checkpoint-{ckpt_step}-ours-eval-seed-{args.seed}-trial-{args.trial}",
            )
            if test_prompt_subject is not None and prompt_index is not None:
                filename = os.path.join(
                    quali_output_dir,
                    f"{test_prompt_subject}_{prompt_index}.mp4",
                )
            else:
                filename = None
        if filename and os.path.exists(filename):
            log.info("Skipping existing video: %s", filename)
            return
    prepared_ref_states = None
    if args.dataset_name == "customization":
        if "validation_reference_image" in pipeline_args:
            if args.fill_side_full:
                assert args.opens2v_eval_single, (
                    "The --fill_side_full flag is only applicable when --opens2v_eval_single is set."
                )
            prepared_ref_states = _prepare_validation_reference_states(
                pipe,
                args,
                accelerator,
                pipeline_args["validation_reference_image"],
                log,
            )
        else:
            log.warning("No reference image provided for customization validation")
    videos = []
    for vid_idx in range(args.num_validation_videos):
        current_pipeline_args = pipeline_args.copy()

        # Tie latent sampling to the provided seed so validation is reproducible.
        if args.seed is not None:
            current_pipeline_args["generator"] = torch.Generator(device=accelerator.device).manual_seed(
                args.seed + vid_idx
            )

        if prepared_ref_states is not None:
            current_pipeline_args["ref_img_states"] = prepared_ref_states
            current_pipeline_args.pop("validation_reference_image", None)

        try:
            log.info("Generating video with args: %s", current_pipeline_args)
            inference_args = {
                "num_inference_steps": 50,
                "output_type": "np",
                "guidance_scale": args.guidance_scale,
                "use_dynamic_cfg": args.use_dynamic_cfg,
                "height": args.height_val,
                "width": args.width_val,
                "num_frames": args.inference_num_frames,
                "eval": True,
            }
            current_pipeline_args.update(inference_args)
            with torch.no_grad():
                output = pipe(**current_pipeline_args)
                video = output.frames[0]
            videos.append(video)
            log.info("Successfully generated video, shape: %s", video.shape)
        except Exception as exc:  # pragma: no cover
            log.error("Error during video generation: %s", exc)
            log.error("Pipeline arguments: %s", current_pipeline_args)
            raise

    video_filenames = []
    for i, video in enumerate(videos):
        prompt = (
            pipeline_args["prompt"][:25]
            .replace(" ", "_")
            .replace("'", "_")
            .replace('"', "_")
            .replace("/", "_")
        )
        if args.quali_sampling and not args.opens2v_eval_single:
            max_num_frames = current_pipeline_args["num_frames"]
            quali_root = _get_quali_root(args)
            quali_output_dir = os.path.join(
                quali_root,
                f"checkpoint-{ckpt_step}-ours-eval-seed-{args.seed}-trial-{args.trial}",
            )
            if not os.path.exists(quali_output_dir):
                os.makedirs(quali_output_dir, exist_ok=True)
            filename = os.path.join(
                quali_output_dir,
                f"{test_prompt_subject}_{prompt_index}.mp4",
            )
            output_frames_dir = os.path.join(
                quali_output_dir,
                f"ckpt_{ckpt_step}_white_{phase_name}_video_{i}_max_n_f_{max_num_frames}_{prompt}",
            )
        elif args.quali_sampling and args.opens2v_eval_single:
            quali_root = _get_quali_root(args)
            if args.fill_side_full:
                quali_output_dir = os.path.join(
                    quali_root,
                    f"checkpoint-{ckpt_step}-opens2veval-single-full-seed-{args.seed}-resample-trial-{args.trial}",
                )
            else:
                quali_output_dir = os.path.join(
                    quali_root,
                    f"checkpoint-{ckpt_step}-opens2veval-single-seed-{args.seed}-resample-trial-{args.trial}",
                )
            if not os.path.exists(quali_output_dir):
                os.makedirs(quali_output_dir, exist_ok=True)
            filename = os.path.join(
                quali_output_dir,
                f"{test_id}.mp4",
            )
            output_frames_dir = os.path.join(
                os.path.join(quali_output_dir, "frames"),
                f"{test_id}_frames",
            )
        else:
            max_num_frames = current_pipeline_args["num_frames"]
            filename = os.path.join(
                args.output_dir,
                f"ckpt_{ckpt_step}_white_{phase_name}_video_{i}_max_n_f_{max_num_frames}_{prompt}.mp4",
            )
            output_frames_dir = os.path.join(
                args.output_dir,
                f"ckpt_{ckpt_step}_white_{phase_name}_video_{i}_max_n_f_{max_num_frames}_{prompt}",
            )
        if getattr(args, "skip_validation_frames", False) or (
            args.quali_sampling and not getattr(args, "quali_save_frames", False)
        ):
            export_to_video(video, filename, fps=args.fps)
        else:
            export_to_video_with_frames(
                video_frames=video,
                output_video_path=filename,
                output_frames_dir=output_frames_dir,
                fps=args.fps,
            )
        video_filenames.append(filename)

    for tracker in accelerator.trackers:
        if tracker.name == "wandb" and wandb is not None:
            tracker.log(
                {
                    phase_name: [
                        wandb.Video(filename, caption=f"{i}: {pipeline_args['prompt']}")
                        for i, filename in enumerate(video_filenames)
                    ],
                    f"{phase_name}_epoch": epoch,
                }
            )

    free_memory()
    return videos


def _get_clip_prompt_embeds(
    tokenizer,
    text_encoder,
    prompt,
    num_videos_per_prompt=1,
    max_sequence_length=226,
    device=None,
    dtype=None,
    text_input_ids=None,
):
    with torch.no_grad():
        clip_prompt_tokenized = tokenizer(
            prompt, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
        )
        clip_prompt_tokenized = clip_prompt_tokenized.to(device)
        clip_prompt_embeds = text_encoder(clip_prompt_tokenized.input_ids)
        if isinstance(clip_prompt_embeds, tuple):
            clip_prompt_embeds = clip_prompt_embeds[0]
        elif isinstance(clip_prompt_embeds, dict):
            clip_prompt_embeds = clip_prompt_embeds["last_hidden_state"]
        else:
            raise ValueError(f"Unexpected output type from text_encoder: {type(clip_prompt_embeds)}")

        clip_prompt_embeds = clip_prompt_embeds.to(dtype=dtype, device=device)

    _, seq_len, _ = clip_prompt_embeds.shape
    clip_prompt_embeds = clip_prompt_embeds.repeat(1, num_videos_per_prompt, 1)
    clip_prompt_embeds = clip_prompt_embeds.view(
        clip_prompt_embeds.shape[0] * num_videos_per_prompt, seq_len, -1
    )
    return clip_prompt_embeds


def _get_t5_prompt_embeds(
    tokenizer: T5Tokenizer,
    text_encoder: T5EncoderModel,
    prompt: Union[str, List[str]],
    num_videos_per_prompt: int = 1,
    max_sequence_length: int = 226,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    text_input_ids=None,
):
    prompt = [prompt] if isinstance(prompt, str) else prompt
    batch_size = len(prompt)

    if tokenizer is not None:
        text_inputs = tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
    elif text_input_ids is None:
        raise ValueError("`text_input_ids` must be provided when the tokenizer is not specified.")

    prompt_embeds = text_encoder(text_input_ids.to(device))[0]
    prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
    _, seq_len, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)
    return prompt_embeds


def encode_prompt(
    tokenizer: T5Tokenizer,
    text_encoder: T5EncoderModel,
    clip_tokenizer: CLIPTokenizer,
    clip_text_encoder: CLIPTextModel,
    prompt: Union[str, List[str]],
    num_videos_per_prompt: int = 1,
    max_sequence_length: int = 226,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    text_input_ids=None,
):
    prompt = [prompt] if isinstance(prompt, str) else prompt
    prompt_embeds = _get_t5_prompt_embeds(
        tokenizer,
        text_encoder,
        prompt=prompt,
        num_videos_per_prompt=num_videos_per_prompt,
        max_sequence_length=max_sequence_length,
        device=device,
        dtype=dtype,
        text_input_ids=text_input_ids,
    )

    clip_prompt_embeds = _get_clip_prompt_embeds(
        clip_tokenizer,
        clip_text_encoder,
        prompt=prompt,
        num_videos_per_prompt=num_videos_per_prompt,
        max_sequence_length=max_sequence_length,
        device=device,
        dtype=dtype,
        text_input_ids=text_input_ids,
    )
    return prompt_embeds, clip_prompt_embeds


def compute_prompt_embeddings(
    tokenizer,
    text_encoder,
    clip_tokenizer,
    clip_text_encoder,
    prompt,
    max_sequence_length,
    device,
    dtype,
    requires_grad: bool = False,
):
    if requires_grad:
        return encode_prompt(
            tokenizer,
            text_encoder,
            clip_tokenizer,
            clip_text_encoder,
            prompt,
            num_videos_per_prompt=1,
            max_sequence_length=max_sequence_length,
            device=device,
            dtype=dtype,
        )

    with torch.no_grad():
        return encode_prompt(
            tokenizer,
            text_encoder,
            clip_tokenizer,
            clip_text_encoder,
            prompt,
            num_videos_per_prompt=1,
            max_sequence_length=max_sequence_length,
            device=device,
            dtype=dtype,
        )


def prepare_rotary_positional_embeddings(
    height: int,
    width: int,
    num_frames: int,
    vae_scale_factor_spatial: int = 8,
    patch_size: int = 2,
    attention_head_dim: int = 64,
    device: Optional[torch.device] = None,
    base_height: int = 480,
    base_width: int = 720,
) -> Tuple[torch.Tensor, torch.Tensor]:
    grid_height = height // (vae_scale_factor_spatial * patch_size)
    grid_width = width // (vae_scale_factor_spatial * patch_size)
    base_size_width = base_width // (vae_scale_factor_spatial * patch_size)
    base_size_height = base_height // (vae_scale_factor_spatial * patch_size)

    grid_crops_coords = get_resize_crop_region_for_grid(
        (grid_height, grid_width), base_size_width, base_size_height
    )
    freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
        embed_dim=attention_head_dim,
        crops_coords=grid_crops_coords,
        grid_size=(grid_height, grid_width),
        temporal_size=num_frames,
    )

    freqs_cos = freqs_cos.to(device=device)
    freqs_sin = freqs_sin.to(device=device)
    return freqs_cos, freqs_sin


def get_optimizer(
    args, params_to_optimize, use_deepspeed: bool = False, logger: Optional[logging.Logger] = None
):
    """Construct the requested optimizer, handling 8-bit and prodigy variants."""

    log = logger or LOGGER

    if use_deepspeed:
        from accelerate.utils import DummyOptim

        return DummyOptim(
            params_to_optimize,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
            weight_decay=args.adam_weight_decay,
        )

    supported_optimizers = ["adam", "adamw", "prodigy"]
    if args.optimizer not in supported_optimizers:
        log.warning(
            "Unsupported choice of optimizer: %s. Supported optimizers include %s. Defaulting to AdamW",
            args.optimizer,
            supported_optimizers,
        )
        args.optimizer = "adamw"

    if args.use_8bit_adam and args.optimizer.lower() not in ["adam", "adamw"]:
        log.warning(
            "use_8bit_adam is ignored when optimizer is not set to 'Adam' or 'AdamW'. Optimizer was set to %s",
            args.optimizer.lower(),
        )

    def _require_bitsandbytes():
        try:
            import bitsandbytes as bnb  # type: ignore
        except ImportError as exc:  # pragma: no cover - env configuration issue
            raise ImportError(
                "To use 8-bit Adam, please install the bitsandbytes library: `pip install bitsandbytes`."
            ) from exc
        return bnb

    if args.optimizer.lower() == "adamw":
        if args.use_8bit_adam:
            bnb = _require_bitsandbytes()
            optimizer_class = bnb.optim.AdamW8bit
        else:
            optimizer_class = torch.optim.AdamW
        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
            weight_decay=args.adam_weight_decay,
        )
    elif args.optimizer.lower() == "adam":
        if args.use_8bit_adam:
            bnb = _require_bitsandbytes()
            optimizer_class = bnb.optim.Adam8bit
        else:
            optimizer_class = torch.optim.Adam
        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
            weight_decay=args.adam_weight_decay,
        )
    elif args.optimizer.lower() == "prodigy":
        try:
            import prodigyopt
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "To use Prodigy, please install the prodigyopt library: `pip install prodigyopt`."
            ) from exc

        if args.learning_rate <= 0.1:
            log.warning(
                "Learning rate %.3f is low for Prodigy; consider setting it near 1.0.", args.learning_rate
            )

        optimizer = prodigyopt.Prodigy(
            params_to_optimize,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            beta3=args.prodigy_beta3,
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
            decouple=args.prodigy_decouple,
            use_bias_correction=args.prodigy_use_bias_correction,
            safeguard_warmup=args.prodigy_safeguard_warmup,
        )
    else:  # pragma: no cover - fallback path
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")

    return optimizer


__all__ = [
    "save_model_card",
    "log_validation",
    "encode_prompt",
    "compute_prompt_embeddings",
    "prepare_rotary_positional_embeddings",
    "get_optimizer",
]
