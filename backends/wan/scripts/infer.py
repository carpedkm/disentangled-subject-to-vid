#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import json
import logging
import multiprocessing as mp
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image


DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, "
    "static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
    "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, "
    "fused fingers, still picture, messy background, three legs, many people in the background, "
    "walking backwards"
)
DEFAULT_DYNAMIC_PROMPT_SUFFIX = (
    "dynamic, camera movement in dynamic manner, 4K high quality, "
    "object moving dynamically with high fidelity"
)


@dataclass(frozen=True)
class InferenceItem:
    subject: str
    tag: str
    prompt: str
    image_path: str
    output_name: str
    seed: int
    global_index: int


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_wan_repo_root = Path(os.environ.get("WAN_REPO_ROOT", script_dir.parent)).resolve()
    default_finetune_root = Path(os.environ.get("FINETUNE_ROOT", default_wan_repo_root / "data")).resolve()
    visible_devices = [dev.strip() for dev in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if dev.strip()]
    default_gpus = ",".join(str(index) for index in range(len(visible_devices))) if visible_devices else "0,1,2,3"

    preset = argparse.ArgumentParser(add_help=False)
    preset.add_argument("--preset", choices=("wan21", "wan22"), default="wan22")
    selected, _ = preset.parse_known_args()
    wan21 = selected.preset == "wan21"
    parser = argparse.ArgumentParser(
        parents=[preset], description="Wan subject-to-video inference with one pipeline per GPU."
    )
    parser.add_argument(
        "--wan_repo_root",
        default=str(default_wan_repo_root),
    )
    parser.add_argument("--model_id", default="Wan-AI/Wan2.1-T2V-1.3B" if wan21 else "Wan-AI/Wan2.2-TI2V-5B")
    parser.add_argument("--tokenizer_model_id", default="Wan-AI/Wan2.1-T2V-1.3B")
    parser.add_argument("--model_local_path", default=None)
    parser.add_argument("--lora_path", required=True)
    parser.add_argument("--lora_alpha", type=float, default=1.0)
    parser.add_argument("--prompt_json", default=str(default_finetune_root / "zs_prompts.json"))
    parser.add_argument("--manifest_json", default=None)
    parser.add_argument("--ref_dir", default=str(default_finetune_root / "processed_upscaled"))
    parser.add_argument("--ref_suffix", default="-Picsart-AiImageEnhancer.png")
    parser.add_argument(
        "--output_dir",
        default=str(default_wan_repo_root / "outputs" / selected.preset),
    )
    parser.add_argument("--gpus", default=default_gpus)
    parser.add_argument("--num_prompts", type=int, default=4)
    parser.add_argument("--limit_subjects", type=int, default=-1)
    parser.add_argument("--prompt_prefix", default="<cls> ")
    parser.add_argument("--dynamic_prompt", action="store_true")
    parser.add_argument("--dynamic_prompt_suffix", default=DEFAULT_DYNAMIC_PROMPT_SUFFIX)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seed_mode", choices=["fixed", "increment"], default="fixed")
    parser.add_argument("--height", type=int, default=480 if wan21 else 704)
    parser.add_argument("--width", type=int, default=832 if wan21 else 1280)
    parser.add_argument("--num_frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--cfg_scale", type=float, default=5.0)
    parser.add_argument("--phantom_cfg", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--image_cfg_scale", type=float, default=1.0 if wan21 else 2.5)
    parser.add_argument("--text_cfg_scale", type=float, default=4.0 if wan21 else 5.0)
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--negative_prompt", default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow_download", action="store_true")
    parser.add_argument("--disable_vram_management", action="store_true")
    parser.add_argument("--num_persistent_param_in_dit", type=int, default=None)
    parser.add_argument("--vram_limit", type=float, default=None)
    parser.add_argument("--vram_buffer", type=float, default=0.5)
    parser.add_argument("--no_cache_prompt_embeds", action="store_true")
    parser.add_argument("--no_cache_ref_latents", action="store_true")
    parser.add_argument("--no_white_pad_refs", action="store_true")
    parser.add_argument("--no_tiled", action="store_true", default=wan21)
    parser.add_argument("--tiled", action="store_false", dest="no_tiled")
    parser.add_argument("--tile_size", default="30,52")
    parser.add_argument("--tile_stride", default="15,26")
    parser.add_argument("--codec", default="libx264")
    parser.add_argument("--ffmpeg_preset", default=None if wan21 else "ultrafast")
    parser.add_argument("--ffmpeg_crf", type=int, default=None if wan21 else 18)
    parser.add_argument("--video_quality", type=int, default=5 if wan21 else None)
    parser.add_argument("--show_denoise_progress", action="store_true")
    parser.add_argument("--empty_cache_each_item", action="store_true")
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def prepend_sys_path(path: str) -> None:
    if path and path not in sys.path:
        sys.path.insert(0, path)


def parse_pair(text: str, name: str) -> Tuple[int, int]:
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 2:
        raise ValueError(f"--{name} must be formatted as A,B, got {text!r}")
    return int(parts[0]), int(parts[1])


def parse_gpus(gpus: str) -> List[str]:
    parsed = []
    for raw in gpus.split(","):
        raw = raw.strip()
        if raw:
            parsed.append(raw)
    if not parsed:
        raise ValueError("--gpus must contain at least one GPU id.")
    return parsed


def checkpoint_step(path: str) -> int:
    match = re.search(r"(?:step|checkpoint)-(\d+)", os.path.basename(os.path.normpath(path)))
    return int(match.group(1)) if match else 0


def safe_slug(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    return text.strip("_") or "sample"


def add_prompt_prefix(prompt: str, prefix: str) -> str:
    if not prefix or prefix == "__NONE__":
        return prompt
    stripped_prefix = prefix.strip()
    if stripped_prefix and prompt.lstrip().startswith(stripped_prefix):
        return prompt
    return prefix + prompt


def add_dynamic_prompt(prompt: str, enabled: bool, suffix: str) -> str:
    suffix = suffix.strip()
    if not enabled or not suffix:
        return prompt
    stripped = prompt.rstrip()
    if suffix in stripped:
        return stripped
    separator = " " if stripped.endswith((",", ";", ":")) else ", "
    return f"{stripped}{separator}{suffix}"


def format_prompt(prompt: str, args: argparse.Namespace) -> str:
    return add_dynamic_prompt(
        add_prompt_prefix(prompt, args.prompt_prefix),
        args.dynamic_prompt,
        args.dynamic_prompt_suffix,
    )


def find_ref_image(ref_dir: str, subject: str, ref_suffix: str) -> str:
    candidates = []
    if ref_suffix:
        candidates.append(os.path.join(ref_dir, f"{subject}{ref_suffix}"))
    for stem in (
        subject,
        f"{subject}-Picsart-AiImageEnhancer",
        f"{subject}_processed",
        f"{subject}_omini_processed",
    ):
        for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            candidates.append(os.path.join(ref_dir, stem + ext))

    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"No reference image found for {subject!r} under {ref_dir}")


def seed_for_item(base_seed: int, seed_mode: str, index: int) -> int:
    return base_seed + index if seed_mode == "increment" else base_seed


def output_name(subject: str, tag: str, step: int, seed: int) -> str:
    pieces = [safe_slug(subject), safe_slug(tag)]
    if step:
        pieces.append(f"step{step}")
    pieces.append(f"seed{seed}")
    return "_".join(pieces) + ".mp4"


def explicit_manifest_output_name(raw: Dict[str, Any]) -> Optional[str]:
    explicit = raw.get("output_name") or raw.get("video_name") or raw.get("video_id")
    if explicit is None:
        return None
    name = os.path.basename(str(explicit).strip())
    if not name:
        return None
    return name if name.lower().endswith(".mp4") else f"{name}.mp4"


def load_prompt_json_items(args: argparse.Namespace, step: int) -> List[InferenceItem]:
    with open(args.prompt_json, "r", encoding="utf-8") as handle:
        prompt_data: Dict[str, Sequence[str]] = json.load(handle)

    subjects = list(prompt_data.keys())
    if args.limit_subjects > 0:
        subjects = subjects[: args.limit_subjects]

    items: List[InferenceItem] = []
    for subject in subjects:
        prompts = prompt_data[subject]
        if isinstance(prompts, str):
            prompts = [prompts]
        prompt_list = [prompt for prompt in list(prompts) if isinstance(prompt, str) and prompt.strip()]
        prompt_list = prompt_list[: args.num_prompts] if args.num_prompts > 0 else prompt_list
        if not prompt_list:
            continue
        image_path = find_ref_image(args.ref_dir, subject, args.ref_suffix)
        for prompt_index, prompt in enumerate(prompt_list):
            global_index = len(items)
            seed = seed_for_item(args.seed, args.seed_mode, global_index)
            tag = f"p{prompt_index}"
            items.append(
                InferenceItem(
                    subject=subject,
                    tag=tag,
                    prompt=format_prompt(prompt, args),
                    image_path=image_path,
                    output_name=output_name(subject, tag, step, seed),
                    seed=seed,
                    global_index=global_index,
                )
            )
    return items


def load_manifest_items(args: argparse.Namespace, step: int) -> List[InferenceItem]:
    with open(args.manifest_json, "r", encoding="utf-8") as handle:
        data: Any = json.load(handle)

    manifest_dir = os.path.dirname(os.path.abspath(args.manifest_json))
    raw_samples = data.get("samples") if isinstance(data, dict) else data
    if not isinstance(raw_samples, list):
        raise ValueError("manifest_json must be a list or a dict containing a samples list.")

    items: List[InferenceItem] = []
    for raw in raw_samples:
        if not isinstance(raw, dict):
            continue
        prompt = raw.get("prompt")
        image_path = raw.get("image_path") or raw.get("image")
        if not prompt or not image_path:
            continue
        if not os.path.isabs(image_path):
            image_path = os.path.abspath(os.path.join(manifest_dir, image_path))
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Manifest image not found: {image_path}")
        subject = str(raw.get("class_key") or raw.get("subject") or Path(image_path).stem)
        tag = str(raw.get("tag") or f"p{len(items)}")
        seed = int(raw.get("seed", seed_for_item(args.seed, args.seed_mode, len(items))))
        explicit_output_name = explicit_manifest_output_name(raw)
        items.append(
            InferenceItem(
                subject=subject,
                tag=tag,
                prompt=format_prompt(str(prompt), args),
                image_path=image_path,
                output_name=explicit_output_name or output_name(subject, tag, step, seed),
                seed=seed,
                global_index=len(items),
            )
        )
    return items


def load_items(args: argparse.Namespace) -> List[InferenceItem]:
    step = checkpoint_step(args.lora_path)
    if args.manifest_json:
        return load_manifest_items(args, step)
    return load_prompt_json_items(args, step)


def shard_items(items: Sequence[InferenceItem], num_shards: int) -> List[List[InferenceItem]]:
    shards = [[] for _ in range(num_shards)]
    for index, item in enumerate(items):
        shards[index % num_shards].append(item)
    return shards


def load_reference_image(path: str, width: int, height: int, white_pad: bool) -> Image.Image:
    with Image.open(path) as image:
        image = image.convert("RGB")
        if not white_pad:
            ratio = max(width / image.width, height / image.height)
            new_size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
            left = (image.width - width) // 2
            top = (image.height - height) // 2
            return image.crop((left, top, left + width, top + height))

        ratio = min(width / image.width, height / image.height)
        new_size = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (width, height), (255, 255, 255))
        canvas.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
        return canvas


def save_video_fast(
    frames: Sequence[Image.Image],
    save_path: str,
    fps: int,
    codec: str,
    ffmpeg_preset: str,
    ffmpeg_crf: Optional[int],
    video_quality: Optional[int],
) -> None:
    import imageio.v2 as imageio
    import numpy as np

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    ffmpeg_params = []
    if ffmpeg_preset:
        ffmpeg_params.extend(["-preset", ffmpeg_preset])
    if ffmpeg_crf is not None:
        ffmpeg_params.extend(["-crf", str(ffmpeg_crf)])
    ffmpeg_params.extend(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])

    writer_kwargs: Dict[str, Any] = {
        "fps": fps,
        "macro_block_size": None,
        "ffmpeg_params": ffmpeg_params,
    }
    if codec:
        writer_kwargs["codec"] = codec
    if video_quality is not None and ffmpeg_crf is None:
        writer_kwargs["quality"] = video_quality

    writer = imageio.get_writer(save_path, **writer_kwargs)
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame))
    finally:
        writer.close()


class PromptEmbedCache:
    def __init__(self, pipe: Any, device: str, enabled: bool, negative_prompt: str):
        self.pipe = pipe
        self.device = device
        self.enabled = enabled
        self.negative_prompt = negative_prompt
        self.positive: Dict[str, Any] = {}
        self.negative: Dict[str, Any] = {}

    def preload(self, prompts: Sequence[str]) -> None:
        if not self.enabled:
            return
        import torch

        unique_prompts = sorted(set(prompts))
        self.pipe.load_models_to_device(["text_encoder"])
        with torch.inference_mode():
            for prompt in unique_prompts:
                self.positive[prompt] = self.pipe.prompter.encode_prompt(
                    prompt,
                    positive=True,
                    device=self.device,
                ).to(dtype=self.pipe.torch_dtype, device=self.device)
            self.negative[self.negative_prompt] = self.pipe.prompter.encode_prompt(
                self.negative_prompt,
                positive=False,
                device=self.device,
            ).to(dtype=self.pipe.torch_dtype, device=self.device)
        self.pipe.load_models_to_device([])

    def prompt_arg(self, prompt: str) -> Any:
        return self.positive.get(prompt, prompt)

    def negative_arg(self) -> Any:
        return self.negative.get(self.negative_prompt, self.negative_prompt)


class ReferenceLatentCache:
    def __init__(
        self,
        pipe: Any,
        enabled: bool,
        width: int,
        height: int,
        tiled: bool,
        tile_size: Tuple[int, int],
        tile_stride: Tuple[int, int],
        white_pad: bool,
    ):
        self.pipe = pipe
        self.enabled = enabled
        self.width = width
        self.height = height
        self.tiled = tiled
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        self.white_pad = white_pad
        self.image_cache: Dict[str, Image.Image] = {}
        self.latent_cache: Dict[str, Any] = {}

    def image(self, path: str) -> Image.Image:
        key = os.path.abspath(path)
        if key not in self.image_cache:
            self.image_cache[key] = load_reference_image(path, self.width, self.height, self.white_pad)
        return self.image_cache[key]

    def input_arg(self, path: str) -> Any:
        if not self.enabled:
            return self.image(path)
        import torch

        key = os.path.abspath(path)
        if key not in self.latent_cache:
            self.pipe.load_models_to_device(["vae"])
            image = self.image(path).resize((self.width, self.height), Image.Resampling.LANCZOS)
            image_tensor = self.pipe.preprocess_image(image).transpose(0, 1)
            with torch.inference_mode():
                latent = self.pipe.vae.encode(
                    [image_tensor.to(dtype=self.pipe.torch_dtype, device=self.pipe.device)],
                    device=self.pipe.device,
                    tiled=self.tiled,
                    tile_size=self.tile_size,
                    tile_stride=self.tile_stride,
                )
            self.latent_cache[key] = latent.to(dtype=self.pipe.torch_dtype, device=self.pipe.device).detach()
            self.pipe.load_models_to_device([])
        return self.latent_cache[key]


def build_pipeline(args: argparse.Namespace, device: str) -> Any:
    import torch
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline

    skip_download = not args.allow_download
    model_configs, tokenizer_config = make_wan_model_configs(args, ModelConfig, skip_download)
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
    )
    if pipe.text_encoder is None:
        raise RuntimeError("Wan text encoder failed to load; check model_local_path and tokenizer_model_id.")
    pipe.eval()
    pipe.load_lora(pipe.dit, args.lora_path, alpha=args.lora_alpha)
    if args.disable_vram_management:
        pipe.to(device)
    else:
        pipe.enable_vram_management(
            num_persistent_param_in_dit=args.num_persistent_param_in_dit,
            vram_limit=args.vram_limit,
            vram_buffer=args.vram_buffer,
        )
    return pipe


def make_wan_model_configs(
    args: argparse.Namespace,
    model_config_cls: Any,
    skip_download: bool,
) -> Tuple[List[Any], Any]:
    model_local_path = args.model_local_path or os.path.join(args.wan_repo_root, "models")
    common = {"local_model_path": model_local_path, "skip_download": skip_download}
    model_configs = [
        model_config_cls(
            model_id=args.model_id,
            origin_file_pattern="diffusion_pytorch_model*.safetensors",
            offload_device="cpu",
            **common,
        ),
        model_config_cls(
            model_id=args.tokenizer_model_id,
            origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
            offload_device="cpu",
            **common,
        ),
        model_config_cls(
            model_id=args.model_id,
            origin_file_pattern="Wan2.1_VAE.pth" if args.preset == "wan21" else "Wan2.2_VAE.pth",
            offload_device="cpu",
            **common,
        ),
    ]
    tokenizer_config = model_config_cls(
        model_id=args.tokenizer_model_id,
        origin_file_pattern="google/*",
        **common,
    )
    return model_configs, tokenizer_config


def config_paths(config: Any) -> List[str]:
    if config.path is None:
        return []
    if isinstance(config.path, str):
        return [config.path]
    return list(config.path)


def ensure_model_files(args: argparse.Namespace) -> None:
    from diffsynth.pipelines.wan_video import ModelConfig

    skip_download = not args.allow_download
    model_configs, tokenizer_config = make_wan_model_configs(args, ModelConfig, skip_download)
    missing = []
    for config in [*model_configs, tokenizer_config]:
        config.download_if_necessary()
        paths = config_paths(config)
        existing_paths = [path for path in paths if os.path.exists(path)]
        if not existing_paths:
            missing.append(f"{config.model_id}:{config.origin_file_pattern}")

    if missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing Wan model files under {args.model_local_path}: {missing_text}. "
            "Pass --allow_download to fetch weights or --model_local_path to select a populated cache."
        )

    if args.allow_download:
        logging.info("Model files are ready under %s; workers will reuse the local cache", args.model_local_path)
        args.allow_download = False


def worker_main(worker_id: int, gpu_id: str, items: List[InferenceItem], args_dict: Dict[str, Any]) -> None:
    import torch
    from tqdm import tqdm

    args = argparse.Namespace(**args_dict)
    prepend_sys_path(args.wan_repo_root)
    device = gpu_id if gpu_id.startswith("cuda") else f"cuda:{gpu_id}"
    if torch.cuda.is_available():
        torch.cuda.set_device(device)

    logging.info("[gpu=%s] loading Wan pipeline once for %d jobs", gpu_id, len(items))
    pipe = build_pipeline(args, device)
    tile_size = parse_pair(args.tile_size, "tile_size")
    tile_stride = parse_pair(args.tile_stride, "tile_stride")
    tiled = not args.no_tiled

    prompt_cache = PromptEmbedCache(
        pipe=pipe,
        device=device,
        enabled=not args.no_cache_prompt_embeds,
        negative_prompt=args.negative_prompt,
    )
    prompt_cache.preload([item.prompt for item in items])

    ref_cache = ReferenceLatentCache(
        pipe=pipe,
        enabled=not args.no_cache_ref_latents,
        width=args.width,
        height=args.height,
        tiled=tiled,
        tile_size=tile_size,
        tile_stride=tile_stride,
        white_pad=not args.no_white_pad_refs,
    )

    def progress_bar(iterable):
        return tqdm(
            iterable,
            disable=not args.show_denoise_progress,
            desc=f"gpu{gpu_id}",
            leave=False,
        )

    for local_index, item in enumerate(items, 1):
        out_path = os.path.join(args.output_dir, item.output_name)
        if os.path.exists(out_path) and not args.overwrite:
            logging.info("[gpu=%s] skip existing %s", gpu_id, out_path)
            continue

        logging.info(
            "[gpu=%s] %d/%d subject=%s tag=%s seed=%d",
            gpu_id,
            local_index,
            len(items),
            item.subject,
            item.tag,
            item.seed,
        )
        # Wan2.1 appends a reference latent. Wan2.2 conditions its native first frame.
        reference = ref_cache.input_arg(item.image_path)
        append_reference = args.preset == "wan21" and not args.no_cache_ref_latents
        with torch.inference_mode():
            video = pipe(
                prompt=prompt_cache.prompt_arg(item.prompt),
                input_image=None if append_reference else reference,
                precomputed_y=reference if append_reference else None,
                negative_prompt=prompt_cache.negative_arg(),
                seed=item.seed,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
                cfg_scale=args.cfg_scale,
                phantom_cfg=args.phantom_cfg,
                image_cfg_scale=args.image_cfg_scale,
                text_cfg_scale=args.text_cfg_scale,
                num_inference_steps=args.num_steps,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
                progress_bar_cmd=progress_bar,
            )

        save_video_fast(
            video,
            out_path,
            fps=args.fps,
            codec=args.codec,
            ffmpeg_preset=args.ffmpeg_preset,
            ffmpeg_crf=args.ffmpeg_crf,
            video_quality=args.video_quality,
        )
        logging.info("[gpu=%s] saved %s", gpu_id, out_path)
        del video
        if args.empty_cache_each_item:
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    configure_logging()
    args = parse_args()
    args.wan_repo_root = os.path.abspath(os.path.expanduser(args.wan_repo_root))
    args.lora_path = os.path.abspath(os.path.expanduser(args.lora_path))
    args.prompt_json = os.path.abspath(os.path.expanduser(args.prompt_json))
    args.ref_dir = os.path.abspath(os.path.expanduser(args.ref_dir))
    args.output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    if args.manifest_json:
        args.manifest_json = os.path.abspath(os.path.expanduser(args.manifest_json))
    if args.model_local_path:
        args.model_local_path = os.path.abspath(os.path.expanduser(args.model_local_path))
    else:
        args.model_local_path = os.path.join(args.wan_repo_root, "models")

    if not os.path.isdir(args.wan_repo_root):
        raise FileNotFoundError(f"wan_repo_root not found: {args.wan_repo_root}")
    if not os.path.exists(args.lora_path):
        raise FileNotFoundError(f"lora_path not found: {args.lora_path}")
    if args.manifest_json is None and not os.path.exists(args.prompt_json):
        raise FileNotFoundError(f"prompt_json not found: {args.prompt_json}")
    if args.manifest_json is None and not os.path.isdir(args.ref_dir):
        raise FileNotFoundError(f"ref_dir not found: {args.ref_dir}")

    prepend_sys_path(args.wan_repo_root)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.makedirs(args.output_dir, exist_ok=True)
    ensure_model_files(args)

    gpus = parse_gpus(args.gpus)
    items = load_items(args)
    if not items:
        raise RuntimeError("No inference items were loaded.")
    shards = shard_items(items, len(gpus))

    logging.info("Wan repo: %s", args.wan_repo_root)
    logging.info("Model local path: %s", args.model_local_path)
    logging.info("LoRA: %s", args.lora_path)
    logging.info("Output: %s", args.output_dir)
    logging.info("Loaded %d text-image pairs across %d GPUs", len(items), len(gpus))
    logging.info(
        "Prompt cache=%s ref latent cache=%s save_images=false",
        not args.no_cache_prompt_embeds,
        not args.no_cache_ref_latents,
    )
    logging.info(
        "CFG: cfg_scale=%s phantom_cfg=%s image_cfg_scale=%s text_cfg_scale=%s",
        args.cfg_scale,
        args.phantom_cfg,
        args.image_cfg_scale,
        args.text_cfg_scale,
    )

    if len(gpus) == 1:
        worker_main(0, gpus[0], shards[0], vars(args))
        return

    mp.set_start_method("spawn", force=True)
    processes = []
    for worker_id, gpu_id in enumerate(gpus):
        process = mp.Process(target=worker_main, args=(worker_id, gpu_id, shards[worker_id], vars(args)))
        process.start()
        processes.append(process)

    failed = []
    for worker_id, process in enumerate(processes):
        process.join()
        if process.exitcode != 0:
            failed.append((worker_id, process.exitcode))
    if failed:
        raise RuntimeError(f"Inference workers failed: {failed}")

    logging.info("Done. Videos saved under %s", args.output_dir)


if __name__ == "__main__":
    main()
