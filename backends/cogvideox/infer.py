"""Run the joint CogVideoX-5B adapter on one reference image."""

import argparse
from pathlib import Path

import numpy as np
import torch
from accelerate.utils import set_seed
from diffusers import AutoencoderKLCogVideoX, CogVideoXDPMScheduler
from diffusers.utils import export_to_video
from peft import LoraConfig, set_peft_model_state_dict
from PIL import Image, ImageOps
from safetensors.torch import load_file
from transformers import AutoTokenizer, CLIPTextModel, CLIPTokenizer, T5EncoderModel

from pipeline import CustomCogVideoXPipeline
from transformer import CogVideoXTransformer3DModel

TARGETS = [
    "to_k",
    "to_q",
    "to_v",
    "to_out.0",
    "proj",
    "text_proj",
    "norm1.linear",
    "norm2.linear",
    "ff.net.2",
]
CLIP_ID = "openai/clip-vit-base-patch16"


def attach_adapter(transformer, path, rank=128, alpha=64):
    """Load the project's PEFT-format LoRA and reject incomplete or mismatched files."""
    state = load_file(str(path), device="cpu")
    state = {k.removeprefix("transformer."): v for k, v in state.items()}
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, target_modules=TARGETS))
    expected = {k.replace(".default.", ".") for k, _ in transformer.named_parameters() if ".lora_" in k}
    if set(state) != expected:
        raise ValueError(
            f"Wrong CogVideoX adapter. Missing {len(expected - set(state))} keys, "
            f"unexpected {len(set(state) - expected)} keys."
        )
    result = set_peft_model_state_dict(transformer, state, adapter_name="default")
    if result.unexpected_keys or any(".lora_" in k for k in result.missing_keys):
        raise ValueError("The adapter did not load completely.")


def load_pipeline(base, checkpoint, device, dtype):
    tokenizer = AutoTokenizer.from_pretrained(base, subfolder="tokenizer")
    tokenizer.add_special_tokens({"additional_special_tokens": ["<cls>"]})
    encoder = T5EncoderModel.from_pretrained(base, subfolder="text_encoder")
    encoder.resize_token_embeddings(len(tokenizer))
    clip_tokenizer = CLIPTokenizer.from_pretrained(CLIP_ID)
    clip_encoder = CLIPTextModel.from_pretrained(CLIP_ID)
    model = CogVideoXTransformer3DModel.from_pretrained(
        base, subfolder="transformer", torch_dtype=dtype, customization=True, vae_add=True
    )
    attach_adapter(model, checkpoint)
    vae = AutoencoderKLCogVideoX.from_pretrained(base, subfolder="vae")
    vae.enable_slicing()
    vae.enable_tiling()
    for component in (model, encoder, clip_encoder, vae):
        component.requires_grad_(False).eval().to(device=device, dtype=dtype)
    return CustomCogVideoXPipeline(
        tokenizer=tokenizer,
        text_encoder=encoder,
        transformer=model,
        vae=vae,
        scheduler=CogVideoXDPMScheduler.from_pretrained(base, subfolder="scheduler"),
        clip_tokenizer=clip_tokenizer,
        clip_text_encoder=clip_encoder,
        customization=True,
        vae_add=True,
        pos_embed=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base-model", default="THUDM/CogVideoX-5b")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    set_seed(args.seed)
    device, dtype = torch.device("cuda"), torch.bfloat16
    pipe = load_pipeline(args.base_model, args.checkpoint, device, dtype)
    with Image.open(args.image) as image:
        image = ImageOps.pad(image.convert("RGB"), (720, 480), Image.Resampling.LANCZOS, color="white")
        pixels = torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1)
    with torch.no_grad():
        pixels = (pixels / 127.5 - 1)[None, :, None].to(device=device, dtype=dtype)
        latents = pipe.vae.encode(pixels).latent_dist.sample() * pipe.vae.config.scaling_factor
        prompt = args.prompt if args.prompt.startswith("<cls>") else "<cls> " + args.prompt
        video = pipe(
            prompt=prompt,
            ref_img_states=latents.transpose(1, 2).contiguous(),
            generator=torch.Generator(device=device).manual_seed(args.seed),
            num_inference_steps=args.steps,
            guidance_scale=6.0,
            height=480,
            width=720,
            num_frames=49,
            output_type="np",
            eval=True,
            t5_first=True,
            vae_add=True,
            pos_embed=True,
            non_shared_pos_embed=True,
            layernorm_fix=True,
        ).frames[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(video, str(args.output), fps=16)


if __name__ == "__main__":
    main()
