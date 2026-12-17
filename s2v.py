#!/usr/bin/env python3
"""Run either subject-to-video backend without importing the other model."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "backends"
REPO = "carpedkm/disentangled-subject-to-vid"
REVISION = "00e256be51a92613625a112240cf04b3968399a2"
ADAPTERS = {
    "cogvideox": (
        "cogvideox/checkpoint-4000/pytorch_lora_weights_transformer.safetensors",
        "5e5de6181f5f85b741dbfc9309f94ed690390d400f96c9d7337311e715969bed",
    ),
    "wan22": (
        "wan22/step-5200.safetensors",
        "1f74be25ab49f0ab220ee597241391ef443d30bab66a8f35c4a3cd1706de88aa",
    ),
}


def adapter(model, checkpoint, dry_run):
    filename, expected = ADAPTERS[model]
    if checkpoint:
        path = checkpoint.expanduser().resolve()
        if not dry_run and not path.is_file():
            raise FileNotFoundError(f"Expected an adapter file at {path}")
        return path
    if dry_run:
        return Path("checkpoints") / filename

    from huggingface_hub import hf_hub_download

    path = Path(hf_hub_download(REPO, filename, revision=REVISION, local_dir=ROOT / "checkpoints"))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Remove the incomplete file and retry.")
    return path.resolve()


def launch(command, dry_run, env=None):
    print(shlex.join(map(str, command)), flush=True)
    if not dry_run:
        subprocess.run(command, env=env, check=True)


def cog_base(value, dry_run):
    """Resolve a local path before switching into the backend's directory."""
    path = Path(value).expanduser()
    if path.is_dir():
        return str(path.resolve())
    if not dry_run and os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
        from huggingface_hub import snapshot_download

        return snapshot_download(value, local_files_only=True)
    return value


def infer(args):
    image = args.image.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.suffix.lower() != ".mp4":
        raise ValueError("--output must end in .mp4")
    if not args.prompt.strip() or args.steps < 1:
        raise ValueError("Provide a prompt and at least one sampling step.")
    if not args.dry_run:
        if not image.is_file():
            raise FileNotFoundError(image)
        if output.exists() and not args.overwrite:
            raise FileExistsError(f"{output} already exists. Use --overwrite to replace it.")
    ckpt = adapter(args.model, args.checkpoint, args.dry_run)
    backend = MODELS / args.model
    if args.model == "cogvideox":
        command = [
            sys.executable,
            backend / "infer.py",
            "--image",
            image,
            "--prompt",
            args.prompt,
            "--checkpoint",
            ckpt,
            "--seed",
            str(args.seed),
            "--steps",
            str(args.steps),
            "--output",
            output,
        ]
        command += ["--base-model", cog_base(args.base or "THUDM/CogVideoX-5b", args.dry_run)]
        launch(command, args.dry_run)
    else:
        sample = {
            "image_path": str(image),
            "prompt": args.prompt,
            "seed": args.seed,
            "output_name": output.name,
        }
        with tempfile.TemporaryDirectory() as scratch:
            manifest = Path(scratch) / "manifest.json"
            manifest.write_text(json.dumps([sample]))
            if args.dry_run:
                print(json.dumps(sample, ensure_ascii=False))
            command = [
                sys.executable,
                backend / "scripts/wan22_fast_batch120_inference.py",
                "--manifest_json",
                manifest,
                "--output_dir",
                output.parent,
                "--lora_path",
                ckpt,
                "--model_local_path",
                Path(args.base).expanduser().resolve() if args.base else ROOT / "models",
                "--gpus",
                "0",
                "--num_steps",
                str(args.steps),
                "--seed",
                str(args.seed),
                "--height",
                "704",
                "--width",
                "1280",
                "--num_frames",
                "81",
                "--fps",
                "16",
                "--phantom_cfg",
                "--image_cfg_scale",
                "2.5",
                "--text_cfg_scale",
                "5.0",
            ]
            if not args.base:
                command.append("--allow_download")
            if args.overwrite:
                command.append("--overwrite")
            launch(command, args.dry_run)
    if not args.dry_run and (not output.is_file() or output.stat().st_size == 0):
        raise RuntimeError(f"Backend did not write a video to {output}")


def train(args):
    inputs = {
        "IMAGE_ROOT": args.image_root,
        "OMINI_METADATA": args.image_metadata,
        "VIDEO_ROOT": args.video_root,
        "VIDEO_METADATA": args.video_metadata,
    }
    if args.model == "wan22" and args.video_embeddings:
        inputs["PEXELS_PROMPT_PATH"] = args.video_embeddings
    elif args.video_embeddings is not None:
        raise ValueError("--video-embeddings applies to wan22 only.")
    env = os.environ.copy()
    for key, value in inputs.items():
        path = value.expanduser().resolve()
        if not args.dry_run and not (path.is_file() if key.endswith("METADATA") else path.is_dir()):
            raise FileNotFoundError(f"Check {key} at {path}")
        env[key] = str(path)
    env["TRAIN_OUTPUT"] = str(args.output.expanduser().resolve())
    if args.model == "wan22":
        if not args.video_embeddings:
            env.pop("PEXELS_PROMPT_PATH", None)
        shell = MODELS / "wan22/scripts/train_wan22.sh"
        env["MODEL_LOCAL_PATH"] = str(
            Path(args.base).expanduser().resolve() if args.base else ROOT / "models"
        )
    else:
        shell = MODELS / "cogvideox/train.sh"
        env["COG_BASE_MODEL"] = cog_base(
            args.base or env.get("COG_BASE_MODEL") or "THUDM/CogVideoX-5b", args.dry_run
        )
    if args.dry_run:
        print(shlex.join(f"{k}={env[k]}" for k in [*inputs, "TRAIN_OUTPUT"]))
    extras = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    launch(["bash", shell, *extras], args.dry_run, env)


def demo(args):
    """Run a named project example using the normal inference path."""
    folder = ROOT / "examples"
    examples = json.loads((folder / "examples.json").read_text(encoding="utf-8"))
    if args.name not in examples:
        raise ValueError(f"Unknown example {args.name!r}. Choose from {', '.join(examples)}.")
    example = examples[args.name]
    args.model = example["model"]
    args.image = folder / example["image"]
    args.prompt = example["prompt"]
    if args.seed is None:
        args.seed = example["seed"]
    if args.output is None:
        args.output = ROOT / "outputs" / f"{args.name}.mp4"
    infer(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("demo", "infer", "train", "download"):
        sub = commands.add_parser(action)
        if action == "demo":
            sub.add_argument("name", help="Example name from examples/examples.json")
        else:
            sub.add_argument("--model", choices=ADAPTERS, required=True)
        sub.add_argument("--dry-run", action="store_true", help="Show the plan without downloads or GPU work")
        if action == "download":
            continue
        sub.add_argument("--base", help="CogVideoX model ID/path or populated Wan model cache root")
        sub.add_argument(
            "--output",
            required=action != "demo",
            type=Path,
            help="MP4 path for inference, run directory for training",
        )
        if action in ("infer", "demo"):
            if action == "infer":
                sub.add_argument("--image", required=True, type=Path)
                sub.add_argument("--prompt", required=True)
            sub.add_argument("--checkpoint", type=Path, help="Use a local LoRA safetensors file instead")
            sub.add_argument("--seed", type=int, default=42 if action == "infer" else None)
            sub.add_argument("--steps", type=int, default=50)
            sub.add_argument("--overwrite", action="store_true")
        else:
            for name in ("image-root", "image-metadata", "video-root", "video-metadata"):
                sub.add_argument("--" + name, required=True, type=Path)
            sub.add_argument(
                "--video-embeddings",
                type=Path,
                help="Optional Wan video T5 directory. By default, encode metadata captions.",
            )
            sub.add_argument("extra", nargs=argparse.REMAINDER, help="Backend training options after --")
    args = parser.parse_args(argv)
    try:
        if args.action == "download":
            print(adapter(args.model, None, args.dry_run))
        elif args.action == "demo":
            demo(args)
        elif args.action == "infer":
            infer(args)
        else:
            train(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.returncode) from exc


if __name__ == "__main__":
    main()
