#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert OpenS2V Single-Domain_Eval.json to the Wan batch inference manifest format."
    )
    parser.add_argument("--input_json", required=True)
    parser.add_argument(
        "--input_image_folder",
        required=True,
        help="OpenS2V-Eval root containing the Images/ directory.",
    )
    parser.add_argument("--output_manifest", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=-1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_json = Path(args.input_json).expanduser().resolve()
    image_root = Path(args.input_image_folder).expanduser().resolve()
    output_manifest = Path(args.output_manifest).expanduser().resolve()

    with input_json.open("r", encoding="utf-8") as handle:
        eval_data: dict[str, dict[str, Any]] = json.load(handle)

    samples: list[dict[str, Any]] = []
    for video_id, raw in eval_data.items():
        if args.limit > 0 and len(samples) >= args.limit:
            break
        prompt = raw.get("prompt")
        image_paths = raw.get("img_paths") or []
        if not prompt or not image_paths:
            continue
        image_path = image_root / image_paths[0]
        if not image_path.exists():
            raise FileNotFoundError(f"Missing OpenS2V reference image for {video_id}: {image_path}")
        samples.append(
            {
                "video_id": video_id,
                "output_name": f"{video_id}.mp4",
                "subject": video_id,
                "class_key": video_id,
                "tag": "opens2v",
                "prompt": prompt,
                "image_path": str(image_path),
                "seed": args.seed,
                "class_label": raw.get("class_label", []),
                "source_img_paths": image_paths,
            }
        )

    if not samples:
        raise RuntimeError(f"No samples were loaded from {input_json}")

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "source_json": str(input_json),
                "input_image_folder": str(image_root),
                "sample_count": len(samples),
                "samples": samples,
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Wrote {len(samples)} OpenS2V Single-Domain samples to {output_manifest}")


if __name__ == "__main__":
    main()
