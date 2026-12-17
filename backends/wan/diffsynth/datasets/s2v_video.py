"""
Subject-to-video dataset for video batches with external segment references.
"""
import concurrent.futures
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class CustomS2VVideoDataset(torch.utils.data.Dataset):
    """Load videos with subject reference images from the legacy S2V CSV format."""

    def __init__(
        self,
        base_path="./data/videos",
        metadata_path=None,
        num_frames=81,
        height=480,
        width=832,
        fps=16,
        repeat=1,
        args=None,
    ):
        self.args = args
        self.base_path = Path(
            getattr(args, "video_instance_root", None)
            or getattr(args, "video_base_path", None)
            or base_path
        )
        self.metadata_path = (
            getattr(args, "video_anno", None)
            or getattr(args, "dataset_metadata_path", None)
            or metadata_path
        )
        self.ref_root = getattr(args, "video_ref_root", None)
        self.ref_root = Path(self.ref_root) if self.ref_root else None
        self.num_frames, self.height, self.width, self.fps = num_frames, height, width, fps
        self.repeat = getattr(args, "dataset_repeat", repeat) if args else repeat
        self.video_timeout = getattr(args, "video_decode_timeout", 0)
        self.image_timeout = getattr(args, "image_decode_timeout", 0)
        self.caption_column = getattr(args, "s2v_caption_column", "personalized_caption_raw")
        self.prompt_prefix = getattr(args, "s2v_prompt_prefix", "<cls> ")
        self.legacy_unique_videoid = getattr(args, "s2v_legacy_unique_videoid", False)
        self.subset_count = getattr(args, "subset_count", -1)
        self.video_extensions = self._parse_extensions(getattr(args, "video_file_extensions", None))

        if not self.metadata_path or not os.path.exists(self.metadata_path):
            raise ValueError(f"S2V annotation file not found at {self.metadata_path}")
        if self.ref_root is None:
            raise ValueError("--video_ref_root must be provided when --s2v is enabled")

        self.samples = self._load_samples()
        if self.subset_count is not None and self.subset_count > 0:
            self.samples = self.samples[: self.subset_count]
        if self.repeat and self.repeat > 1:
            self.samples = self.samples * self.repeat
        if not self.samples:
            raise ValueError(f"No S2V samples found in {self.metadata_path}")

        print(
            f"[INFO] Loaded S2V video dataset with {len(self.samples)} samples "
            f"from {self.metadata_path}"
        )

    def _parse_extensions(self, value):
        if value is None:
            exts = [".mp4", ".mov", ".mkv", ".webm", ".avi"]
        elif isinstance(value, str):
            exts = [ext.strip() for ext in value.split(",") if ext.strip()]
        else:
            exts = list(value)
        return tuple(ext if ext.startswith(".") else f".{ext}" for ext in exts)

    def _load_samples(self):
        suffix = Path(self.metadata_path).suffix.lower()
        if suffix == ".csv":
            return self._load_csv_samples()
        if suffix == ".json":
            return self._load_json_samples()
        raise ValueError(f"Unsupported S2V annotation format: {self.metadata_path}")

    def _caption_from_row(self, row):
        caption_columns = [
            self.caption_column,
            "personalized_caption_raw",
            "personalized_caption",
            "caption",
            "text",
            "prompt",
        ]
        for column in caption_columns:
            caption = row.get(column)
            if caption:
                return caption.strip()
        return ""

    def _load_csv_samples(self):
        samples = []
        by_video_id = {}
        with open(self.metadata_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row_id, row in enumerate(reader):
                video_id = row.get("videoid") or row.get("video_id") or row.get("video")
                ref_path = (
                    row.get("segment_path")
                    or row.get("instance_ref_image")
                    or row.get("ref_path")
                    or row.get("reference_image")
                )
                caption = self._caption_from_row(row)
                if not video_id or not ref_path or not caption:
                    continue
                object_index = row.get("object_index")
                sample = {
                    "sample_key": f"{video_id}#obj{object_index}" if object_index else f"{video_id}#row{row_id}",
                    "video_id": video_id.strip(),
                    "ref_path": ref_path.strip(),
                    "prompt": f"{self.prompt_prefix}{caption}",
                }
                if self.legacy_unique_videoid:
                    by_video_id[sample["video_id"]] = sample
                else:
                    samples.append(sample)
        return list(by_video_id.values()) if self.legacy_unique_videoid else samples

    def _load_json_samples(self):
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("JSON S2V annotations must be a dict keyed by video id")

        samples = []
        for video_id, item in data.items():
            if not isinstance(item, dict):
                continue
            ref_path = (
                item.get("segment_path")
                or item.get("instance_ref_image")
                or item.get("ref_path")
                or item.get("reference_image")
            )
            caption = self._caption_from_row(item)
            if not ref_path or not caption:
                continue
            samples.append(
                {
                    "sample_key": str(video_id),
                    "video_id": str(video_id),
                    "ref_path": str(ref_path),
                    "prompt": f"{self.prompt_prefix}{caption}",
                }
            )
        return samples

    def _resolve_video_path(self, video_id):
        raw_path = Path(video_id)
        bases = [raw_path] if raw_path.is_absolute() else [self.base_path / raw_path]
        candidates = []
        for base in bases:
            if base.suffix:
                candidates.append(base)
            else:
                candidates.append(base)
                for ext in self.video_extensions:
                    candidates.append(base.with_suffix(ext))
                    candidates.append(Path(str(base) + ext))
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Unable to resolve video id {video_id}. Tried: {candidates[:8]}")

    def _resolve_ref_path(self, ref_path):
        path = Path(ref_path)
        if not path.is_absolute():
            path = self.ref_root / path
        if not path.exists():
            raise FileNotFoundError(f"Unable to resolve S2V reference image {path}")
        return path

    def _resize_center_crop_video(self, frames):
        # frames: [T, H, W, C] uint8 from decord.
        _, source_h, source_w, _ = frames.shape
        scale = max(self.height / source_h, self.width / source_w)
        new_h = int(round(source_h * scale))
        new_w = int(round(source_w * scale))
        top = max(0, (new_h - self.height) // 2)
        left = max(0, (new_w - self.width) // 2)

        resized = []
        for frame in frames:
            frame = frame.permute(2, 0, 1).unsqueeze(0).float()
            frame = F.interpolate(frame, size=(new_h, new_w), mode="bilinear", align_corners=False)
            frame = frame[:, :, top : top + self.height, left : left + self.width]
            resized.append(frame.squeeze(0))
        return torch.stack(resized, dim=0)

    def _resize_center_crop_image(self, image):
        resample = getattr(Image, "Resampling", Image).BILINEAR
        source_w, source_h = image.size
        scale = max(self.width / source_w, self.height / source_h)
        new_w = int(round(source_w * scale))
        new_h = int(round(source_h * scale))
        image = image.resize((new_w, new_h), resample=resample)
        left = max(0, (new_w - self.width) // 2)
        top = max(0, (new_h - self.height) // 2)
        return image.crop((left, top, left + self.width, top + self.height))

    def process_video(self, video_path):
        def _decode():
            import decord
            decord.bridge.set_bridge("torch")
            vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
            total_frames = len(vr)
            if total_frames == 0:
                raise RuntimeError(f"Video {video_path} contains no frames")
            original_fps = vr.get_avg_fps()
            if not math.isfinite(original_fps) or original_fps <= 0:
                original_fps = self.fps
            frame_interval = max(1, original_fps / self.fps)
            indices = np.arange(0, total_frames, frame_interval)
            indices = np.round(indices).astype(int)
            indices = np.clip(indices, 0, total_frames - 1)
            if len(indices) > self.num_frames:
                indices = indices[: self.num_frames]
            if len(indices) == 0:
                indices = np.array([0], dtype=int)
            return vr.get_batch(indices)

        if self.video_timeout and self.video_timeout > 0:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_decode)
                frames = future.result(timeout=self.video_timeout)
        else:
            frames = _decode()

        if hasattr(frames, "asnumpy"):
            frames = torch.from_numpy(frames.asnumpy())
        elif isinstance(frames, np.ndarray):
            frames = torch.from_numpy(frames)
        elif not torch.is_tensor(frames):
            raise TypeError(f"Unsupported decord frame type: {type(frames)}")

        if frames.ndim == 3:
            frames = frames.unsqueeze(-1)
        if frames.shape[-1] == 1:
            frames = frames.repeat(1, 1, 1, 3)

        frames = self._resize_center_crop_video(frames)
        if frames.shape[0] < self.num_frames:
            pad_size = self.num_frames - frames.shape[0]
            frames = torch.cat([frames, frames[-1:].repeat(pad_size, 1, 1, 1)], dim=0)
        elif frames.shape[0] > self.num_frames:
            frames = frames[: self.num_frames]
        return frames.float() / 255.0 * 2.0 - 1.0

    def _load_reference_image(self, ref_path):
        def _load():
            with Image.open(ref_path) as image:
                return self._resize_center_crop_image(image.convert("RGB"))

        if self.image_timeout and self.image_timeout > 0:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_load)
                return future.result(timeout=self.image_timeout)
        return _load()

    def __getitem__(self, data_id):
        index = data_id % len(self.samples)
        for _ in range(len(self.samples)):
            sample = self.samples[index]
            try:
                video_path = self._resolve_video_path(sample["video_id"])
                ref_path = self._resolve_ref_path(sample["ref_path"])
                return {
                    "reference_image": self._load_reference_image(ref_path),
                    "video": self.process_video(video_path),
                    "prompt": sample["prompt"],
                }
            except Exception as e:
                print(f"[S2V] Error loading sample {sample.get('sample_key')}: {e}")
                index = (index + 1) % len(self.samples)
        raise RuntimeError("Unable to load any S2V sample after scanning the dataset")

    def __len__(self):
        return len(self.samples)
