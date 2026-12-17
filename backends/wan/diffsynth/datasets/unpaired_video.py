
"""
Unpaired video dataset for video frame training.
"""
import csv
import concurrent.futures
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms.functional as TF


class CustomUnpairedVideoDataset(torch.utils.data.Dataset):
    """Dataset for loading unpaired video frames with reference images and prompts."""

    def __init__(self, base_path="./data/videos",
                 metadata_path="./data/second_stage_video_filtered_data_dict_sampled_4k.json",
                 num_frames=81, height=480, width=832, fps=16,
                 image_file_extension=("png",),
                 video_file_extension=("mp4", "avi", "mov", "wmv", "mkv", "flv", "webm"),
                 repeat=1, args=None):
        # Set paths from args or defaults
        args_video_base = getattr(args, "video_base_path", None) if args is not None else None
        self.base_path = (
            getattr(args, "video_instance_root", None)
            or args_video_base
            or base_path
        )
        self.prompt_path = args.pexels_prompt_path if args is not None else None
        self.s2v = bool(getattr(args, "s2v", False))
        self.metadata_path = (
            (getattr(args, "video_anno", None) if self.s2v else None)
            or (args.dataset_metadata_path if args and hasattr(args, 'dataset_metadata_path') else metadata_path)
        )
        target_fps = getattr(args, "video_decode_fps", fps) if args is not None else fps
        self.num_frames, self.height, self.width, self.fps = num_frames, height, width, target_fps
        self.repeat = args.dataset_repeat if args and hasattr(args, 'dataset_repeat') else repeat
        extension_arg = getattr(args, "video_file_extensions", video_file_extension) if args is not None else video_file_extension
        self.video_file_extension = self._normalize_extensions(extension_arg)
        self.video_instance_root = (
            getattr(args, "video_instance_root", None)
            or getattr(args, "video_base_path", None)
            or self.base_path
        )
        self.video_ref_root = getattr(args, "video_ref_root", None) if args is not None else None
        self.s2v_caption_column = getattr(args, "s2v_caption_column", "personalized_caption_raw")
        self.s2v_prompt_prefix = getattr(args, "s2v_prompt_prefix", "<cls> ")
        self.video_count = getattr(args, "video_count", -1)
        self.video_timeout = getattr(args, "video_decode_timeout", 0) if args is not None else 0

        # Load metadata
        if not self.metadata_path or not os.path.exists(self.metadata_path):
            raise ValueError(f"Metadata file not found at {self.metadata_path}")
        if self.s2v:
            if not getattr(args, "t5_embed_on_the_fly", False):
                raise ValueError("S2V video training uses CSV prompt strings; pass --t5_embed_on_the_fly.")
            if not self.video_ref_root:
                raise ValueError("--video_ref_root must be provided when --s2v is set.")
            self.metadata = None
            self.samples = self._load_s2v_samples(self.metadata_path)
            self.video_ids = list(range(len(self.samples)))
            print(f"[INFO] Loaded S2V video metadata from {self.metadata_path}: {len(self.samples)} samples")
        else:
            with open(self.metadata_path, "r") as f:
                self.metadata = json.load(f)
            self.samples = None
            self.video_ids = list(self.metadata.keys())

        if self.repeat > 1:
            self.video_ids = self.video_ids * self.repeat
        self.id_mapper = {i: vid for i, vid in enumerate(self.video_ids)}
        self.video_stem = self.base_path

        self.pad_last = False

    def process_video(self, video_path):
        """Extract and preprocess frames from video file. Returns [num_frames, C, H, W] tensor."""
        try:
            def _decode():
                import decord
                decord.bridge.set_bridge('torch')
                vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
                total_frames = len(vr)
                if total_frames == 0:
                    raise RuntimeError(f"Video {video_path} contains no frames")
                original_fps = vr.get_avg_fps()
                # print('[PROCESS VIDEO] Original FPS:', original_fps, 'Total Frames:', total_frames)
                frame_interval = max(1, original_fps / self.fps)
                indices = np.arange(0, total_frames, frame_interval)
                indices_rounded = np.round(indices).astype(int)
                indices_clip = np.clip(indices_rounded, 0, total_frames - 1)
                if len(indices_clip) == 0:
                    indices_clip = np.arange(0, total_frames, dtype=int)
                if len(indices_clip) > self.num_frames:
                    indices_clip = indices_clip[:self.num_frames]
                frames = vr.get_batch(indices_clip)
                # print('[PROCESS VIDEO] Load complete - Sampled Frames:', len(indices_clip))
                return frames, original_fps, total_frames

            if self.video_timeout and self.video_timeout > 0:
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                future = executor.submit(_decode)
                try:
                    frames, original_fps, total_frames = future.result(timeout=self.video_timeout)
                except concurrent.futures.TimeoutError:
                    future.cancel()
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise TimeoutError(f"Video decode {video_path} exceeded {self.video_timeout}s")
                else:
                    executor.shutdown(wait=True)
            else:
                frames, original_fps, total_frames = _decode()

            frames = self._to_tchw(frames)
            frames = self._resize_center_crop_frames(frames)

            # Normalize to [-1, 1] and reorder dimensions
            frames = frames.float() / 255.0 * 2.0 - 1.0

            # Pad or truncate to exact num_frames
            if frames.shape[0] < self.num_frames:
                self.pad_last = True
                pad_size = self.num_frames - frames.shape[0]
                last_frame = frames[-1:].repeat(pad_size, 1, 1, 1)
                frames = torch.cat([frames, last_frame], dim=0)
            elif frames.shape[0] > self.num_frames:
                self.pad_last = False
                frames = frames[:self.num_frames]

            # print('[PROCESS VIDEO] Process complete - Processed Frames Shape:', frames.shape)
            return frames
        except TimeoutError as e:
            print(f"[VID][TIMEOUT] {e}")
            raise
        except Exception as e:
            raise RuntimeError(f"Error processing video {video_path}: {e}")

    def __getitem__(self, data_id):
        """Get a single data item: reference image, video, and prompt."""
        last_error = None
        for attempt in range(len(self.video_ids)):
            current_id = (data_id + attempt) % len(self.video_ids)
            try:
                if self.s2v:
                    return self._get_s2v_item(current_id)
                return self._get_legacy_item(current_id)
            except Exception as e:
                last_error = e
                print(f"[VID] Error loading data for id {current_id}: {e}")
        raise RuntimeError(f"Failed to load any video after {len(self.video_ids)} attempts") from last_error

    def __len__(self):
        return len(self.video_ids)

    def _get_legacy_item(self, data_id):
        video_id = self.id_mapper[data_id % len(self.video_ids)]
        video_filename = self.metadata[video_id].get('filename', f"{video_id}.mp4")
        video_path = os.path.join(self.video_stem, video_filename)

        if not os.path.exists(video_path) or not video_path.endswith(self.video_file_extension):
            raise FileNotFoundError(f"Video file {video_path} not found or unsupported format")

        video_processed = self.process_video(video_path)
        frame_idx = np.random.randint(0, video_processed.shape[0])
        reference_image = TF.to_pil_image((video_processed[frame_idx] + 1) / 2.0)
        if self.prompt_path:
            prompt_path = os.path.join(self.prompt_path, f"{video_id.split('/')[-1]}.pt")
            prompt = torch.load(prompt_path, map_location="cpu", weights_only=True)
            if prompt["prompt_emb"].shape != (1, 512, 4096):
                raise ValueError(f"Expected prompt_emb shape (1, 512, 4096) for {video_id}")
        else:
            prompt = self.metadata[video_id].get("text")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"Missing video caption for {video_id}")

        assert reference_image is not None and video_processed is not None, f"Cannot load data for id {video_id}"
        assert prompt is not None, f"Cannot load prompt for id {video_id}"
        assert isinstance(reference_image, Image.Image), f"Reference image type error for id {video_id}"
        assert isinstance(video_processed, torch.Tensor), f"Video type error for id {video_id}"
        return {
            'reference_image': reference_image,
            'video': video_processed,
            'prompt': prompt,
        }

    def _load_s2v_samples(self, metadata_path):
        samples = []
        with open(metadata_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError(f"S2V annotation file has no CSV header: {metadata_path}")
            required_columns = {"videoid", "segment_path"}
            missing = required_columns - set(reader.fieldnames)
            if missing:
                raise ValueError(f"S2V annotation file missing required columns: {sorted(missing)}")
            if self.s2v_caption_column not in reader.fieldnames:
                raise ValueError(
                    f"S2V caption column '{self.s2v_caption_column}' not found. "
                    f"Available columns: {reader.fieldnames}"
                )

            for row in reader:
                caption = (row.get(self.s2v_caption_column) or "").strip()
                video_id = (row.get("videoid") or "").strip()
                segment_path = (row.get("segment_path") or "").strip()
                if not video_id or not segment_path or not caption:
                    continue
                samples.append(
                    {
                        "videoid": video_id,
                        "segment_path": segment_path,
                        "caption": caption,
                        "object_index": row.get("object_index"),
                    }
                )
                if self.video_count > -1 and len(samples) >= self.video_count:
                    break

        if not samples:
            raise ValueError(f"No valid S2V samples found in {metadata_path}")
        return samples

    @staticmethod
    def _normalize_extensions(extensions):
        if isinstance(extensions, str):
            ext_list = [ext.strip() for ext in extensions.split(",") if ext.strip()]
        else:
            ext_list = list(extensions)
        return tuple(ext if ext.startswith(".") else f".{ext}" for ext in ext_list)

    def _resolve_video_path(self, video_id):
        base = Path(self.video_instance_root) / video_id
        candidates = [base] if base.suffix else [base]
        if not base.suffix:
            for ext in self.video_file_extension:
                candidates.append(base.with_suffix(ext))
                candidates.append(Path(str(base) + ext))
        for candidate in candidates:
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Unable to find video file for {video_id}. Tried: {candidates}")

    def _to_tchw(self, frames):
        if hasattr(frames, "asnumpy"):
            frames = torch.from_numpy(frames.asnumpy())
        elif isinstance(frames, np.ndarray):
            frames = torch.from_numpy(frames)
        elif not torch.is_tensor(frames):
            raise TypeError(f"Unsupported decoded frame type: {type(frames)}")

        if frames.dim() == 3:
            frames = frames.unsqueeze(-1)
        if frames.shape[-1] in (1, 3, 4):
            frames = frames[..., :3].permute(0, 3, 1, 2).contiguous()
        elif frames.shape[1] in (1, 3, 4):
            frames = frames[:, :3].contiguous()
        else:
            raise ValueError(f"Unsupported decoded frame shape: {tuple(frames.shape)}")
        if frames.shape[1] == 1:
            frames = frames.repeat(1, 3, 1, 1)
        return frames.float()

    def _resize_center_crop_frames(self, frames):
        if self.height is None or self.width is None:
            return frames
        _, _, height, width = frames.shape
        scale = max(self.height / height, self.width / width)
        new_height = int(round(height * scale))
        new_width = int(round(width * scale))
        frames = F.interpolate(frames, size=(new_height, new_width), mode="bilinear", align_corners=False)
        top = max(0, (new_height - self.height) // 2)
        left = max(0, (new_width - self.width) // 2)
        return frames[:, :, top:top + self.height, left:left + self.width]

    def _pil_resize_center_crop(self, image):
        if self.height is None or self.width is None:
            return image
        width, height = image.size
        scale = max(self.width / width, self.height / height)
        new_width = int(round(width * scale))
        new_height = int(round(height * scale))
        resample = getattr(Image, "Resampling", Image).BILINEAR
        image = image.resize((new_width, new_height), resample=resample)
        left = max(0, (new_width - self.width) // 2)
        top = max(0, (new_height - self.height) // 2)
        return image.crop((left, top, left + self.width, top + self.height))

    def _get_s2v_item(self, data_id):
        sample_index = self.id_mapper[data_id % len(self.video_ids)]
        sample = self.samples[sample_index]
        video_path = self._resolve_video_path(sample["videoid"])
        ref_path = Path(self.video_ref_root) / sample["segment_path"]
        if not ref_path.exists():
            raise FileNotFoundError(f"S2V reference image not found: {ref_path}")

        video_processed = self.process_video(video_path)
        reference_image = Image.open(ref_path).convert("RGB")
        reference_image = self._pil_resize_center_crop(reference_image)
        prompt = f"{self.s2v_prompt_prefix}{sample['caption']}"

        return {
            "reference_image": reference_image,
            "video": video_processed,
            "prompt": prompt,
        }
