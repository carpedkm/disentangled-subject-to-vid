import json
import logging
import os
import random
import signal
import threading
from pathlib import Path
from typing import Optional, Sequence
import math
import multiprocessing as mp

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

try:
    import decord

    DECORDER_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    decord = None
    DECORDER_AVAILABLE = False

DEBUG_IMAGE_COUNTER = mp.Value("i", 0)
DEBUG_IMAGE_LOCK = mp.Lock()
LOGGER = logging.getLogger(__name__)


class _DecodeTimeout:
    def __init__(self, seconds: int, label: str) -> None:
        self.seconds = int(seconds) if seconds else 0
        self.label = label
        self._armed = False
        self._old_handler = None
        self._old_timer = None

    def _handle_timeout(self, signum, frame) -> None:
        raise TimeoutError(f"{self.label} decode timed out after {self.seconds}s")

    def __enter__(self) -> "_DecodeTimeout":
        if self.seconds <= 0:
            return self
        if threading.current_thread() is not threading.main_thread():
            return self
        if not hasattr(signal, "setitimer"):
            return self
        self._old_handler = signal.getsignal(signal.SIGALRM)
        try:
            self._old_timer = signal.getitimer(signal.ITIMER_REAL)
        except Exception:
            self._old_timer = None
        signal.signal(signal.SIGALRM, self._handle_timeout)
        signal.setitimer(signal.ITIMER_REAL, self.seconds)
        self._armed = True
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._armed:
            return False
        signal.setitimer(signal.ITIMER_REAL, 0)
        if self._old_handler is not None:
            signal.signal(signal.SIGALRM, self._old_handler)
        if self._old_timer and self._old_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, self._old_timer[0], self._old_timer[1])
        return False


class VideoDataset(Dataset):
    def __init__(
        self,
        video_instance_root: Optional[str] = None,
        video_anno: Optional[str] = None,
        video_ref_root: Optional[str] = None,
        height: int = 480,
        width: int = 720,
        fps: int = 8,
        max_num_frames: int = 49,
        id_token: Optional[str] = None,
        seen_validation: bool = False,
        joint_train: bool = False,
        image_dataset_len: int = 0,
        video_count: int = -1,
        decode_video_on_the_fly: bool = False,
        video_base_path: Optional[str] = None,
        video_file_extensions: Optional[Sequence[str]] = None,
        target_decode_fps: float = 16.0,
        video_decode_timeout: int = 0,
    ) -> None:
        if decode_video_on_the_fly or "multi" in (video_ref_root or ""):
            self.ref_random = True
        else:
            self.ref_random = False

        self.seen_validation = seen_validation
        self.id_token = id_token or ""
        self.joint_train = joint_train
        self.image_dataset_len = image_dataset_len
        self.video_count = video_count
        self.height = height
        self.width = width
        self.fps = fps
        super().__init__()
        with open(video_anno, "r") as f:
            self.video_dict = json.load(f)
        id_mapper = {}
        self.original_id_map = {}
        if self.video_count != -1:
            # random select video key
            video_keys = list(self.video_dict.keys())
            # random select amount of self.video_count
            selected_keys = random.sample(video_keys, self.video_count)
        else:
            selected_keys = list(self.video_dict.keys())

        for original_id in selected_keys:
            id_splitted = original_id.split("/")[-1]
            id_mapper[id_splitted] = self.video_dict[original_id]
            self.original_id_map[id_splitted] = original_id

        self.video_keys = list(id_mapper.keys())
        self.video_path_dict = {}
        if video_instance_root:
            for id_ in self.video_keys:
                self.video_path_dict[id_] = os.path.join(video_instance_root, id_ + "_vae_latents.npy")
        if not self.ref_random:
            self.video_ref_path_dict = {}
            if video_ref_root:
                for id_ in self.video_keys:
                    self.video_ref_path_dict[id_] = os.path.join(video_ref_root, id_ + "_vae_latents.npy")
        else:  # if random reference image is true and as we do this dynamically
            self.video_ref_path_dict = {}
            if video_ref_root:
                for id_ in self.video_keys:
                    self.video_ref_path_dict[id_] = [
                        os.path.join(video_ref_root, id_ + f"_fr{cnt_f}_vae_latents.npy")
                        for cnt_f in list(range(0, 46, 9))
                    ]
        self.prompt_dict = {}
        for id_ in list(id_mapper.keys()):
            self.prompt_dict[id_] = self.id_token + id_mapper[id_]["text"]

        self.prefix = "<cls> "

        self.val_instance_prompt_dict = {
            "oranges_omini": "A close up view. A bowl of oranges are placed on a wooden table. The background is a dark room, the TV is on, and the screen is showing a cooking show. ",
            "clock_omini": "In a Bauhaus style room, the clock is placed on a shiny glass table, with a vase of flowers next to it. In the afternoon sun, the shadows of the blinds are cast on the wall.",
            "rc_car_omini": "A film style shot. On the moon, toy car goes across the moon surface. The background is that Earth looms large in the foreground.",
            "shirt_omini": "On the beach, a lady sits under a beach umbrella. She's wearing hawaiian shirt and has a big smile on her face, with her surfboard hehind her. The sun is setting in the background. The sky is a beautiful shade of orange and purple.",
            "cat": "cat is rollerblading in the park",
            "dog": "dog is flying in the sky",
            "red_toy": "red toy is dancing in the room",
            "dog_toy": "dog toy is walking around the grass",
        }

        if self.seen_validation is True:
            self.val_instance_prompt_dict = {}
            path_for_seen_meta = "../seen_samples/omini_meta/"
            for file in os.listdir(path_for_seen_meta):
                with open(os.path.join(path_for_seen_meta, file), "r") as f:
                    meta_seen = json.load(f)
                id_ = "right_" + file.split("_")[1].split(".")[0]
                # id_  = file.split('.')[0]
                tmp_desc = meta_seen["description_0"]
                self.val_instance_prompt_dict[id_] = tmp_desc

        self.val_instance_prompt_dict = {k: self.prefix + v for k, v in self.val_instance_prompt_dict.items()}
        self.max_num_frames = max_num_frames
        self.decode_on_the_fly = decode_video_on_the_fly
        self.target_decode_fps = target_decode_fps
        self.video_decode_timeout = video_decode_timeout
        self.video_base_path = Path(video_base_path) if video_base_path else None
        if isinstance(video_file_extensions, str):
            ext_list = [ext.strip() for ext in video_file_extensions.split(",") if ext.strip()]
        elif video_file_extensions is None:
            ext_list = [".mp4", ".mkv", ".mov", ".webm", ".avi"]
        else:
            ext_list = list(video_file_extensions)
        self.video_extensions = tuple(ext if ext.startswith(".") else f".{ext}" for ext in ext_list)
        if self.decode_on_the_fly:
            if not DECORDER_AVAILABLE:
                raise ImportError(
                    "decode_video_on_the_fly requires the decord package. Install it with `pip install decord`."
                )
            if self.video_base_path is None:
                raise ValueError("--video_base_path must be provided when --decode_video_on_the_fly is set.")
            self.decord_bridge = self._select_decord_bridge()

    def __len__(self):
        return len(self.video_keys)

    def __getitem__(self, index):
        if self.joint_train is True:
            index = index - self.image_dataset_len
        for attempt in range(len(self.video_keys)):
            try:
                id_key = self.video_keys[index % len(self.video_keys)]
                prompt_loaded = self.prompt_dict[id_key]

                if self.decode_on_the_fly:
                    video_tensor, pixel_frames = self._load_video_from_source(id_key)
                    np_loaded = video_tensor
                    ref_loaded = self._sample_reference_from_frames(id_key, pixel_frames)
                else:
                    video_path_to_load = self.video_path_dict[id_key]
                    np_loaded = torch.from_numpy(np.load(video_path_to_load))
                    if self.ref_random:
                        rand_idx = random.randint(0, 6)
                        print("RANDOM IDX for reference image:", rand_idx)
                        ref_loaded = torch.from_numpy(np.load(self.video_ref_path_dict[id_key][rand_idx]))
                    else:
                        ref_loaded = torch.from_numpy(np.load(self.video_ref_path_dict[id_key]))
                needs_vae = self.decode_on_the_fly
                return {
                    "instance_prompt": prompt_loaded,
                    "instance_ref_image": ref_loaded,  # returns 3, 480, 720 if  on the fly
                    "instance_video": np_loaded,
                    "batch_type": "video",
                    "needs_vae": needs_vae,
                }
            except Exception as e:
                if attempt + 1 == len(self.video_keys):
                    raise RuntimeError("No video could be decoded. Check video_root and metadata.") from e
                LOGGER.warning("Error loading video %s: %s", id_key, e)
                index = (index + 1) % len(self.video_keys)

    def _resolve_video_path(self, slug: str) -> Path:
        original_id = self.original_id_map.get(slug, slug)
        base = self.video_base_path / original_id
        candidates = []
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
        raise FileNotFoundError(f"Unable to find video file for {original_id}. Tried: {candidates}")

    def _load_video_from_source(self, slug: str):
        video_path = self._resolve_video_path(slug)
        try:
            with _DecodeTimeout(self.video_decode_timeout, f"Video {video_path}"):
                vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
                total_frames = len(vr)
                if total_frames == 0:
                    raise RuntimeError(f"Video {video_path} contains no frames.")
                original_meta = self.video_dict.get(self.original_id_map.get(slug, slug), {})
                try:
                    original_fps = float(original_meta.get("fps", 0))
                except (TypeError, ValueError):
                    original_fps = 0
                if not math.isfinite(original_fps) or original_fps <= 0:
                    original_fps = vr.get_avg_fps()
                if not math.isfinite(original_fps) or original_fps <= 0:
                    original_fps = self.target_decode_fps
                frame_interval = max(1, int(round(original_fps / self.target_decode_fps)))
                indices = np.arange(0, total_frames, frame_interval, dtype=int)
                if len(indices) == 0:
                    indices = np.arange(0, total_frames, dtype=int)
                if len(indices) > self.max_num_frames:
                    indices = indices[: self.max_num_frames]
                frames = vr.get_batch(indices)
                if hasattr(frames, "asnumpy"):
                    frames = frames.asnumpy()
                elif torch.is_tensor(frames):
                    frames = frames.detach().cpu().numpy()
                elif isinstance(frames, np.ndarray):
                    pass
                else:  # pragma: no cover - unexpected decord bridge type
                    raise TypeError(
                        f"Unsupported decord bridge output type {type(frames)} for bridge '{self.decord_bridge}'."
                    )
                if frames.ndim == 3:
                    frames = np.expand_dims(frames, axis=-1)
                if frames.shape[-1] == 1:
                    frames = np.repeat(frames, 3, axis=-1)
        except Exception as exc:
            raise RuntimeError(f"Failed to decode {video_path}: {exc}") from exc

        frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        frames_resized = F.interpolate(
            frames_tensor, size=(self.height, self.width), mode="bilinear", align_corners=False
        )

        num_frames = frames_resized.shape[0]
        if num_frames < self.max_num_frames:
            pad_size = self.max_num_frames - num_frames
            pad_frame = frames_resized[-1:].repeat(pad_size, 1, 1, 1)
            frames_resized = torch.cat([frames_resized, pad_frame], dim=0)
        elif num_frames > self.max_num_frames:
            frames_resized = frames_resized[: self.max_num_frames]

        pixel_frames = frames_resized.clone()
        normalized = (frames_resized / 255.0) * 2.0 - 1.0
        video_tensor = normalized.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
        return video_tensor, pixel_frames

    def _sample_reference_from_frames(self, slug: str, frames: torch.Tensor) -> torch.Tensor:
        frame_idx = random.randint(0, frames.shape[0] - 1) if self.ref_random else frames.shape[0] // 2
        ref_frame = frames[frame_idx].clone()
        return ref_frame

    def _select_decord_bridge(self) -> str:
        """Choose a decord bridge that exists in the current install, preferring numpy semantics."""
        bridge_candidates = ("numpy", "torch", "native")
        last_error = None
        for candidate in bridge_candidates:
            try:
                decord.bridge.set_bridge(candidate)
                if candidate != bridge_candidates[0]:
                    LOGGER.warning(
                        "decord bridge 'numpy' unavailable; using '%s' instead. "
                        "This should not impact training outputs.",
                        candidate,
                    )
                return candidate
            except AssertionError as err:
                last_error = err

        available = tuple(getattr(decord.bridge, "_BRIDGE_TYPES", {}).keys())
        raise AssertionError(
            f"None of the requested decord bridges {bridge_candidates} are supported by this decord install. "
            f"Available bridges: {available}"
        ) from last_error


class S2VVideoDataset(Dataset):
    def __init__(
        self,
        video_instance_root: Optional[str] = None,
        video_anno: Optional[str] = None,
        video_ref_root: Optional[str] = None,
        height: int = 480,
        width: int = 720,
        fps: int = 8,
        max_num_frames: int = 49,
        image_dataset_len: int = 0,
        video_count: int = -1,
        decode_video_on_the_fly: bool = False,
        video_base_path: Optional[str] = None,
        video_file_extensions: Optional[Sequence[str]] = None,
        target_decode_fps: float = 16.0,
        video_decode_timeout: int = 0,
    ) -> None:

        # self.seen_validation = seen_validation
        # self.id_token = id_token or ""
        # self.joint_train = joint_train
        self.image_dataset_len = image_dataset_len
        self.video_count = video_count
        self.height = height
        self.width = width
        self.fps = fps
        self.video_ref_root = video_ref_root
        super().__init__()
        # with open(video_anno, 'r') as f:
        #     # load csv file video_anno
        #     self.video_dict = {}
        #     for line in f:
        #         line_split = line.strip().split(',')
        #         video_id = line_split[0]
        #         ref_path = line_split[-2]
        #         caption = line_split[-1]
        #         needs_vae = False
        #         self.video_dict[video_id] = {
        #             "text": caption,
        #             "instance_ref_image": ref_path,
        #             "instance_video": video_id,
        #             "batch_type": "video",
        #             "needs_vae": needs_vae,
        #         }
        import csv

        self.video_dict = {}

        with open(video_anno, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)  # 헤더 기반
            for row in reader:
                video_id = row["videoid"]
                obj_idx = int(row["object_index"])
                ref_path = row["segment_path"]

                # 둘 중 원하는 캡션 컬럼 선택
                caption = row["personalized_caption_raw"]  # 또는 row["personalized_caption"]

                item = {
                    "text": caption,
                    "instance_ref_image": ref_path,
                    "instance_video": video_id,
                    "object_index": obj_idx,
                    "batch_type": "video",
                    "needs_vae": False,
                }

                self.video_dict[video_id] = item

        id_mapper = {}
        self.original_id_map = {}

        if self.video_count != -1:
            # random select video key
            video_keys = list(self.video_dict.keys())
            # random select amount of self.video_count
            selected_keys = random.sample(video_keys, self.video_count)
        else:
            selected_keys = list(self.video_dict.keys())

        for original_id in selected_keys:
            id_splitted = int(original_id.split("/")[-1])
            id_mapper[id_splitted] = self.video_dict[original_id]
            self.original_id_map[id_splitted] = original_id

        self.id_token = "<cls> "

        self.video_keys = list(id_mapper.keys())
        self.video_path_dict = {}

        self.prompt_dict = {}
        for id_ in list(id_mapper.keys()):
            self.prompt_dict[id_] = self.id_token + id_mapper[int(id_)]["text"]

        self.ref_image_dict = {}
        for id_ in list(id_mapper.keys()):
            self.ref_image_dict[id_] = os.path.join(self.video_ref_root, id_mapper[id_]["instance_ref_image"])
        self.joint_train = True
        self.prefix = "<cls> "
        self.max_num_frames = max_num_frames
        self.decode_on_the_fly = decode_video_on_the_fly
        self.target_decode_fps = target_decode_fps
        self.video_decode_timeout = video_decode_timeout
        self.video_base_path = Path(video_base_path) if video_base_path else None
        if isinstance(video_file_extensions, str):
            ext_list = [ext.strip() for ext in video_file_extensions.split(",") if ext.strip()]
        elif video_file_extensions is None:
            ext_list = [".mp4", ".mkv", ".mov", ".webm", ".avi"]
        else:
            ext_list = list(video_file_extensions)
        self.video_extensions = tuple(ext if ext.startswith(".") else f".{ext}" for ext in ext_list)
        if self.decode_on_the_fly:
            if not DECORDER_AVAILABLE:
                raise ImportError(
                    "decode_video_on_the_fly requires the decord package. Install it with `pip install decord`."
                )
            if self.video_base_path is None:
                raise ValueError("--video_base_path must be provided when --decode_video_on_the_fly is set.")
            self.decord_bridge = self._select_decord_bridge()

    def __len__(self):
        return len(self.video_keys)

    def __getitem__(self, index):
        if self.joint_train is True:
            index = index - self.image_dataset_len
        while True:
            try:
                id_key = self.video_keys[index % len(self.video_keys)]
                prompt_loaded = self.prompt_dict[id_key]

                if self.decode_on_the_fly:
                    video_tensor, pixel_frames = self._load_video_from_source(id_key)
                    ref_loaded = Image.open(self.ref_image_dict[id_key]).convert("RGB")
                    ref_loaded = self._pil_resize_center_crop(ref_loaded)

                    rgb_arr = np.asarray(ref_loaded, dtype=np.float32)
                    ref_loaded = torch.from_numpy(rgb_arr).permute(2, 0, 1).contiguous()
                    # ref_loaded = ref_loaded.resize((self.width, self.height), resample=Image.BILINEAR)
                    np_loaded = video_tensor

                    # ref_loaded = self._sample_reference_from_frames(id_key, pixel_frames)

                needs_vae = self.decode_on_the_fly
                return {
                    "instance_prompt": prompt_loaded,
                    "instance_ref_image": ref_loaded,  # returns 3, 480, 720 if  on the fly
                    "instance_video": np_loaded,
                    "batch_type": "video",
                    "needs_vae": needs_vae,
                }
            except Exception as e:
                print(f"Error loading video {id_key}: {e}")
                index = (index + 1) % len(self.video_keys)

    def _resize_center_crop(self, frames: torch.Tensor) -> torch.Tensor:
        """
        frames: (T, 3, H, W)
        return: (T, 3, target_H, target_W)
        """
        _, _, h, w = frames.shape
        th, tw = self.height, self.width

        # scale (shorter side fit)
        scale = max(th / h, tw / w)

        new_h = int(round(h * scale))
        new_w = int(round(w * scale))

        # resize
        frames = F.interpolate(
            frames,
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
        )

        # center crop
        top = (new_h - th) // 2
        left = (new_w - tw) // 2

        frames = frames[:, :, top : top + th, left : left + tw]

        return frames

    from PIL import Image

    def _pil_resize_center_crop(self, img: Image.Image) -> Image.Image:
        tw, th = self.width, self.height
        w, h = img.size  # PIL은 (W, H)

        scale = max(tw / w, th / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        img = img.resize((new_w, new_h), resample=Image.BILINEAR)

        left = (new_w - tw) // 2
        top = (new_h - th) // 2
        img = img.crop((left, top, left + tw, top + th))  # (L, T, R, B)

        return img

    def _resolve_video_path(self, slug: str) -> Path:
        original_id = self.original_id_map.get(slug, slug)
        base = self.video_base_path / original_id
        candidates = []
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
        raise FileNotFoundError(f"Unable to find video file for {original_id}. Tried: {candidates}")

    def _load_video_from_source(self, slug: str):
        video_path = self._resolve_video_path(slug)
        try:
            with _DecodeTimeout(self.video_decode_timeout, f"Video {video_path}"):
                vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
                total_frames = len(vr)
                if total_frames == 0:
                    raise RuntimeError(f"Video {video_path} contains no frames.")
                original_meta = self.video_dict.get(self.original_id_map.get(slug, slug), {})
                try:
                    original_fps = float(original_meta.get("fps", 0))
                except (TypeError, ValueError):
                    original_fps = 0
                if not math.isfinite(original_fps) or original_fps <= 0:
                    original_fps = vr.get_avg_fps()
                if not math.isfinite(original_fps) or original_fps <= 0:
                    original_fps = self.target_decode_fps
                frame_interval = max(1, int(round(original_fps / self.target_decode_fps)))
                indices = np.arange(0, total_frames, frame_interval, dtype=int)
                if len(indices) == 0:
                    indices = np.arange(0, total_frames, dtype=int)
                if len(indices) > self.max_num_frames:
                    indices = indices[: self.max_num_frames]
                frames = vr.get_batch(indices)
                if hasattr(frames, "asnumpy"):
                    frames = frames.asnumpy()
                elif torch.is_tensor(frames):
                    frames = frames.detach().cpu().numpy()
                elif isinstance(frames, np.ndarray):
                    pass
                else:  # pragma: no cover - unexpected decord bridge type
                    raise TypeError(
                        f"Unsupported decord bridge output type {type(frames)} for bridge '{self.decord_bridge}'."
                    )
                if frames.ndim == 3:
                    frames = np.expand_dims(frames, axis=-1)
                if frames.shape[-1] == 1:
                    frames = np.repeat(frames, 3, axis=-1)
        except Exception as exc:
            raise RuntimeError(f"Failed to decode {video_path}: {exc}") from exc

        # frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        # frames_resized = F.interpolate(
        #     frames_tensor, size=(self.height, self.width), mode="bilinear", align_corners=False
        # )
        frames_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        # frames_resized = F.interpolate(frames_tensor, size=(self.height, self.width), ...)
        frames_resized = self._resize_center_crop(frames_tensor)

        num_frames = frames_resized.shape[0]
        if num_frames < self.max_num_frames:
            pad_size = self.max_num_frames - num_frames
            pad_frame = frames_resized[-1:].repeat(pad_size, 1, 1, 1)
            frames_resized = torch.cat([frames_resized, pad_frame], dim=0)
        elif num_frames > self.max_num_frames:
            frames_resized = frames_resized[: self.max_num_frames]

        pixel_frames = frames_resized.clone()
        normalized = (frames_resized / 255.0) * 2.0 - 1.0
        video_tensor = normalized.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
        return video_tensor, pixel_frames

    def _sample_reference_from_frames(self, slug: str, frames: torch.Tensor) -> torch.Tensor:
        frame_idx = random.randint(0, frames.shape[0] - 1) if self.ref_random else frames.shape[0] // 2
        ref_frame = frames[frame_idx].clone()
        return ref_frame

    def _select_decord_bridge(self) -> str:
        """Choose a decord bridge that exists in the current install, preferring numpy semantics."""
        bridge_candidates = ("numpy", "torch", "native")
        last_error = None
        for candidate in bridge_candidates:
            try:
                decord.bridge.set_bridge(candidate)
                if candidate != bridge_candidates[0]:
                    LOGGER.warning(
                        "decord bridge 'numpy' unavailable; using '%s' instead. "
                        "This should not impact training outputs.",
                        candidate,
                    )
                return candidate
            except AssertionError as err:
                last_error = err

        available = tuple(getattr(decord.bridge, "_BRIDGE_TYPES", {}).keys())
        raise AssertionError(
            f"None of the requested decord bridges {bridge_candidates} are supported by this decord install. "
            f"Available bridges: {available}"
        ) from last_error


class ImageDataset(Dataset):
    def __init__(
        self,
        instance_data_root: Optional[str] = None,
        anno_path: Optional[str] = None,
        dataset_name: Optional[str] = None,
        height: int = 480,
        width: int = 720,
        cache_dir: Optional[str] = None,
        id_token: Optional[str] = None,
        subset_cnt: int = -1,
        cross_pairs: bool = False,
        latent_data_root: str = None,
        use_latent: bool = False,
        wo_bg: bool = False,
        vae_add: bool = False,
        cross_attend: bool = False,
        cross_attend_text: bool = False,
        load_to_ram: bool = False,
        seen_validation: bool = False,
        add_special: bool = False,
        add_multiple_special: bool = False,
        add_specific_loc: bool = False,
        wo_shuffle: bool = False,
        add_new_split: bool = False,
        qk_replace: bool = False,
        qformer: bool = False,
        noise_mix: bool = False,
        omini200k_fixed: bool = False,
        decode_image_on_the_fly: bool = False,
        image_decode_margin: int = 10,
        image_random_crop_margin: int = 64,
        image_decode_deterministic: bool = False,
        image_decode_timeout: int = 0,
        image_decode_left_dir: Optional[str] = None,
        image_decode_right_dir: Optional[str] = None,
        image_decode_debug_dir: Optional[str] = None,
    ) -> None:
        super().__init__()
        print("Data loader init")
        self.vae_add = vae_add
        self.qk_replace = qk_replace
        self.cross_attend = cross_attend
        self.cross_attend_text = cross_attend_text
        self.qformer = qformer
        self.use_latent = use_latent
        self.decode_images_on_the_fly = decode_image_on_the_fly
        self.image_decode_margin = max(0, image_decode_margin)
        self.image_random_crop_margin = max(0, image_random_crop_margin)
        self.image_decode_deterministic = image_decode_deterministic
        self.image_decode_timeout = image_decode_timeout
        self.image_decode_debug_dir = Path(image_decode_debug_dir) if image_decode_debug_dir else None
        if self.image_decode_debug_dir is not None and self.decode_images_on_the_fly:
            self.image_decode_debug_dir.mkdir(parents=True, exist_ok=True)
        self._debug_image_limit = 10
        self.latent_ref_required = (
            self.vae_add or self.cross_attend or self.cross_attend_text or self.qk_replace
        )
        self._warned_decode_fallback = False
        self.instance_data_root = Path(instance_data_root) if instance_data_root is not None else None
        self.seen_validation = seen_validation
        self.height = height
        self.width = width
        self.add_new_split = add_new_split
        self.wo_shuffle = wo_shuffle
        self.omini200k_fixed = omini200k_fixed
        if add_multiple_special:
            self.prefix = "<cls> <a> <b> <c> "
        else:
            self.prefix = "<cls> "
        # self.val_instance_prompt_dict = {'oranges_omini':"A close up view of the item. It is placed on a wooden table. The background is a dark room, the TV is on, and the screen is showing a cooking show. ",
        #                                  'clock_omini':"In a Bauhaus style room, the item is placed on a shiny glass table, with a vase of flowers next to it. In the afternoon sun, the shadows of the blinds are cast on the wall.",
        #                                  'rc_car_omini': "A film style shot. On the moon, this item goes across the moon surface. The background is that Earth looms large in the foreground.",
        #                                  'shirt_omini': "On the beach, a lady sits under a beach umbrella with 'Omini' written on it. She's wearing this item and has a big smile on her face, with her surfboard hehind her. The sun is setting in the background. The sky is a beautiful shade of orange and purple.",
        #                                 #  "bag_omini": "A boy is wearing this item inside a beautiful park, walking along the lake."}
        #                                 }
        if add_special and not add_multiple_special:
            self.val_instance_prompt_dict = {
                "oranges_omini": "A close up view. A <cls> of oranges are placed on a wooden table. The background is a dark room, the TV is on, and the screen is showing a cooking show. ",
                "clock_omini": "In a Bauhaus style room, the <cls> clock is placed on a shiny glass table, with a vase of flowers next to it. In the afternoon sun, the shadows of the blinds are cast on the wall.",
                "rc_car_omini": "A film style shot. On the moon, <cls> toy car goes across the moon surface. The background is that Earth looms large in the foreground.",
                "shirt_omini": "On the beach, a lady sits under a beach umbrella. She's wearing <cls> hawaiian shirt and has a big smile on her face, with her surfboard hehind her. The sun is setting in the background. The sky is a beautiful shade of orange and purple.",
                "cat": "<cls> cat is rollerblading in the park",
                "dog": "<cls> dog is flying in the sky",
                "red_toy": "<cls> red toy is dancing in the room",
                "dog_toy": "<cls> dog toy is walking around the grass",
                #  "bag_omini": "A boy is wearing this item inside a beautiful park, walking along the lake."}
            }
        # self.val_instance_prompt_dict = { # FIXME _ TEST PHASE
        #                             'oranges_omini':"A close up view. A bowl of oranges are placed on a wooden table. The background is a dark room, the TV is on, and the screen is showing a cooking show. ",
        #                             'clock_omini':"In a Bauhaus style room, the clock is placed on a shiny glass table, with a vase of flowers next to it. In the afternoon sun, the shadows of the blinds are cast on the wall.",
        #                             'rc_car_omini': "A film style shot. On the moon, toy car goes across the moon surface. The background is that Earth looms large in the foreground.",
        #                             'shirt_omini': "On the beach, a lady sits under a beach umbrella. She's wearing hawaiian shirt and has a big smile on her face, with her surfboard hehind her. The sun is setting in the background. The sky is a beautiful shade of orange and purple.",
        #                             'cat' : "cat is rollerblading in the park",
        #                             'dog' : 'dog is flying in the sky',
        #                             'red_toy' : 'red toy is dancing in the room',
        #                             'dog_toy' : 'dog toy is walking around the grass',
        #                         }
        # self.val_instance_prompt_dict = {
        #                     'oranges_omini_test':"A close up view. A bowl of oranges are placed on a wooden table. The background is a dark room, the TV is on, and the screen is showing a cooking show. ",
        #                     'clock_omini_test':"In a Bauhaus style room, the clock is placed on a shiny glass table, with a vase of flowers next to it. In the afternoon sun, the shadows of the blinds are cast on the wall.",
        #                     'rc_car_omini_test': "A film style shot. On the moon, toy car goes across the moon surface. The background is that Earth looms large in the foreground.",
        #                     'shirt_omini_test': "On the beach, a lady sits under a beach umbrella. She's wearing hawaiian shirt and has a big smile on her face, with her surfboard hehind her. The sun is setting in the background. The sky is a beautiful shade of orange and purple.",
        #                     'cat_test' : "cat is rollerblading in the park",
        #                     'dog_test' : 'dog is flying in the sky',
        #                     'red_toy_test' : 'red toy is dancing in the room',
        #                     'dog_toy_test' : 'dog toy is walking around the grass',
        #                 }
        self.val_instance_prompt_dict = {
            "dog_toy_processed": "dog toy is walking around the grass",
            "oranges_omini_processed": "A close up view. A bowl of oranges are placed on a wooden table. The background is a dark room, the TV is on, and the screen is showing a cooking show. ",
            "clock_omini_processed": "In a Bauhaus style room, the clock is placed on a shiny glass table, with a vase of flowers next to it. In the afternoon sun, the shadows of the blinds are cast on the wall.",
            "rc_car_omini_processed": "A film style shot. On the moon, toy car goes across the moon surface. The background is that Earth looms large in the foreground.",
            "shirt_omini_processed": "On the beach, a lady sits under a beach umbrella. She's wearing hawaiian shirt and has a big smile on her face, with her surfboard hehind her. The sun is setting in the background. The sky is a beautiful shade of orange and purple.",
            # 'shirt_omini_processed': "On the beach, a lady is surfing at the beach. She's wearing hawaiian shirt and has a big smile on her face, with a big blue wave behind her. The sun is setting in the background. The sky is a beautiful shade of orange and purple.",
            "cat_processed": "cat is rollerblading in the park",
            "dog_processed": "dog is flying in the sky",
            "red_toy_processed": "red toy is dancing in the room",
        }

        if self.seen_validation is True:
            self.val_instance_prompt_dict = {}
            path_for_seen_meta = "../seen_samples/omini_meta/"
            for file in os.listdir(path_for_seen_meta):
                with open(os.path.join(path_for_seen_meta, file), "r") as f:
                    meta_seen = json.load(f)
                id_ = "right_" + file.split("_")[1].split(".")[0]
                # id_  = file.split('.')[0]
                tmp_desc = meta_seen["description_0"]
                self.val_instance_prompt_dict[id_] = tmp_desc
        if add_special:
            self.val_instance_prompt_dict = {
                k: self.prefix + v for k, v in self.val_instance_prompt_dict.items()
            }

        self.instance_prompts = []
        self.id_token = id_token or ""

        left_default_subdir = "left_images_1280" if self.omini200k_fixed else "left_images_updated"
        right_default_subdir = "right_images_1280" if self.omini200k_fixed else "right_images_updated"

        self.instance_left_pixel_root = self._resolve_pixel_root(
            default_subdir=left_default_subdir,
            override_subdir=image_decode_left_dir if self.decode_images_on_the_fly else None,
            side_label="left",
        )
        self.instance_right_pixel_root = self._resolve_pixel_root(
            default_subdir=right_default_subdir,
            override_subdir=image_decode_right_dir if self.decode_images_on_the_fly else None,
            side_label="right",
        )

        if self.add_new_split is True:
            print(">> Accessing additional data")
            self.additional_instance_root = os.path.join(
                str(self.instance_data_root), "omini200k_720p_new_1024_renamed"
            )
            self.instance_left_pixel_root_additional = os.path.join(
                self.additional_instance_root, "left_images_updated"
            )
            self.instance_right_pixel_root_additional = os.path.join(
                self.additional_instance_root, "right_images_updated"
            )

        self.dataset_name = dataset_name

        self.load_to_ram = load_to_ram
        # print('>> Accessing additional data Done')
        print("Get list for image IDs")

        def image_ids(root, side):
            prefix = side + "_"
            return sorted(
                int(name[len(prefix) : -4])
                for name in os.listdir(root)
                if name.startswith(prefix) and name.endswith(".png") and name[len(prefix) : -4].isdigit()
            )

        left_ids = image_ids(self.instance_left_pixel_root, "left")
        right_ids = image_ids(self.instance_right_pixel_root, "right")
        if not set(left_ids).intersection(right_ids):
            raise ValueError("No matching left_<id>.png and right_<id>.png pairs found.")

        if self.add_new_split is True:
            additional_left_ids = os.listdir(self.instance_left_pixel_root_additional)
            additional_left_ids = [
                "add_" + str(int(id.split("_")[2].split(".")[0])) for id in tqdm(additional_left_ids)
            ]  # add_0
            additional_right_ids = os.listdir(self.instance_right_pixel_root_additional)
            additional_right_ids = [
                "add_" + str(int(id.split("_")[2].split(".")[0])) for id in tqdm(additional_right_ids)
            ]  # add_0

        # check if there exists non-existing ids in right_ids
        print("CHECKING MISSING IDS")
        left_ids_set = set(left_ids)
        right_ids_set = set(right_ids)

        if self.add_new_split is True:
            left_ids_set_add = set(additional_left_ids)
            right_ids_set_add = set(additional_right_ids)

        # Find ids in left_ids that are not in right_ids
        no_right_ids = left_ids_set - right_ids_set
        for id in no_right_ids:
            print(">> NO RIGHT ID", id)
            left_ids.remove(id)

        # additoinal check
        if self.add_new_split is True:
            no_right_ids_add = left_ids_set_add - right_ids_set_add
            for id in no_right_ids_add:
                print(">> NO RIGHT ID ADD", id)
                additional_left_ids.remove(id)

        # Find ids in right_ids that are not in left_ids
        no_left_ids = right_ids_set - left_ids_set
        for id in no_left_ids:
            print(">> NO LEFT ID", id)
            right_ids.remove(id)

        # additoinal check
        if self.add_new_split is True:
            no_left_ids_add = right_ids_set_add - left_ids_set_add
            for id in no_left_ids_add:
                print(">> NO LEFT ID ADD", id)
                additional_right_ids.remove(id)

        assert set(left_ids) == set(right_ids)  # what about now? -> same ids in both left and right
        if self.add_new_split is True:
            assert set(additional_left_ids) == set(additional_right_ids)  # check for additional_ids
            add_ids = additional_left_ids
        else:
            add_ids = []
        ids = left_ids + add_ids
        # add_ids = additional_left_ids
        # self.ids = ids
        # randomly select ids
        if subset_cnt != -1:
            self.ids = random.sample(ids, subset_cnt)
        else:
            self.ids = ids
        self.len_dataset = len(self.ids)

        self.instance_left_pixel_root_map_with_id = {}
        self.instance_right_pixel_root_map_with_id = {}

        if self.add_new_split is True:
            self.instance_left_pixel_root_map_with_id_add = {}
            self.instance_right_pixel_root_map_with_id_add = {}

        print("MAPPING PIXEL IDS")
        for id in tqdm(self.ids):
            if "add" in str(id):
                self.instance_left_pixel_root_map_with_id[id] = os.path.join(
                    self.instance_left_pixel_root_additional, f"left_{id}.png"
                )
                self.instance_right_pixel_root_map_with_id[id] = os.path.join(
                    self.instance_right_pixel_root_additional, f"right_{id}.png"
                )
            else:
                self.instance_left_pixel_root_map_with_id[id] = os.path.join(
                    self.instance_left_pixel_root, f"left_{id}.png"
                )
                self.instance_right_pixel_root_map_with_id[id] = os.path.join(
                    self.instance_right_pixel_root, f"right_{id}.png"
                )

        if self.omini200k_fixed:
            self.instance_left_latent_root = os.path.join(str(self.instance_data_root), "omini_latents_left")
            self.instance_right_latent_root = os.path.join(
                str(self.instance_data_root), "omini_latents_right"
            )
        elif not noise_mix:
            self.instance_left_latent_root = os.path.join(
                str(self.instance_data_root), "left_latents_rgb_full"
            )
            self.instance_right_latent_root = os.path.join(
                str(self.instance_data_root), "right_latents_rgb_full"
            )
        else:
            print(">> Using NOISE MIXED LATENTS")
            self.instance_left_latent_root = os.path.join(
                str(self.instance_data_root), "left_latents_rgb_full_noisy"
            )
            self.instance_right_latent_root = os.path.join(
                str(self.instance_data_root), "right_latents_rgb_full_noisy"
            )

        if self.add_new_split is True:
            self.instance_left_latent_root_additional = os.path.join(
                self.additional_instance_root, "left_latents"
            )
            self.instance_right_latent_root_additional = os.path.join(
                self.additional_instance_root, "right_latents"
            )

        self.instance_left_latent_root_map_with_id = {}
        self.instance_right_latent_root_map_with_id = {}
        if not self.decode_images_on_the_fly:
            print("MAPPING LATENT IDS")
            for id in tqdm(self.ids):
                if "add" in str(id):
                    self.instance_left_latent_root_map_with_id[id] = os.path.join(
                        self.instance_left_latent_root_additional, f"left_{id}_vae_latents.npy"
                    )
                    self.instance_right_latent_root_map_with_id[id] = os.path.join(
                        self.instance_right_latent_root_additional, f"right_{id}_vae_latents.npy"
                    )
                else:
                    self.instance_left_latent_root_map_with_id[id] = os.path.join(
                        self.instance_left_latent_root, f"left_{id}_vae_latents.npy"
                    )
                    self.instance_right_latent_root_map_with_id[id] = os.path.join(
                        self.instance_right_latent_root, f"right_{id}_vae_latents.npy"
                    )

        # self.anno_path = os.path.join(str(self.instance_data_root), 'metadata')
        self.anno_path = anno_path
        self.instance_prompts_0 = {}
        self.instance_prompts_1 = {}

        print("LOADING METADATA")
        # for id in tqdm(self.ids):
        #     meta_path = os.path.join(self.anno_path, f'meta_{id}.json')
        #     with open(meta_path, 'r') as f:
        #         meta = json.load(f)
        #     self.instance_prompts_0[id] = self.prefix + meta['description_0']
        #     self.instance_prompts_1[id] = self.prefix + meta['description_1']
        with open(self.anno_path, "r") as f:
            metadata = json.load(f)
        for id in tqdm(self.ids):
            meta = metadata[str(id)]
            if add_special:
                if add_specific_loc:
                    # First find out the 'item' inside the metadata and get the location of the 'item' inside description and then add <cls> in front of the 'item'
                    item_name = meta["item"]
                    # find item name regardless of capitalization
                    item_name_lower = item_name.lower()
                    desc_lower = meta["description_0"].lower()

                    if item_name_lower in desc_lower:
                        item_loc = desc_lower.find(item_name_lower)
                        self.instance_prompts_0[id] = (
                            meta["description_0"][:item_loc]
                            + " "
                            + self.prefix
                            + meta["description_0"][item_loc:]
                        )
                        # print(f">>>>>> Item name: {item_name}, Item location: {item_loc}, Description: {self.instance_prompts_0[id]}")
                    else:
                        self.instance_prompts_0[id] = self.prefix + meta["description_0"]
                    desc_lower = meta["description_1"].lower()
                    # if meta['description_1'].find(item_name) != -1:
                    if item_name_lower in desc_lower:
                        item_loc = desc_lower.find(item_name_lower)
                        self.instance_prompts_1[id] = (
                            meta["description_1"][:item_loc]
                            + " "
                            + self.prefix
                            + meta["description_1"][item_loc:]
                        )
                        # print(f">>>>>> Item name: {item_name}, Item location: {item_loc}, Description: {self.instance_prompts_1[id]}")
                    else:
                        self.instance_prompts_1[id] = self.prefix + meta["description_1"]

                else:
                    self.instance_prompts_0[id] = self.prefix + meta["description_0"]
                    self.instance_prompts_1[id] = self.prefix + meta["description_1"]

            else:
                self.instance_prompts_0[id] = meta["description_0"]
                self.instance_prompts_1[id] = meta["description_1"]

        if self.load_to_ram is True:
            self.instance_left_latent_root_map_with_id = {}
            self.instance_right_latent_root_map_with_id = {}
            print("LOAD INTO RAM")
            for id in tqdm(self.ids):
                self.instance_left_latent_root_map_with_id[id] = np.load(
                    os.path.join(self.instance_left_latent_root, f"left_{id}_vae_latents.npy")
                )
                self.instance_right_latent_root_map_with_id[id] = np.load(
                    os.path.join(self.instance_right_latent_root, f"right_{id}_vae_latents.npy")
                )

    def __getitem__(self, index):
        for attempt in range(self.len_dataset):
            position = index
            if self.wo_shuffle:
                target = 1
            else:
                target = index % 2
            index = self.ids[index % self.len_dataset]
            # print(index)
            try:
                needs_vae = False
                if self.decode_images_on_the_fly:
                    if target == 0:  # left : condition / right : target
                        prompt = self.id_token + self.instance_prompts_1[index]
                        latent, _ = self._prepare_image_for_decode(
                            self.instance_right_pixel_root_map_with_id[index]
                        )
                        _, image = self._prepare_image_for_decode(
                            self.instance_left_pixel_root_map_with_id[index]
                        )
                    else:  # left : target / right : condition
                        prompt = self.id_token + self.instance_prompts_0[index]
                        latent, _ = self._prepare_image_for_decode(
                            self.instance_left_pixel_root_map_with_id[index]
                        )
                        _, image = self._prepare_image_for_decode(
                            self.instance_right_pixel_root_map_with_id[index]
                        )
                    needs_vae = True
                else:
                    if target == 0:
                        prompt = self.id_token + self.instance_prompts_1[index]
                        if self.vae_add or self.cross_attend or self.cross_attend_text or self.qk_replace:
                            if not self.load_to_ram:
                                image = torch.from_numpy(
                                    np.load(self.instance_left_latent_root_map_with_id[index])
                                )
                            else:
                                image = torch.from_numpy(self.instance_left_latent_root_map_with_id[index])
                        else:
                            image = self._process_single_ref_image(
                                self.instance_left_pixel_root_map_with_id[index]
                            )
                        if not self.load_to_ram:
                            latent = torch.from_numpy(
                                np.load(self.instance_right_latent_root_map_with_id[index])
                            )
                        else:
                            latent = torch.from_numpy(self.instance_right_latent_root_map_with_id[index])
                    else:
                        prompt = self.id_token + self.instance_prompts_0[index]
                        if self.vae_add or self.cross_attend or self.cross_attend_text or self.qk_replace:
                            if not self.load_to_ram:
                                image = torch.from_numpy(
                                    np.load(self.instance_right_latent_root_map_with_id[index])
                                )
                            else:
                                image = torch.from_numpy(self.instance_right_latent_root_map_with_id[index])
                        else:
                            image = self._process_single_ref_image(
                                self.instance_right_pixel_root_map_with_id[index]
                            )
                        if not self.load_to_ram:
                            latent = torch.from_numpy(
                                np.load(self.instance_left_latent_root_map_with_id[index])
                            )
                        else:
                            latent = torch.from_numpy(self.instance_left_latent_root_map_with_id[index])
                return {
                    "instance_prompt": prompt,
                    "instance_video": latent,
                    "instance_ref_image": image,
                    "batch_type": "image",
                    "needs_vae": needs_vae,
                }

            except Exception as e:
                if attempt + 1 == self.len_dataset:
                    raise RuntimeError("Unable to load any image pair") from e
                LOGGER.warning("Error loading image %s: %s", index, e)
                index = (position + 1) % self.len_dataset

    def __len__(self):
        return self.len_dataset

    def _resolve_pixel_root(
        self, default_subdir: str, override_subdir: Optional[str], side_label: str
    ) -> str:
        if self.instance_data_root is None:
            raise ValueError("instance_data_root must be provided for ImageDataset.")
        base_dir = str(self.instance_data_root)
        if override_subdir:
            candidate = os.path.join(base_dir, override_subdir)
            if os.path.isdir(candidate):
                print(f"[ImageDataset] Using {override_subdir} for {side_label} images.")
                return candidate
            else:
                print(
                    f"[ImageDataset] Override directory '{override_subdir}' for {side_label} images not found. "
                    f"Falling back to {default_subdir}."
                )
        candidate = os.path.join(base_dir, default_subdir)
        return candidate

    def _maybe_save_debug_image(self, image: Image.Image, image_path: str) -> None:
        if not self.decode_images_on_the_fly or self.image_decode_debug_dir is None:
            return
        with DEBUG_IMAGE_LOCK:
            if DEBUG_IMAGE_COUNTER.value >= self._debug_image_limit:
                return
            save_idx = DEBUG_IMAGE_COUNTER.value
            DEBUG_IMAGE_COUNTER.value += 1
        out_path = self.image_decode_debug_dir / f"{Path(image_path).stem}_{save_idx}.png"
        try:
            image.save(out_path)
        except Exception as exc:  # pragma: no cover - debug helper best effort
            print(f"[ImageDataset] Failed to save debug crop {out_path}: {exc}")

    def _prepare_image_for_decode(self, image_path: str):
        with _DecodeTimeout(self.image_decode_timeout, f"Image {image_path}"):
            image = Image.open(image_path).convert("RGB")
            w, h = image.size
            if w == 0 or h == 0:
                raise ValueError(f"Image {image_path} is empty.")
            margin = min(self.image_decode_margin, max(0, w // 2 - 1), max(0, h // 2 - 1))
            if margin > 0:
                image = image.crop((margin, margin, w - margin, h - margin))
            target_square = max(self.width, self.height)
            if image.size != (target_square, target_square):
                image = image.resize((target_square, target_square), resample=Image.BICUBIC)
            crop_x = max(0, (target_square - self.width) // 2)
            center_y = max(0, (target_square - self.height) // 2)
            if self.image_decode_deterministic or self.image_random_crop_margin <= 0:
                crop_y = center_y
            else:
                margin_limit = min(self.image_random_crop_margin, target_square - self.height)
                low = max(0, center_y - margin_limit)
                high = min(target_square - self.height, center_y + margin_limit)
                if high <= low:
                    crop_y = center_y
                else:
                    crop_y = random.randint(low, high)
            image = image.crop((crop_x, crop_y, crop_x + self.width, crop_y + self.height))
            self._maybe_save_debug_image(image, image_path)
            rgb_arr = np.asarray(image, dtype=np.float32)
            ref_tensor = torch.from_numpy(rgb_arr).permute(2, 0, 1).unsqueeze(0).contiguous()
            normalized = (ref_tensor / 255.0) * 2.0 - 1.0
            video_tensor = normalized.unsqueeze(2).contiguous()  # [1, C, 1, H, W]
            return video_tensor, ref_tensor

    def _process_single_ref_image(self, ref_image_path):
        try:
            from PIL import Image
            import numpy as np
        except ImportError:
            raise ImportError(
                "The `PIL`, `numpy` package is required for loading the reference images. Install with `pip install PIL numpy`"
            )
        with _DecodeTimeout(self.image_decode_timeout, f"Image {ref_image_path}"):
            image = Image.open(ref_image_path)  # [height, width, 3]
            image = np.array(image.resize((self.width, self.height)))
            # print(f"Image shape after resize: {image.shape}")  # Add this line
            image = torch.from_numpy(image).permute(2, 0, 1).float()
            # shape : [3, height, width]
            # print(f"Image tensor shape after permute: {image.shape}")
            return image


class CombinedDataset(Dataset):
    def __init__(self, video_dataset, image_dataset, p=0.1):
        """
        Args:
            video_dataset: The video dataset object.
            image_dataset: The image dataset object.
            p: Probability of selecting from video dataset (default is 0.1).
        """
        self.video_dataset = video_dataset
        self.image_dataset = image_dataset
        self.val_instance_prompt_dict = self.image_dataset.val_instance_prompt_dict
        self.dataset_name = self.image_dataset.dataset_name

    def __len__(self):
        return len(self.video_dataset) + len(self.image_dataset)

    def __getitem__(self, idx):
        if isinstance(idx, list):
            return [self.__get_single_item(i) for i in idx]
        else:
            return self.__get_single_item(idx)

    def __get_single_item(self, idx):
        # get random seed set with batch_idx
        if idx >= len(self.image_dataset):
            return self.video_dataset[idx]
        else:
            # Select from image dataset
            return self.image_dataset[idx % len(self.image_dataset)]


class CustomBatchSampler(Sampler):
    def __init__(self, video_id_len, image_id_len, batch_size, p=0.5, fix_ds_size=False, video_batch_size=4):
        """
        Custom batch sampler to ensure each batch contains samples from only one dataset (video or image).

        Args:
            video_ids: List of video sample ids.
            image_ids: List of image sample ids.
            batch_size: The batch size for sampling.
            p: Probability of selecting a batch from the video dataset (default is 0.5).
        """
        # random seed set
        self.image_ids = list(range(image_id_len))
        # shuffle the image ids
        random.shuffle(self.image_ids)
        self.video_ids = [
            idx_ + image_id_len for idx_ in list(range(video_id_len))
        ]  # to not overlap with image ids
        # shuffle the video ids
        random.shuffle(self.video_ids)
        self.batch_size = batch_size
        self.p = p
        self.video_flag = 0
        self.image_flag = 0

        self.video_batch_size = video_batch_size
        self.image_batch_size = batch_size
        self.fix_ds_size = fix_ds_size
        if image_id_len <= batch_size or video_id_len <= video_batch_size:
            raise ValueError("Provide more image pairs and videos than their respective batch sizes.")

    def __iter__(self):
        for _ in range(len(self)):
            if random.random() < self.p:
                # print('VIDEO BATCH : ', self.video_flag, self.video_flag + self.video_batch_size)
                # Sample from the video dataset
                video_batch = self.video_ids[self.video_flag : self.video_flag + self.video_batch_size]
                self.video_flag = (self.video_flag + self.video_batch_size) % (
                    len(self.video_ids) - self.video_batch_size
                )
                # print('video flag', self.video_flag)
                yield video_batch
                # # video_batch = random.sample(self.video_ids, self.batch_size)
                # for idx in video_batch:
                #     yield idx
            else:
                # print('IMAGE BATCH : ', self.image_flag, self.image_flag + self.image_batch_size)
                # Sample from the image dataset
                image_batch = self.image_ids[self.image_flag : self.image_flag + self.image_batch_size]
                # image_batch = random.sample(self.image_ids, self.batch_size)
                if self.fix_ds_size:
                    self.image_flag = (self.image_flag + self.image_batch_size) % (
                        len(self.image_ids) - self.image_batch_size
                    )
                else:
                    self.image_flag = (self.image_flag + self.image_batch_size) % (
                        len(self.video_ids) - self.image_batch_size
                    )
                # print('image flag', self.image_flag)
                yield image_batch

    def __len__(self):
        return len(self.video_ids) + len(self.image_ids)
