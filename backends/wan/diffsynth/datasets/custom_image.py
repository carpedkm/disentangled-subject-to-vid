"""
Custom image dataset for paired image training.
"""
import concurrent.futures
import os
import json
import random
import time
import torch
from PIL import Image
import torchvision.transforms.functional as TF
from functools import lru_cache


class CustomImageDataset(torch.utils.data.Dataset):
    """Dataset for loading custom image pairs with prompts and optional data augmentation."""

    def __init__(self, args=None):
        self.base_path = args.dataset_base_path
        self.subset_count = args.subset_count
        self.repeat = args.dataset_repeat
        self.args = args
        self.data_augmentation = args.data_augmentation
        self.use_item_text = args.use_item_text
        self.image_timeout = getattr(args, 'image_decode_timeout', 0)
        self.image_timing_log = getattr(args, 'image_timing_log', False)
        self.image_timing_every = max(1, getattr(args, 'image_timing_every', 1))
        if self.image_timeout:
            print(f"[INFO] Image decode timeout set to {self.image_timeout}s")
        if self.image_timing_log:
            print(f"[INFO] Image timing log enabled (every {self.image_timing_every} items)")

        # When enabled we return raw prompt strings and let the pipeline handle encoding.
        self.t5_embed_on_the_fly = getattr(args, 't5_embed_on_the_fly', False)
        if self.t5_embed_on_the_fly:
            omini_metadata_path = getattr(args, 'omini_metadata_path', None)
            if omini_metadata_path is None:
                raise ValueError("omini_metadata_path must be provided when t5_embed_on_the_fly is enabled")
            print(f'[INFO] Loading metadata from {omini_metadata_path}')
            with open(omini_metadata_path, 'r') as f:
                self.metadata = json.load(f)
            print('[INFO] Dataset will return prompt strings for on-the-fly encoding inside the pipeline')
        else:
            self.metadata = None
            print('[INFO] Using pre-saved T5 embeddings')

        # Check if we should load pre-extracted latents
        self.load_latents = getattr(args, 'image_dataset_latent_load', False)
        print(f'[INFO] Latent Load set to {self.load_latents}')

        # Configure cache size for tensor loading (helps with repeated access)
        cache_size = getattr(args, 'tensor_cache_size', 512)
        if self.load_latents:
            print(f'[INFO] Using LRU cache with size {cache_size} for faster tensor loading')

        if self.load_latents:
            latent_path = getattr(args, "latent_save_path", None) or os.path.join(self.base_path, "vae_latents")
            self.latent_path0 = os.path.join(latent_path, "left")
            self.latent_path1 = os.path.join(latent_path, "right")
            ids = sorted(name[:-3] for name in os.listdir(self.latent_path0) if name.endswith(".pt"))
        else:
            self.image_path0 = os.path.join(self.base_path, "left_images_1280")
            self.image_path1 = os.path.join(self.base_path, "right_images_1280")
            right_files = set(os.listdir(self.image_path1))
            ids = sorted(
                name[5:-4] for name in os.listdir(self.image_path0)
                if name.startswith("left_") and name.endswith(".png")
                and "right_" + name[5:] in right_files
            )
        if self.metadata is not None:
            ids = [key for key in ids if key in self.metadata]
        self.video_ids = ids[:self.subset_count] if self.subset_count > 0 else ids
        if not self.video_ids:
            raise ValueError("No image pairs found. Check the image root and filename layout.")

        self.prompt_embed_path0 = os.path.join(self.base_path, 't5_embedding/left')
        self.prompt_embed_path1 = os.path.join(self.base_path, 't5_embedding/right')

        self.id_mapper = {i: vid for i, vid in enumerate(self.video_ids)}

        self.target_height, self.target_width = args.height, args.width
        self.angles = list(range(-30, 31, 5))

    def pil_to_tensor(self, image):
        return TF.to_tensor(image)

    def crop_and_resize(self, image, target_height, target_width, data_augmentation):
        width, height = image.size
        scale = max(target_width / width, target_height / height)
        image = TF.resize(image, (round(height * scale), round(width * scale)),
                          interpolation=TF.InterpolationMode.BILINEAR)
        resized_width, resized_height = image.size
        max_x = max(0, resized_width - target_width)
        max_y = max(0, resized_height - target_height)

        center_jitter_ratio = getattr(self.args, 'image_crop_center_jitter_ratio', -1.0)
        if center_jitter_ratio is not None and center_jitter_ratio >= 0:
            center_jitter_ratio = min(float(center_jitter_ratio), 0.5)

            def _center_jitter_offset(max_offset):
                if max_offset <= 0:
                    return 0
                center = max_offset / 2.0
                jitter = max_offset * center_jitter_ratio
                low = max(0, round(center - jitter))
                high = min(max_offset, round(center + jitter))
                return random.randint(low, high)

            crop_x = _center_jitter_offset(max_x)
            crop_y = _center_jitter_offset(max_y)
        else:
            crop_x, crop_y = random.randint(0, max_x), random.randint(0, max_y)
        if data_augmentation:
            image = TF.hflip(image)
            image = TF.rotate(image, random.choice(self.angles), expand=True)
        return TF.crop(image, crop_y, crop_x, target_height, target_width)

    @lru_cache(maxsize=512)
    def _load_tensor(self, filepath):
        return torch.load(filepath, map_location='cpu', weights_only=True)

    @lru_cache(maxsize=512)
    def _load_tensor_bfloat16(self, filepath):
        tensor = torch.load(filepath, map_location='cpu', weights_only=True)
        return tensor.to(torch.bfloat16)

    def __getitem__(self, data_id):
        if isinstance(data_id, list):
            return [self._get_single_item(i) for i in data_id]
        return self._get_single_item(data_id)

    def _load_item(self, data_id):
        target = data_id % 2
        vid = self.id_mapper[data_id % len(self.video_ids)]
        timing_enabled = self.image_timing_log and (data_id % self.image_timing_every == 0)
        if timing_enabled:
            t_start = time.perf_counter()
        # print('[PROCESS IMAGE] image id : ', vid)
        if self.load_latents:
            if timing_enabled:
                t_latent_start = time.perf_counter()
            image0 = self._load_tensor_bfloat16(os.path.join(self.latent_path0, f'{vid}.pt'))
            image1 = self._load_tensor_bfloat16(os.path.join(self.latent_path1, f'{vid}.pt'))
            if timing_enabled:
                t_latent_end = time.perf_counter()
        else:
            if timing_enabled:
                t_image_open_start = time.perf_counter()
            image0 = Image.open(os.path.join(self.image_path0, f'left_{vid}.png')).convert("RGB")
            image1 = Image.open(os.path.join(self.image_path1, f'right_{vid}.png')).convert("RGB")
            if timing_enabled:
                t_image_open_end = time.perf_counter()
            image0 = self.crop_and_resize(image0, self.target_height, self.target_width, self.data_augmentation)
            image1 = self.crop_and_resize(image1, self.target_height, self.target_width, self.data_augmentation)
            if timing_enabled:
                t_resize_end = time.perf_counter()

        if self.t5_embed_on_the_fly:
            if timing_enabled:
                t_prompt_start = time.perf_counter()
            meta = self.metadata[vid]
            prompt0 = meta['description_0']
            prompt1 = meta['description_1']
            if timing_enabled:
                t_prompt_end = time.perf_counter()
        else:
            if timing_enabled:
                t_prompt_start = time.perf_counter()
            prompt0 = self._load_tensor(os.path.join(self.prompt_embed_path0, f'{vid}.pt'))
            prompt1 = self._load_tensor(os.path.join(self.prompt_embed_path1, f'{vid}.pt'))
            if timing_enabled:
                t_prompt_end = time.perf_counter()

        assert image0 is not None and image1 is not None, f"Cannot load data for id {vid}"

        if self.load_latents:
            assert torch.is_tensor(image0) and torch.is_tensor(image1), f"Latent type error for id {vid}"
        else:
            assert isinstance(image0, Image.Image) and isinstance(image1, Image.Image), f"Image type error for id {vid}"

        if not self.t5_embed_on_the_fly:
            assert isinstance(prompt0['prompt_emb'], torch.Tensor) and isinstance(prompt1['prompt_emb'], torch.Tensor), \
                f"Prompt type error for id {vid}"
            assert prompt0["prompt_emb"].shape == (1, 512, 4096), \
                f"Prompt shape error for id {vid}, got {prompt0['prompt_emb'].shape}"
            assert prompt1["prompt_emb"].shape == (1, 512, 4096), \
                f"Prompt shape error for id {vid}, got {prompt1['prompt_emb'].shape}"

        if target == 0:
            video_output = image1
            reference_output = image0
            prompt_output = prompt1
        else:
            video_output = image0
            reference_output = image1
            prompt_output = prompt0

        if getattr(self.args, 'not_single_frame_for_image', False):
            if timing_enabled:
                t_expand_start = time.perf_counter()
            if self.load_latents:
                if video_output.dim() == 4 and video_output.shape[1] == 1:
                    video_output = video_output.repeat(1, 4, 1, 1)
            else:
                video_tensor = self.pil_to_tensor(video_output)
                video_tensor = video_tensor * 2.0 - 1.0
                video_output = video_tensor.unsqueeze(0).repeat(4, 1, 1, 1)
            if timing_enabled:
                t_expand_end = time.perf_counter()

        if timing_enabled:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            parts = []
            if self.load_latents:
                parts.append(f"latents={((t_latent_end - t_latent_start) * 1000.0):.1f}ms")
            else:
                parts.append(f"image_open={((t_image_open_end - t_image_open_start) * 1000.0):.1f}ms")
                parts.append(f"resize={((t_resize_end - t_image_open_end) * 1000.0):.1f}ms")
            parts.append(f"prompt={((t_prompt_end - t_prompt_start) * 1000.0):.1f}ms")
            if getattr(self.args, 'not_single_frame_for_image', False):
                parts.append(f"expand={((t_expand_end - t_expand_start) * 1000.0):.1f}ms")
            # print(f"[IMG][TIMING] id={data_id} vid={vid} total={total_ms:.1f}ms " + " ".join(parts))

        return {
            'reference_image': reference_output,
            'video': video_output,
            'prompt': prompt_output,
            'is_latent': self.load_latents
        }

    def _get_single_item(self, data_id):
        for offset in range(min(len(self.video_ids), 32)):
            index = (data_id + offset) % len(self.video_ids)
            try:
                if self.image_timeout and self.image_timeout > 0:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                        return executor.submit(self._load_item, index).result(timeout=self.image_timeout)
                return self._load_item(index)
            except Exception as exc:
                last_error = exc
        raise RuntimeError("Unable to load image pairs. Check both images and their captions.") from last_error

    def __len__(self):
        return len(self.video_ids) * self.repeat
