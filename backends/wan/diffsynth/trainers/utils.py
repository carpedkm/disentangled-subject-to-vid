fuse_vae_embedding_in_latents=True# Core imports
import os
import json
import argparse
import random
import math
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Third-party imports
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.distributed as dist
import torchvision
import torchvision.transforms.functional as TF
import imageio
import warnings
from PIL import Image
from tqdm import tqdm
from peft import LoraConfig, inject_adapter_in_model
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
import wandb
import math

# Dataset imports
from ..datasets import (
    CustomImageDataset,
    CustomUnpairedVideoDataset,
    CombinedDataset,
    CustomBatchSampler,
    collate_fn,
    collate_fn_wo_switch,
    collate_fn_for_hard_switch
)

def _split_wandb_run_reference(run_reference: Optional[str]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Parse W&B run references in forms like run_id, entity/project/run_id, or run URLs."""
    if run_reference is None:
        return None, None, None

    reference = str(run_reference).strip().rstrip("/")
    if not reference:
        return None, None, None

    if reference.startswith("https://wandb.ai/"):
        reference = reference[len("https://wandb.ai/"):]
    elif reference.startswith("http://wandb.ai/"):
        reference = reference[len("http://wandb.ai/"):]

    parts = [part for part in reference.split("/") if part]
    if not parts:
        return None, None, None
    if len(parts) == 1:
        return None, None, parts[0]
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) >= 4 and "runs" in parts:
        runs_index = parts.index("runs")
        if runs_index >= 2 and runs_index + 1 < len(parts):
            return parts[runs_index - 2], parts[runs_index - 1], parts[runs_index + 1]
    return None, None, parts[-1]

class GradientBuffer:
    """
    Keeps a rolling history of flattened gradients for 'image' and 'video' batches
    and applies PCGrad-like projection to the *current* gradients to reduce conflicts.

    Minimal usage in the training loop:
      - After backward:   gradient_buffer.save_grad(model, accelerator, batch_type)
      - Before step():    gradient_buffer.apply_gradient_orthogonalization(model, accelerator, average=...)

    Notes:
      * 'batch_type' must be either 'image' or 'video'.
      * On DDP, when accelerator.sync_gradients is True, saved grads are already reduced/averaged.
      * We keep only trainable params (requires_grad=True).
    """
    def __init__(self, max_size: int = 8, eps: float = 1e-12, force_full_orthog: bool = False):
        self.buffers = {'image': deque(maxlen=max_size), 'video': deque(maxlen=max_size)}
        self.param_shapes = None          # list[torch.Size] in the flatten order
        self._numels = None               # list[int] per param in the flatten order
        self.param_refs = None            # cached param references to preserve ordering
        self.param_names = None           # cached parameter names (requires_grad)
        self.param_slices = {}            # name -> (start, end) indices in flattened vector
        self.total_numel = 0
        self.eps = eps
        self.last_type = None             # 'image' or 'video'
        self.force_full_orthog = force_full_orthog

    # ------ internals: mapping between param grads <-> flat vector ------
    def _collect_params(self, model: torch.nn.Module):
        self.param_refs = []
        self.param_shapes = []
        self._numels = []
        self.param_names = []
        self.param_slices = {}
        offset = 0
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.param_refs.append(p)
            self.param_shapes.append(p.shape)
            numel = p.numel()
            self._numels.append(numel)
            self.param_names.append(name)
            self.param_slices[name] = (offset, offset + numel)
            offset += numel
        self.total_numel = offset
        return self.param_refs

    def _flatten_grads(self, model: torch.nn.Module) -> torch.Tensor:
        if self.param_refs is None or self.param_shapes is None or self._numels is None:
            params = self._collect_params(model)
        else:
            params = self.param_refs

        flats = []
        for p in params:
            g = p.grad
            if g is None:
                flats.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
            else:
                # work in float32 for stable dot products
                flats.append(g.detach().to(torch.float32).reshape(-1))
        return torch.cat(flats, dim=0)

    def _set_grads_from_flat(self, model: torch.nn.Module, flat: torch.Tensor):
        if self.param_refs is None or self.param_shapes is None:
            self._collect_params(model)
        idx = 0
        for p in self.param_refs:
            n = p.numel()
            g_piece = flat[idx:idx+n].to(
                device=p.device,
                dtype=(p.grad.dtype if p.grad is not None else p.dtype)
            ).view_as(p)
            if p.grad is None:
                p.grad = g_piece
            else:
                p.grad.copy_(g_piece)
            idx += n

    # ------ public: save + PCGrad projection ------
    def save_grad(self, model: torch.nn.Module, accelerator, batch_type: str):
        """
        Save current flattened gradient vector under the given batch type.
        Call this immediately after backward() (when grads are populated).
        """
        base = accelerator.unwrap_model(model) if hasattr(accelerator, "unwrap_model") else model
        if self.param_shapes is None:
            self._collect_params(base)
        flat = self._flatten_grads(base)
        # store on CPU to reduce HBM pressure
        self.buffers[batch_type].append(flat.detach().cpu())
        self.last_type = batch_type

    def save_pre_sync_flat_tensor(self, flat_tensor: torch.Tensor, batch_type: str):
        """Store an already-flattened pre-sync gradient."""
        if flat_tensor is None:
            return
        self.buffers[batch_type].append(flat_tensor.detach().cpu())
        self.last_type = batch_type

    def has_both_domains(self) -> bool:
        return len(self.buffers['image']) > 0 and len(self.buffers['video']) > 0

    def compute_alignment(self) -> Optional[float]:
        """
        Return cosine similarity between mean image and video gradients if both exist.
        """
        if not self.has_both_domains():
            return None
        device = torch.device('cpu')
        img = self._mean_ref('image', device)
        vid = self._mean_ref('video', device)
        if img is None or vid is None:
            return None
        denom = img.norm() * vid.norm()
        if denom.item() == 0:
            return None
        cos = torch.dot(img, vid) / denom
        return float(cos.item())

    def _mean_ref(self, ref_type: str, device: torch.device) -> Optional[torch.Tensor]:
        q = self.buffers.get(ref_type, None)
        if q is None or len(q) == 0:
            return None
        return torch.stack(list(q), dim=0).mean(dim=0).to(device=device)

    def apply_gradient_orthogonalization(self, model: torch.nn.Module, accelerator, average: bool = True, current_flat: Optional[torch.Tensor] = None):
        """
        PCGrad-like projection of the *current* grads against reference grads.

        Strategy:
          - Identify current batch type from `self.last_type`.
          - Build reference from the *opposite* domain (protect temporal quality).
          - Optionally also mix in the same-type average as a stabilizer when `average=True`.
          - For each reference s: remove the conflicting component; by default we
            only project when dot(current, s) < 0, but with force_full_orthog=True
            we always subtract the aligned component.
        """
        if self.last_type is None:
            return

        base = accelerator.unwrap_model(model) if hasattr(accelerator, "unwrap_model") else model
        if current_flat is None:
            current_flat = self._flatten_grads(base)
        device = current_flat.device

        # protect temporal domain by default: project vs. the *opposite* buffer
        current_type = self.last_type
        opp_type = "video" if current_type == "image" else "image"

        refs = []
        opp_mean = self._mean_ref(opp_type, device)
        if opp_mean is not None:
            refs.append(opp_mean)

        if average:
            same_mean = self._mean_ref(current_type, device)
            if same_mean is not None:
                refs.append(same_mean)

        if len(refs) == 0:
            return  # nothing to project against

        updated = current_flat
        for s in refs:
            dot = torch.dot(updated, s)
            if self.force_full_orthog:
                if dot.abs() > self.eps:
                    denom = torch.dot(s, s).clamp_min(self.eps)
                    updated = updated - (dot / denom) * s
            elif dot < 0:
                denom = torch.dot(s, s).clamp_min(self.eps)
                updated = updated - (dot / denom) * s

        self._set_grads_from_flat(base, updated)




class DiffusionTrainingModule(torch.nn.Module):
    """Base module for diffusion model training with LoRA support."""

    def __init__(self):
        super().__init__()

    def to(self, *args, **kwargs):
        """Move all child models to device."""
        for _, model in self.named_children():
            model.to(*args, **kwargs)
        return self

    def trainable_modules(self):
        """Get all trainable parameters."""
        return filter(lambda p: p.requires_grad, self.parameters())

    def trainable_param_names(self):
        """Get names of all trainable parameters."""
        return set(name for name, param in self.named_parameters() if param.requires_grad)

    def add_lora_to_model(self, model, target_modules, lora_rank, lora_alpha=None):
        """Add LoRA adapters to model."""
        if lora_alpha is None:
            lora_alpha = lora_rank
        lora_config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=target_modules)
        return inject_adapter_in_model(lora_config, model)

    def mapping_lora_state_dict(self, state_dict):
        """Map LoRA weights to PEFT's default format while preserving non-LoRA trainable weights."""
        new_state_dict = {}
        for key, value in state_dict.items():
            if "lora_A.weight" in key or "lora_B.weight" in key:
                new_key = key.replace("lora_A.weight", "lora_A.default.weight") \
                            .replace("lora_B.weight", "lora_B.default.weight")
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value
        return new_state_dict

    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        """Export only trainable parameters, optionally removing a prefix."""
        trainable_param_names = self.trainable_param_names()
        state_dict = {name: param for name, param in state_dict.items() if name in trainable_param_names}

        if remove_prefix is not None:
            state_dict = {
                name[len(remove_prefix):] if name.startswith(remove_prefix) else name: param
                for name, param in state_dict.items()
            }
        return state_dict



class ModelLogger:
    """Logger for saving model checkpoints during training."""

    def __init__(self, output_path, remove_prefix_in_ckpt=None, state_dict_converter=lambda x: x, start_step=0):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.num_steps = start_step

    def on_step_end(self, accelerator, model, save_steps=None):
        """Called at end of each training step."""
        self.num_steps += 1
        if save_steps is not None and self.num_steps % save_steps == 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")

    def on_epoch_end(self, accelerator, model, epoch_id):
        """Called at end of each epoch."""
        self.save_model(accelerator, model, f"epoch-{epoch_id}.safetensors")

    def on_training_end(self, accelerator, model, save_steps=None):
        """Called at end of training to save final checkpoint if needed."""
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")

    def save_model(self, accelerator, model, file_name):
        """Save model checkpoint to disk."""
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            state_dict = accelerator.get_state_dict(model)
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(
                state_dict, remove_prefix=self.remove_prefix_in_ckpt
            )
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)


class DataPrefetcher:
    """
    Optimized data prefetcher with progressive loading. Batches stay in host memory until
    they are actually requested, so VRAM usage is limited to the in-flight batch.

    Key Features:
    - Progressive prefetching: starts with minimal buffer, fills to max capacity in background
    - Non-blocking async transfers with CUDA streams
    - Stream synchronization only when buffer is empty (not on every access)
    - Configurable initial buffer size for immediate training start
    - Adaptive buffer filling that doesn't block training progress

    Performance benefits:
    - Dramatically reduced initial loading time (from minutes to seconds)
    - Maintains high GPU utilization during training
    - Balances memory usage with I/O efficiency
    """

    def __init__(
        self,
        dataloader_img,
        dataloader_vid,
        device,
        prefetch_buffer_size=2,
        initial_buffer_size=1,
        progressive_fill=True,
        image_prefetch_buffer_size=None,
        video_prefetch_buffer_size=None,
        image_initial_buffer_size=None,
        video_initial_buffer_size=None,
        debug_prefetch=False,
    ):
        """
        Initialize the data prefetcher with progressive loading support.

        Args:
            dataloader_img: Image dataloader
            dataloader_vid: Video dataloader
            device: Device to prefetch data to (e.g., 'cuda')
            prefetch_buffer_size: Base maximum number of batches to prefetch.
            initial_buffer_size: Number of batches to load initially (for faster startup).
            progressive_fill: If True, gradually fill buffer in background while training.
            image_prefetch_buffer_size: Optional override for the image prefetch buffer size.
            video_prefetch_buffer_size: Optional override for the video prefetch buffer size
                (defaults to a conservative value to avoid GPU memory spikes).
            image_initial_buffer_size: Optional override for the image initial buffer size.
            video_initial_buffer_size: Optional override for the video initial buffer size.
        """
        self.dataloader_img = dataloader_img
        self.dataloader_vid = dataloader_vid
        self.device = device
        self.prefetch_buffer_size_img = max(1, image_prefetch_buffer_size or prefetch_buffer_size)
        # Video batches are significantly heavier; default to a conservative buffer (<=2) unless overridden.
        default_video_prefetch = min(prefetch_buffer_size, 2)
        self.prefetch_buffer_size_vid = max(
            1,
            video_prefetch_buffer_size if video_prefetch_buffer_size is not None else default_video_prefetch
        )

        self.initial_buffer_size_img = min(
            max(1, image_initial_buffer_size or initial_buffer_size),
            self.prefetch_buffer_size_img
        )
        if video_initial_buffer_size is None:
            inferred_video_initial = 1
        else:
            inferred_video_initial = max(1, video_initial_buffer_size)
        self.initial_buffer_size_vid = min(inferred_video_initial, self.prefetch_buffer_size_vid)
        self.progressive_fill = progressive_fill
        self.debug_prefetch = debug_prefetch
        self.img_prefetch_count = 0
        self.vid_prefetch_count = 0
        self.img_consume_count = 0
        self.vid_consume_count = 0

        # Create iterators
        self.iter_img = iter(dataloader_img)
        self.iter_vid = iter(dataloader_vid)

        # Prefetch buffers (CPU only until a batch is requested)
        self.buffer_img = deque(maxlen=self.prefetch_buffer_size_img)
        self.buffer_vid = deque(maxlen=self.prefetch_buffer_size_vid)

        # CUDA streams for async transfers
        if device.type == 'cuda':
            self.stream_img = torch.cuda.Stream()
            self.stream_vid = torch.cuda.Stream()
        else:
            self.stream_img = None
            self.stream_vid = None

        # Initially fill buffers with smaller size for faster startup
        self._initial_prefetch()

    def _initial_prefetch(self):
        """Initially fill the prefetch buffers with minimal size for faster startup."""
        print(
            "[INFO] Progressive prefetch:"
            f" image init={self.initial_buffer_size_img}/{self.prefetch_buffer_size_img},"
            f" video init={self.initial_buffer_size_vid}/{self.prefetch_buffer_size_vid}"
        )

        for _ in range(self.initial_buffer_size_img):
            self._prefetch_img()
        for _ in range(self.initial_buffer_size_vid):
            self._prefetch_vid()

        # Wait once at the end for all initial prefetches to complete
        # Nothing is on GPU yet; transfers happen when batches are emitted

        if self.progressive_fill:
            if self.initial_buffer_size_img < self.prefetch_buffer_size_img:
                print("[INFO] Image buffer will continue to grow in background.")
            if self.initial_buffer_size_vid < self.prefetch_buffer_size_vid:
                print("[INFO] Video buffer will continue to grow in background.")

    def _prefetch_img(self):
        """Prefetch next image batch asynchronously."""
        try:
            data = next(self.iter_img)
        except StopIteration:
            self.iter_img = iter(self.dataloader_img)
            data = next(self.iter_img)

        self.buffer_img.append(data)
        if self.debug_prefetch:
            self.img_prefetch_count += 1
            print(
                f"[PREFETCH][IMG][IN] count={self.img_prefetch_count} "
                f"buffer={len(self.buffer_img)}/{self.prefetch_buffer_size_img}"
            )

    def _prefetch_vid(self):
        """Prefetch next video batch asynchronously."""
        try:
            data = next(self.iter_vid)
        except StopIteration:
            self.iter_vid = iter(self.dataloader_vid)
            data = next(self.iter_vid)

        self.buffer_vid.append(data)
        if self.debug_prefetch:
            self.vid_prefetch_count += 1
            print(
                f"[PREFETCH][VID][IN] count={self.vid_prefetch_count} "
                f"buffer={len(self.buffer_vid)}/{self.prefetch_buffer_size_vid}"
            )

    def _to_device(self, data):
        """Recursively move data to device."""
        if isinstance(data, torch.Tensor):
            return data.to(self.device, non_blocking=True)
        elif isinstance(data, dict):
            return {k: self._to_device(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._to_device(v) for v in data]
        elif isinstance(data, tuple):
            return tuple(self._to_device(v) for v in data)
        else:
            return data

    def get_next_batch(self, is_video):
        """
        Get next batch from the appropriate buffer and trigger prefetch.
        Implements progressive buffer filling to reduce initial load time.

        Args:
            is_video: If True, get video batch; otherwise, get image batch

        Returns:
            The next batch of data
        """
        if is_video:
            # Ensure buffer has data
            if not self.buffer_vid:
                self._prefetch_vid()
                # Only wait when buffer was empty (we just prefetched)
                if self.stream_vid is not None:
                    torch.cuda.current_stream().wait_stream(self.stream_vid)

            # Get batch from buffer (host memory)
            data = self.buffer_vid.popleft()
            data = self._materialize_batch(data, self.stream_vid)
            if self.debug_prefetch:
                self.vid_consume_count += 1
                print(
                    f"[PREFETCH][VID][OUT] count={self.vid_consume_count} "
                    f"buffer={len(self.buffer_vid)}/{self.prefetch_buffer_size_vid}"
                )

            self._prefetch_vid()

            if self.progressive_fill and len(self.buffer_vid) < self.prefetch_buffer_size_vid:
                self._prefetch_vid()

            return data
        else:
            # Ensure buffer has data
            if not self.buffer_img:
                self._prefetch_img()
                # Only wait when buffer was empty (we just prefetched)
                if self.stream_img is not None:
                    torch.cuda.current_stream().wait_stream(self.stream_img)

            # Get batch from buffer (host memory)
            data = self.buffer_img.popleft()
            data = self._materialize_batch(data, self.stream_img)
            if self.debug_prefetch:
                self.img_consume_count += 1
                print(
                    f"[PREFETCH][IMG][OUT] count={self.img_consume_count} "
                    f"buffer={len(self.buffer_img)}/{self.prefetch_buffer_size_img}"
                )

            self._prefetch_img()

            if self.progressive_fill and len(self.buffer_img) < self.prefetch_buffer_size_img:
                self._prefetch_img()

            return data

    def reset_iterators(self):
        """Reset both iterators (useful for new epochs)."""
        self.iter_img = iter(self.dataloader_img)
        self.iter_vid = iter(self.dataloader_vid)
        # Clear buffers
        self.buffer_img.clear()
        self.buffer_vid.clear()
        # Refill buffers with initial size
        self._initial_prefetch()

    def _materialize_batch(self, data, stream):
        """Move batch to target device just-in-time to avoid long-lived VRAM allocations."""
        if self.device.type != 'cuda':
            return data
        if stream is not None:
            with torch.cuda.stream(stream):
                data = self._to_device(data)
            torch.cuda.current_stream().wait_stream(stream)
            return data
        return self._to_device(data)


def launch_training_task(
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    num_workers: int = 8,
    save_steps: int = None,
    num_epochs: int = 1,
    gradient_accumulation_steps: int = 1,
    find_unused_parameters: bool = False,
    batch_size: int = 8,
    video_batch_size: int = 2,
    args=None,
    gradient_buffer=None
):
    """Main training loop with support for stochastic batching and gradient monitoring.

    Supports two training modes:
    - Standard: Regular batch training
    - Stochastic: Alternates between video and image batches

    Optional gradient alignment checking tracks image/video gradient conflicts.
    """
    if args and args.stochastic and not args.stochastic_hard_switch:
        # Separate num_workers for image/video datasets when using on-the-fly T5 encoding

        dataloader = torch.utils.data.DataLoader(dataset,
                                                collate_fn=collate_fn,
                                                num_workers=num_workers,  # Use image workers for combined dataset
                                                pin_memory=True,
                                                sampler=CustomBatchSampler(len(dataset.video_dataset), len(dataset.image_dataset), batch_size, video_batch_size, p=args.prob, prev_batch_sampler_4000=args.prev_batch_sampler_4000),
                                                persistent_workers=num_workers > 0)
        print('[INFO] Using CustomBatchSampler for Stochastic Training')
    elif args and args.stochastic_hard_switch:

        dataloader_img = torch.utils.data.DataLoader(dataset.image_dataset,
                                                    collate_fn=collate_fn_for_hard_switch,
                                                    num_workers=num_workers,
                                                    pin_memory=True,
                                                    shuffle=True,
                                                    batch_size=batch_size,
                                                    persistent_workers=num_workers > 0)
        dataloader_vid = torch.utils.data.DataLoader(dataset.video_dataset,
                                                    collate_fn=collate_fn_for_hard_switch,
                                                    num_workers=num_workers,
                                                    pin_memory=True,
                                                    shuffle=True,
                                                    batch_size=video_batch_size,
                                                    persistent_workers=num_workers > 0)
    else:
        dataloader = torch.utils.data.DataLoader(dataset,
                                                collate_fn=collate_fn_wo_switch,
                                                num_workers=num_workers,
                                                pin_memory=True,
                                                shuffle=True,
                                                batch_size=batch_size,
                                                persistent_workers=num_workers > 0)
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=find_unused_parameters)],
    )
    if args and args.stochastic_hard_switch:
        # prepare both loaders
        model, optimizer, dataloader_img, dataloader_vid, scheduler = accelerator.prepare(
            model, optimizer, dataloader_img, dataloader_vid, scheduler
        )
    else:
        model, optimizer, dataloader, scheduler = accelerator.prepare(
            model, optimizer, dataloader, scheduler
        )

    # Ensure text encoder stays on CPU for on-the-fly prompt encoding

    capture_pre_sync = bool(getattr(args, "capture_pre_sync_grads", False)) and not getattr(args, "stochastic_hard_switch", False)
    alignment_interval = max(1, getattr(args, "gradient_alignment_interval", 10))
    capture_param_slices: Dict[str, Tuple[int, int]] = {}
    capture_total_numel = 0
    pre_sync_flat_buffer = None
    current_pre_sync_domain = {"value": None}

    def _init_pre_sync_capture():
        nonlocal capture_param_slices, capture_total_numel, pre_sync_flat_buffer
        base = accelerator.unwrap_model(model)
        capture_param_slices = {}
        offset = 0
        for name, param in base.named_parameters():
            if not param.requires_grad:
                continue
            capture_param_slices[name] = (offset, offset + param.numel())
            offset += param.numel()
        capture_total_numel = offset
        pre_sync_flat_buffer = torch.zeros(capture_total_numel, dtype=torch.float16, device=accelerator.device)

    def _register_pre_sync_hooks():
        wrapped = accelerator.unwrap_model(model)
        for name, param in wrapped.named_parameters():
            if not param.requires_grad or name not in capture_param_slices:
                continue
            start, end = capture_param_slices[name]

            def _make_hook(range_start, range_end):
                def _hook(grad):
                    domain = current_pre_sync_domain["value"]
                    if domain is not None and pre_sync_flat_buffer is not None:
                        pre_sync_flat_buffer[range_start:range_end].copy_(
                            grad.detach().reshape(-1).to(pre_sync_flat_buffer.dtype)
                        )
                    return grad
                return _hook

            param.register_hook(_make_hook(start, end))

    if capture_pre_sync:
        _init_pre_sync_capture()
        _register_pre_sync_hooks()

    print('[INFO] Accelerator Prep Complete')

    # Initialize wandb only on main process
    if accelerator.is_main_process:
        # Extract experiment name from output_path
        # e.g., outputs/with_stochastic_p0.1 -> exp251024_with_stochastic_p0.1
        output_path = args.output_path
        path_parts = Path(output_path).parts

        # Custom logic for experiment name derivation
        # Take the last 2 parts and format as exp{date}_{descriptor}
        if len(path_parts) >= 2:
            date_part = path_parts[-2]  # e.g., "251024"
            descriptor_part = path_parts[-1]  # e.g., "with_stochastic_p0.1"
            experiment_name = f"exp{date_part}_{descriptor_part}"
        else:
            # Fallback if path structure is different
            experiment_name = f"exp_{path_parts[-1]}" if path_parts else "exp_default"

        args_dict = dict(vars(args)) if args is not None else {}
        requested_wandb_run_ref = args_dict.get("wandb_run_id")
        requested_wandb_entity = args_dict.get("wandb_entity")
        requested_wandb_project = args_dict.get("wandb_project") or "wan-video-training"
        wandb_init_kwargs = {
            "project": requested_wandb_project,
            "name": experiment_name,
            "config": args_dict,
        }
        if requested_wandb_entity:
            wandb_init_kwargs["entity"] = requested_wandb_entity

        if requested_wandb_run_ref:
            parsed_entity, parsed_project, parsed_run_id = _split_wandb_run_reference(requested_wandb_run_ref)

            if parsed_project:
                wandb_init_kwargs["project"] = parsed_project
            if parsed_entity:
                wandb_init_kwargs["entity"] = parsed_entity

            if parsed_run_id:
                wandb_init_kwargs["id"] = parsed_run_id
                wandb_init_kwargs["resume"] = args_dict.get("wandb_resume") or "allow"
                print(
                    "[INFO] Resuming W&B run with "
                    f"id={parsed_run_id}, "
                    f"project={wandb_init_kwargs['project']}, "
                    f"entity={wandb_init_kwargs.get('entity', '<default>')}"
                )
            else:
                print(f"[WARNING] Invalid wandb_run_id value '{requested_wandb_run_ref}'; starting a new W&B run")

        run = wandb.init(**wandb_init_kwargs)
        active_wandb_run_id = run.id if run is not None else None
        wandb_id_path = os.path.join(output_path, "wandb_run_id.txt")
        if active_wandb_run_id:
            os.makedirs(output_path, exist_ok=True)
            with open(wandb_id_path, "w", encoding="utf-8") as f:
                f.write(active_wandb_run_id)
            print(f"[INFO] Wandb initialized with experiment name: {experiment_name} (id={active_wandb_run_id})")
        else:
            print(f"[WARNING] Wandb initialized without an active run id for experiment name: {experiment_name}")

    if not args.stochastic_hard_switch:
        global_step = model_logger.num_steps  # Start from the saved step number
        # Calculate total steps across all epochs
        steps_per_epoch = len(dataloader)
        total_steps = steps_per_epoch * num_epochs

        # Calculate which epoch and step within epoch we're resuming from
        resume_epoch = global_step // steps_per_epoch if global_step > 0 else 0
        resume_step_in_epoch = global_step % steps_per_epoch if global_step > 0 else 0

        print(f'[INFO] Starting Training Loop - Total steps: {total_steps}, resuming from step: {global_step}')
        if global_step > 0:
            print(f'[INFO] Resuming from epoch {resume_epoch}, step {resume_step_in_epoch} within epoch')

        for epoch_id in range(resume_epoch, num_epochs):
            epoch_loss = 0
            num_batches = 0

            # Determine if we need to skip steps in this epoch (only for the first resumed epoch)
            skip_steps = resume_step_in_epoch if epoch_id == resume_epoch and global_step > 0 else 0


            pbar = tqdm(
                enumerate(dataloader, start=skip_steps),  # Start enumerate from skip_steps
                total=len(dataloader),
                initial=skip_steps,  # Set initial position for resumed training
                desc=f"Step {global_step}/{total_steps}",
                disable=not accelerator.is_local_main_process,
                ncols=120
            )

            for step, data in pbar:
                # Skip already completed steps when resuming
                if epoch_id == resume_epoch and step < skip_steps:
                    continue
                if data is None:
                    print("Skipping batch due to collate_fn error or empty batch.")
                    continue

                sample_video = data["video"][0]
                if isinstance(sample_video, Image.Image):
                    batch_type = "image"
                elif torch.is_tensor(sample_video):
                    # Latent single-frame tensors use shape [C, 1, H, W].
                    batch_type = "image" if sample_video.dim() >= 2 and sample_video.shape[1] == 1 else "video"
                else:
                    batch_type = "image"
                flat_pre_sync_gpu = None
                if capture_pre_sync:
                    if pre_sync_flat_buffer is not None:
                        pre_sync_flat_buffer.zero_()
                    current_pre_sync_domain["value"] = batch_type
                else:
                    current_pre_sync_domain["value"] = None

                with accelerator.accumulate(model):
                    optimizer.zero_grad()
                    loss = model(data)

                    # Always compute gradients (needed for both parameter updates and gradient alignment)
                    accelerator.backward(loss)
                    if capture_pre_sync:
                        current_pre_sync_domain["value"] = None

                    saved_grad_this_step = False
                    if capture_pre_sync and accelerator.sync_gradients and pre_sync_flat_buffer is not None:
                        flat_pre_sync_gpu = pre_sync_flat_buffer.to(torch.float32)
                        if gradient_buffer is not None:
                            gradient_buffer.save_pre_sync_flat_tensor(flat_pre_sync_gpu, batch_type)
                            saved_grad_this_step = True
                        if accelerator.is_main_process:
                            norms = []
                            for start, end in capture_param_slices.values():
                                segment = flat_pre_sync_gpu[start:end]
                                norms.append(segment.norm().item())
                            if norms:
                                avg_norm = sum(norms) / len(norms)
                                print(
                                    f"[PRESYNC][{batch_type}][step={global_step}] "
                                    f"avg={avg_norm:.6f} min={min(norms):.6f} max={max(norms):.6f} "
                                    f"(count={len(norms)})"
                                )
                        pre_sync_flat_buffer.zero_()
                    elif capture_pre_sync and pre_sync_flat_buffer is not None:
                        pre_sync_flat_buffer.zero_()
                    elif gradient_buffer is not None and accelerator.sync_gradients:
                        gradient_buffer.save_grad(model, accelerator, batch_type)
                        saved_grad_this_step = True

                    # ---- NEW: save grads and (optionally) apply PCGrad before optimizer.step() ----
                    if gradient_buffer is not None and accelerator.sync_gradients and saved_grad_this_step:
                        # 2) If asked, orthogonalize current grads against the opposite-domain history
                        if getattr(args, "grad_orthog", False):
                            gradient_buffer.apply_gradient_orthogonalization(
                                model, accelerator,
                                average=getattr(args, "average_gradients_for_orthog", True),
                                current_flat=flat_pre_sync_gpu
                            )
                    # ------------------------------------------------------------------------------

                    # Only step optimizer on image batches if video_orthog_no_update is set
                    optimizer.step()
                    scheduler.step()

                    model_logger.on_step_end(accelerator, model, save_steps)

                    # Log loss to wandb on main process
                    if accelerator.is_main_process:
                        # Get current learning rate from optimizer
                        current_lr = optimizer.param_groups[0]['lr']
                        # Calculate gradient norm
                        # Get trainable parameters - handle both DDP wrapped and unwrapped models
                        if hasattr(model, 'module'):
                            # Model is wrapped in DDP
                            trainable_params = model.module.trainable_modules()
                        else:
                            # Model is not wrapped
                            trainable_params = model.trainable_modules()
                        grad_norm = accelerator.clip_grad_norm_(trainable_params, max_norm=1e9)
                        log_dict = {
                            "train_loss": loss.item(),
                            "learning_rate": current_lr,
                            "grad_norm": grad_norm,
                            "global_step": global_step
                        }
                        if getattr(args, "gradient_check", False):
                            if batch_type == "image":
                                log_dict["grad_norm_image"] = grad_norm
                            elif batch_type == "video":
                                log_dict["grad_norm_video"] = grad_norm
                        wandb.log(log_dict)

                    accelerator.wait_for_everyone()

                    epoch_loss += loss.item()
                    num_batches += 1
                    global_step += 1

                    if gradient_buffer is not None and global_step % alignment_interval == 0:
                        alignment_val = gradient_buffer.compute_alignment()
                        val = alignment_val if alignment_val is not None else float('nan')
                        tensor = torch.tensor([val], device=accelerator.device, dtype=torch.float32)
                        gathered = accelerator.gather(tensor)
                        if accelerator.is_main_process:
                            vals = [v.item() for v in gathered if not math.isnan(v.item())]
                            if vals:
                                avg_alignment = sum(vals) / len(vals)
                                print(f"[ALIGN][std][step={global_step}] cos={avg_alignment:.6f}")
                                wandb.log({"grad_alignment_cos": avg_alignment, "global_step": global_step}, commit=False)

                    # Update progress bar description with current step
                    if accelerator.is_local_main_process:
                        pbar.set_description(f"Step {global_step}/{total_steps}")
                        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

                    accelerator.wait_for_everyone()


            # Log average epoch loss
            if accelerator.is_main_process:
                avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0
                wandb.log({"avg_epoch_loss": avg_epoch_loss, "epoch": epoch_id})

            if save_steps is None:
                model_logger.on_epoch_end(accelerator, model, epoch_id)
        model_logger.on_training_end(accelerator, model, save_steps)

        # Finish wandb run on main process
        if accelerator.is_main_process:
            wandb.finish()
    else:
        # ---------------------- HARD SWITCH TRAINING ----------------------
        # All ranks take the SAME decision (image/video) at each logical step.
        # We broadcast a coin flip from rank 0. Use args.prob as P(video).
        global_step = model_logger.num_steps

        len_img = len(dataloader_img)
        len_vid = len(dataloader_vid)

        # Define an epoch as "consume roughly one pass of BOTH loaders"
        steps_per_epoch = len_img + len_vid
        total_steps = steps_per_epoch * num_epochs

        # Resume math
        resume_epoch = global_step // steps_per_epoch if global_step > 0 else 0
        resume_step_in_epoch = global_step % steps_per_epoch if global_step > 0 else 0

        print(f'[INFO] (HARD) Total steps: {total_steps}, resuming from global_step: {global_step}')
        if global_step > 0:
            print(f'[INFO] (HARD) Resuming at epoch {resume_epoch}, step {resume_step_in_epoch} within epoch')

        # base seed for deterministic domain choices across ranks
        base_seed = getattr(args, 'seed', 42)
        p_video = float(getattr(args, 'prob', 0.5))  # probability of choosing VIDEO step

        # Configure DataPrefetcher with conservative defaults for video batches
        prefetch_buffer_size = getattr(args, 'prefetch_buffer_size', 6)
        initial_buffer_size = getattr(args, 'initial_buffer_size', 1)
        progressive_fill = getattr(args, 'progressive_fill', True)
        requested_img_prefetch = getattr(args, 'image_prefetch_buffer_size', None)
        requested_vid_prefetch = getattr(args, 'video_prefetch_buffer_size', None)
        requested_img_initial = getattr(args, 'image_initial_buffer_size', None)
        requested_vid_initial = getattr(args, 'video_initial_buffer_size', None)

        resolved_img_prefetch = max(1, requested_img_prefetch or prefetch_buffer_size)
        if requested_vid_prefetch is not None:
            resolved_vid_prefetch = max(1, requested_vid_prefetch)
        else:
            resolved_vid_prefetch = max(1, min(prefetch_buffer_size, 2))

        resolved_img_initial = min(max(1, requested_img_initial or initial_buffer_size), resolved_img_prefetch)
        if requested_vid_initial is not None:
            resolved_vid_initial = min(max(1, requested_vid_initial), resolved_vid_prefetch)
        else:
            resolved_vid_initial = min(1, resolved_vid_prefetch)

        print('[INFO] Using Progressive DataPrefetcher with separate buffers:')
        print(f'       Image buffer init {resolved_img_initial}/{resolved_img_prefetch}')
        print(f'       Video buffer init {resolved_vid_initial}/{resolved_vid_prefetch} (cap lowered to protect VRAM)')
        if progressive_fill:
            print('[INFO] Progressive filling enabled - buffers continue growing asynchronously')

        prefetcher = DataPrefetcher(
            dataloader_img=dataloader_img,
            dataloader_vid=dataloader_vid,
            device=accelerator.device,
            prefetch_buffer_size=prefetch_buffer_size,
            initial_buffer_size=initial_buffer_size,
            progressive_fill=progressive_fill,
            image_prefetch_buffer_size=resolved_img_prefetch,
            video_prefetch_buffer_size=resolved_vid_prefetch,
            image_initial_buffer_size=resolved_img_initial,
            video_initial_buffer_size=resolved_vid_initial,
            debug_prefetch=getattr(args, 'prefetch_debug', False)
        )

        for epoch_id in range(resume_epoch, num_epochs):
            epoch_loss = 0.0
            num_batches = 0

            # Per-epoch deterministic generator for the domain coin flip
            # (Rank 0 samples and broadcasts the choice each step.)
            gen = torch.Generator(device=accelerator.device)

            # Reset prefetcher for new epoch
            if epoch_id > resume_epoch:
                prefetcher.reset_iterators()

            # Progress bar with correct resumed position
            skip_steps = resume_step_in_epoch if epoch_id == resume_epoch and global_step > 0 else 0
            pbar = tqdm(
                range(steps_per_epoch),
                total=steps_per_epoch,
                initial=skip_steps,
                desc=f"Step {global_step}/{total_steps}",
                disable=not accelerator.is_local_main_process,
                ncols=120
            )

            for step_in_epoch in pbar:
                gen.manual_seed(base_seed + step_in_epoch*steps_per_epoch + epoch_id)
                # 1) Decide domain (same for all ranks)
                if torch.distributed.is_initialized():
                    if accelerator.process_index == 0:
                        # sample Bernoulli(p_video) using the per-epoch generator
                        # torch.rand returns [0,1); < p_video => video
                        r = torch.rand(1, generator=gen, device=accelerator.device)
                        domain_flag = torch.tensor([1 if r.item() < p_video else 0],
                                                device=accelerator.device, dtype=torch.int)
                    else:
                        domain_flag = torch.empty(1, device=accelerator.device, dtype=torch.int)
                    torch.distributed.broadcast(domain_flag, src=0)
                    is_video = bool(domain_flag.item())
                else:
                    # r = torch.rand(1, generator=gen)
                    r = torch.rand(1, generator=gen, device=accelerator.device)
                    is_video = bool(r.item() < p_video)

                # 2) Fetch batch from the prefetcher (already handles iterator reset and prefetching)
                data = prefetcher.get_next_batch(is_video)

                # If we're resuming mid-epoch, *burn* batches to align iterators and RNG state,
                # but skip the compute so we land at the exact step.
                if epoch_id == resume_epoch and step_in_epoch < skip_steps:
                    continue

                # 3) Train step
                with accelerator.accumulate(model):
                    optimizer.zero_grad()
                    loss = model(data)

                    accelerator.backward(loss)

                    # PCGrad: save + project only on the synchronized microstep
                    if gradient_buffer is not None and accelerator.sync_gradients:
                        batch_type = "video" if is_video else "image"
                        gradient_buffer.save_grad(model, accelerator, batch_type)
                        if getattr(args, "grad_orthog", False):
                            gradient_buffer.apply_gradient_orthogonalization(
                                model, accelerator,
                                average=getattr(args, "average_gradients_for_orthog", True)
                            )

                    optimizer.step()
                    scheduler.step()

                    model_logger.on_step_end(accelerator, model, save_steps)

                    # Logging (main process only)
                    if accelerator.is_main_process:
                        current_lr = optimizer.param_groups[0]['lr']
                        trainable_params = (model.module.trainable_modules()
                                            if hasattr(model, 'module') else model.trainable_modules())
                        grad_norm = accelerator.clip_grad_norm_(trainable_params, max_norm=1e9)
                        log_dict = {
                            "train_loss": float(loss.item()),
                            "learning_rate": float(current_lr),
                            "grad_norm": float(grad_norm),
                            "global_step": int(global_step),
                            "batch_domain": "video" if is_video else "image",
                        }
                        if getattr(args, "gradient_check", False):
                            if is_video:
                                log_dict["grad_norm_video"] = float(grad_norm)
                            else:
                                log_dict["grad_norm_image"] = float(grad_norm)
                        wandb.log(log_dict, commit=False)

                    accelerator.wait_for_everyone()

                    epoch_loss += loss.item()
                    num_batches += 1
                    global_step += 1

                    if gradient_buffer is not None and global_step % alignment_interval == 0:
                        alignment_val = gradient_buffer.compute_alignment()
                        val = alignment_val if alignment_val is not None else float('nan')
                        tensor = torch.tensor([val], device=accelerator.device, dtype=torch.float32)
                        gathered = accelerator.gather(tensor)
                        if accelerator.is_main_process:
                            vals = [v.item() for v in gathered if not math.isnan(v.item())]
                            if vals:
                                avg_alignment = sum(vals) / len(vals)
                                print(f"[ALIGN][hard][step={global_step}] cos={avg_alignment:.6f}")
                                wandb.log({"grad_alignment_cos": avg_alignment, "global_step": global_step}, commit=False)

                    if accelerator.is_local_main_process:
                        pbar.set_description(f"Step {global_step}/{total_steps}")
                        pbar.set_postfix({'loss': f'{loss.item():.4f}', 'dom': 'V' if is_video else 'I'})

                    accelerator.wait_for_everyone()

            # Epoch end
            if accelerator.is_main_process:
                avg_epoch_loss = (epoch_loss / max(1, num_batches))
                wandb.log({"avg_epoch_loss": float(avg_epoch_loss), "epoch": int(epoch_id)})

            if save_steps is None:
                model_logger.on_epoch_end(accelerator, model, epoch_id)

            # Reset resume offset after the first resumed epoch
            resume_step_in_epoch = 0

        model_logger.on_training_end(accelerator, model, save_steps)

        if accelerator.is_main_process:
            wandb.finish()
        # -------------------- END HARD SWITCH TRAINING --------------------



def launch_data_process_task(model: DiffusionTrainingModule, dataset, output_path="./models"):
    """Preprocess and cache dataset for faster training.

    Processes each data sample through model.forward_preprocess() and saves to disk.
    """
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0])
    accelerator = Accelerator()
    model, dataloader = accelerator.prepare(model, dataloader)
    os.makedirs(os.path.join(output_path, "data_cache"), exist_ok=True)

    for data_id, data in enumerate(tqdm(dataloader)):
        with torch.no_grad():
            inputs = model.forward_preprocess(data)
            inputs = {key: inputs[key] for key in model.model_input_keys if key in inputs}
            torch.save(inputs, os.path.join(output_path, "data_cache", f"{data_id}.pth"))
