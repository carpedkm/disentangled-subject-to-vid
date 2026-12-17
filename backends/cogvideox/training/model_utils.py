import math
from collections import deque
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Blip2Model, Blip2Processor


class GradientConflictTracker:
    """Keeps a short history of gradients for image/video batches to compute cosine conflicts."""

    def __init__(self, max_history: int = 5):
        self.max_history = max_history
        self.image_gradients = []
        self.video_gradients = []

    def store_gradients(
        self,
        model: nn.Module,
        is_image_batch: bool,
        flat_tensor: Optional[torch.Tensor] = None,
    ) -> None:
        """Clone gradients to CPU immediately to track history without holding GPU memory."""
        if flat_tensor is not None:
            all_grads = flat_tensor.detach().cpu().reshape(-1)
        else:
            gradients = []
            for _, param in model.named_parameters():
                if param.grad is not None:
                    gradients.append(param.grad.detach().cpu().flatten())

            if not gradients:
                return

            all_grads = torch.cat(gradients)
        bucket = self.image_gradients if is_image_batch else self.video_gradients
        bucket.append(all_grads)

        # Keep small queue so comparison stays cheap.
        max_len = self.max_history if is_image_batch else 1
        if len(bucket) > max_len:
            bucket.pop(0)

    def calculate_conflict(self) -> float:
        """Average cosine similarity between image/video gradient histories."""
        if not self.image_gradients or not self.video_gradients:
            return 0.0

        conflicts = []
        for img_grad in self.image_gradients:
            for vid_grad in self.video_gradients:
                dot = torch.sum(img_grad * vid_grad)
                denom = torch.norm(img_grad) * torch.norm(vid_grad)
                if denom > 0:
                    conflicts.append((dot / denom).item())
        return float(np.mean(conflicts)) if conflicts else 0.0

    def reset(self) -> None:
        self.image_gradients = []
        self.video_gradients = []


class PCGradBuffer:
    """Stores flattened grads per modality and applies PCGrad-style orthogonalization."""

    def __init__(self, max_size: int = 8, eps: float = 1e-12, force_full_orthog: bool = False):
        self.buffers = {"image": deque(maxlen=max_size), "video": deque(maxlen=max_size)}
        self.param_refs = None
        self.param_shapes = None
        self._numels = None
        self.param_slices = {}
        self.total_numel = 0
        self.eps = eps
        self.force_full_orthog = force_full_orthog
        self.last_type: Optional[str] = None

    def _collect_params(self, model: nn.Module):
        params = []
        shapes = []
        numels = []
        slices = {}
        offset = 0
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            params.append(p)
            shapes.append(p.shape)
            n = p.numel()
            numels.append(n)
            slices[name] = (offset, offset + n)
            offset += n
        self.param_refs = params
        self.param_shapes = shapes
        self._numels = numels
        self.param_slices = slices
        self.total_numel = offset

    def _flatten_grads(self, model: nn.Module) -> torch.Tensor:
        if self.param_refs is None or self.param_shapes is None:
            self._collect_params(model)
        flats = []
        for param in self.param_refs:
            grad = param.grad
            if grad is None:
                flats.append(torch.zeros(param.numel(), device=param.device, dtype=torch.float32))
            else:
                flats.append(grad.detach().to(torch.float32).reshape(-1))
        return torch.cat(flats, dim=0)

    def _set_grads_from_flat(self, model: nn.Module, flat: torch.Tensor):
        if self.param_refs is None or self.param_shapes is None:
            self._collect_params(model)
        idx = 0
        for param in self.param_refs:
            n = param.numel()
            grad_slice = (
                flat[idx : idx + n]
                .to(
                    device=param.device,
                    dtype=(param.grad.dtype if param.grad is not None else param.dtype),
                )
                .view_as(param)
            )
            if param.grad is None:
                param.grad = grad_slice
            else:
                param.grad.copy_(grad_slice)
            idx += n

    def save_grad(self, model: nn.Module, accelerator, batch_type: str):
        base = accelerator.unwrap_model(model) if hasattr(accelerator, "unwrap_model") else model
        if self.param_refs is None:
            self._collect_params(base)
        flat = self._flatten_grads(base).detach().cpu()
        self.buffers[batch_type].append(flat)
        self.last_type = batch_type

    def save_pre_sync_flat_tensor(self, flat_tensor: torch.Tensor, batch_type: str):
        if flat_tensor is None:
            return
        self.buffers[batch_type].append(flat_tensor.detach().cpu())
        self.last_type = batch_type

    def has_both_domains(self) -> bool:
        return len(self.buffers["image"]) > 0 and len(self.buffers["video"]) > 0

    def _mean_ref(self, domain: str, device: torch.device) -> Optional[torch.Tensor]:
        queue = self.buffers.get(domain)
        if not queue:
            return None
        stacked = torch.stack(list(queue), dim=0)
        return stacked.mean(dim=0).to(device=device)

    def compute_alignment(self) -> Optional[float]:
        if not self.has_both_domains():
            return None
        img = self._mean_ref("image", torch.device("cpu"))
        vid = self._mean_ref("video", torch.device("cpu"))
        if img is None or vid is None:
            return None
        denom = img.norm() * vid.norm()
        if denom.item() == 0:
            return None
        return float(torch.dot(img, vid) / denom)

    def apply_gradient_orthogonalization(
        self,
        model: nn.Module,
        accelerator,
        average: bool = True,
        current_flat: Optional[torch.Tensor] = None,
    ):
        if self.last_type is None:
            return
        base = accelerator.unwrap_model(model) if hasattr(accelerator, "unwrap_model") else model
        if current_flat is None:
            current_flat = self._flatten_grads(base)
        device = current_flat.device
        current_type = self.last_type
        opposite_type = "video" if current_type == "image" else "image"
        refs = []
        opposite_mean = self._mean_ref(opposite_type, device)
        if opposite_mean is not None:
            refs.append(opposite_mean)
        if average:
            same_mean = self._mean_ref(current_type, device)
            if same_mean is not None:
                refs.append(same_mean)
        if not refs:
            return
        updated = current_flat
        for ref in refs:
            dot = torch.dot(updated, ref)
            denom = torch.dot(ref, ref).clamp_min(self.eps)
            if self.force_full_orthog:
                if dot.abs() > self.eps:
                    updated = updated - (dot / denom) * ref
            else:
                if dot < 0:
                    updated = updated - (dot / denom) * ref
        self._set_grads_from_flat(base, updated)


class ZeroConv1D(nn.Module):
    """1x1 conv with zero init used to add learnable perturbations."""

    def __init__(self, in_dim: int = 512, out_dim: int = 4096):
        super().__init__()
        self.zero_conv = nn.Conv1d(in_channels=in_dim, out_channels=out_dim, kernel_size=1)
        nn.init.zeros_(self.zero_conv.weight)
        nn.init.zeros_(self.zero_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.zero_conv(x)


class SequenceAligner(nn.Module):
    """Interpolates CLIP token embeddings to match T5 length."""

    def __init__(self, clip_seq_len: int = 77, t5_seq_len: int = 226):
        super().__init__()
        self.clip_seq_len = clip_seq_len
        self.t5_seq_len = t5_seq_len

    def forward(self, clip_features: torch.Tensor) -> torch.Tensor:
        aligned = F.interpolate(clip_features.transpose(1, 2), size=self.t5_seq_len, mode="linear")
        return aligned.transpose(1, 2)


class SkipProjectionLayer(nn.Module):
    """Linear projection with residual connection."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.projection = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.projection(x)


class ReduceProjectionLayer(nn.Module):
    """Plain linear projection helper."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.projection = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)


class ProjectionLayer(nn.Module):
    """Alias for clarity; behaves like ReduceProjectionLayer."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.projection = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)


class PerceiverCrossAttention(nn.Module):
    """Projects vision embeddings into transformer hidden states via cross-attention."""

    def __init__(self, dim: int = 3072, dim_head: int = 128, heads: int = 16, kv_dim: Optional[int] = 2048):
        super().__init__()
        self.scale = dim_head**-0.5
        self.dim_head = dim_head
        self.heads = heads
        inner_dim = dim_head * heads

        self.norm1 = nn.LayerNorm(dim if kv_dim is None else kv_dim)
        self.norm2 = nn.LayerNorm(dim)
        self.to_q_ = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv_ = nn.Linear(dim if kv_dim is None else kv_dim, inner_dim * 2, bias=False)
        self.to_out_ = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, image_embeds: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        image_embeds = self.norm1(image_embeds)
        hidden_states = self.norm2(hidden_states)

        batch_size, seq_len, _ = hidden_states.shape
        query = self.to_q_(hidden_states)
        key, value = self.to_kv_(image_embeds).chunk(2, dim=-1)

        def reshape(x: torch.Tensor) -> torch.Tensor:
            return x.reshape(x.size(0), -1, self.heads, self.dim_head).transpose(1, 2)

        query = reshape(query)
        key = reshape(key)
        value = reshape(value)

        scale = 1 / math.sqrt(math.sqrt(self.dim_head))
        weight = (query * scale) @ (key * scale).transpose(-2, -1)
        weight = torch.softmax(weight.float(), dim=-1).type(weight.dtype)

        out = weight @ value
        out = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        return self.to_out_(out)


class QFormerAligner(nn.Module):
    """BLIP-2 Q-Former wrapper that maps vision features to transformer width."""

    def __init__(self, model_name: str = "Salesforce/blip2-opt-2.7b"):
        super().__init__()
        self.processor = Blip2Processor.from_pretrained(model_name)
        self.model = Blip2Model.from_pretrained(model_name)
        self.qformer = self.model.qformer
        self.fc = nn.Linear(768, 3072)

    def forward(self, image_feature: torch.Tensor) -> torch.Tensor:
        pixel_values = self.processor.image_processor(image_feature.float(), return_tensors="pt")[
            "pixel_values"
        ]
        device = next(self.model.parameters()).device
        pixel_values = pixel_values.to(device)
        with torch.no_grad():
            vision_outputs = self.model.vision_model(pixel_values)
            image_embeds = vision_outputs.last_hidden_state

        batch_size = image_embeds.shape[0]
        query_tokens = self.model.query_tokens.expand(batch_size, -1, -1)

        qformer_outputs = self.qformer(query_embeds=query_tokens, encoder_hidden_states=image_embeds)
        qformer_features = qformer_outputs.last_hidden_state
        qformer_features = self.fc(qformer_features)
        return qformer_features.bfloat16()
