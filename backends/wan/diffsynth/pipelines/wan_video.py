import torch, warnings, glob, os, types
import numpy as np
from PIL import Image
from einops import repeat, reduce
from typing import Optional, Union
from dataclasses import dataclass
from modelscope import snapshot_download
from einops import rearrange
import numpy as np
from PIL import Image
from tqdm import tqdm
from typing import Optional
from typing_extensions import Literal

from ..utils import BasePipeline, ModelConfig, PipelineUnit, PipelineUnitRunner
from ..models import ModelManager, load_state_dict
from ..models.wan_video_dit import WanModel, RMSNorm, sinusoidal_embedding_1d
from ..models.wan_video_text_encoder import WanTextEncoder, T5RelativeEmbedding, T5LayerNorm
from ..models.wan_video_vae import WanVideoVAE, RMS_norm, CausalConv3d, Upsample
from ..models.wan_video_image_encoder import WanImageEncoder
from ..models.wan_video_vace import VaceWanModel
from ..models.wan_video_motion_controller import WanMotionControllerModel
from ..schedulers.flow_match import FlowMatchScheduler
from ..prompters import WanPrompter
from ..vram_management import enable_vram_management, AutoWrappedModule, AutoWrappedLinear, WanAutoCastLayerNorm
from ..lora import GeneralLoRALoader

class Argument_Store:
    def __init__(self):
        self.original_i2v_condition = False
        self.pefix = False
        self.image_drop = False


class WanVideoPipeline(BasePipeline):

    def __init__(self, device="cuda", torch_dtype=torch.bfloat16, tokenizer_path=None):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16, time_division_factor=4, time_division_remainder=1
        )
        self.scheduler = FlowMatchScheduler(shift=5, sigma_min=0.0, extra_one_step=True)
        self.prompter = WanPrompter(tokenizer_path=tokenizer_path)
        self.text_encoder: WanTextEncoder = None
        self.image_encoder: WanImageEncoder = None
        self.dit: WanModel = None
        self.dit2: WanModel = None
        self.vae: WanVideoVAE = None
        self.motion_controller: WanMotionControllerModel = None
        self.vace: VaceWanModel = None
        self.in_iteration_models = ("dit", "motion_controller", "vace")
        self.in_iteration_models_2 = ("dit2", "motion_controller", "vace")
        self.keep_text_encoder_on_cpu = False
        self.unit_runner = PipelineUnitRunner()
        self.units = [
            # WanVideoUnit_ShapeChecker(),
            WanVideoUnit_NoiseInitializer(),
            WanVideoUnit_InputVideoEmbedder(),
            WanVideoUnit_PromptEmbedder(),
            WanVideoUnit_ImageEmbedderCLIP(),
            WanVideoUnit_CustomImageEmbedderVAE(), # fixed
            WanVideoUnit_ImageEmbedderFused(),
            WanVideoUnit_UnifiedSequenceParallel(),
            WanVideoUnit_TeaCache(),
            WanVideoUnit_CfgMerger(),
        ]
        self.model_fn = model_fn_wan_video


    def load_lora(self, module, path, alpha=1):
        loader = GeneralLoRALoader(torch_dtype=self.torch_dtype, device=self.device)
        lora = load_state_dict(path, torch_dtype=self.torch_dtype, device=self.device)
        loader.load(module, lora, alpha=alpha)
        adapter_state = {
            name: param
            for name, param in lora.items()
            if ".lora_A." not in name and ".lora_B." not in name
        }
        if adapter_state:
            incompatible = module.load_state_dict(adapter_state, strict=False)
            loaded = len(adapter_state) - len(incompatible.unexpected_keys)
            print(f"{loaded} non-LoRA adapter tensors are loaded.")


    def training_loss(self, args, **inputs):
        max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * self.scheduler.num_train_timesteps)
        min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * self.scheduler.num_train_timesteps)
        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))

        # Check if scheduler.timesteps is set up for training (compatibility check)
        if hasattr(self.scheduler, 'timesteps') and len(self.scheduler.timesteps) > 0:
            # If timesteps array is small (inference mode), use timestep_id directly as timestep value
            if len(self.scheduler.timesteps) < self.scheduler.num_train_timesteps:
                # Direct timestep value for training
                timestep = timestep_id.to(dtype=self.torch_dtype, device=self.device)
            else:
                # Original behavior - use as index (for compatibility with previous settings)
                timestep = self.scheduler.timesteps[timestep_id].to(dtype=self.torch_dtype, device=self.device)
        else:
            # Fallback: use timestep_id directly
            timestep = timestep_id.to(dtype=self.torch_dtype, device=self.device)
        first_frame = False
        latents = self.scheduler.add_noise(inputs["input_latents"], inputs["noise"], timestep)
        if inputs.get("first_frame_latents") is not None:
            # Keep the reference frame clean when TI2V fuses image latents.
            # latents[:, :, 0:1] = inputs["first_frame_latents"]
            # concatenate on axis 2 with first_frame_latent
            latents = torch.concat((inputs["first_frame_latents"], latents), dim=2)
            first_frame = True
        else:
            first_frame = False
        inputs["latents"] = latents
        training_target = self.scheduler.training_target(inputs["input_latents"], inputs["noise"], timestep)

        noise_pred = self.model_fn(args, **inputs, timestep=timestep, first_frame=first_frame)

        if inputs.get("first_frame_latents") is not None:
            # Exclude reference frame from loss; only score video latents.
            print('[INFO] shape of the noise_pred:', noise_pred.shape, 'shape of training_target:', training_target.shape)
            print('[INFO] Num of frames used for loss calculation:', noise_pred.shape[2]-1)
            loss = torch.nn.functional.mse_loss(
                noise_pred[:, :, 1:].float(),
                training_target.float(),
            )
        else:
            loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        loss = loss * self.scheduler.training_weight(timestep)
        return loss


    def enable_vram_management(self, num_persistent_param_in_dit=None, vram_limit=None, vram_buffer=0.5):
        self.vram_management_enabled = True
        if num_persistent_param_in_dit is not None:
            vram_limit = None
        else:
            if vram_limit is None:
                vram_limit = self.get_vram()
            vram_limit = vram_limit - vram_buffer
        if self.text_encoder is not None:
            dtype = next(iter(self.text_encoder.parameters())).dtype
            enable_vram_management(
                self.text_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Embedding: AutoWrappedModule,
                    T5RelativeEmbedding: AutoWrappedModule,
                    T5LayerNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.dit is not None:
            dtype = next(iter(self.dit.parameters())).dtype
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.dit,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: WanAutoCastLayerNorm,
                    RMSNorm: AutoWrappedModule,
                    torch.nn.Conv2d: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                max_num_param=num_persistent_param_in_dit,
                overflow_module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.dit2 is not None:
            dtype = next(iter(self.dit2.parameters())).dtype
            device = "cpu" if vram_limit is not None else self.device
            enable_vram_management(
                self.dit2,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv3d: AutoWrappedModule,
                    torch.nn.LayerNorm: WanAutoCastLayerNorm,
                    RMSNorm: AutoWrappedModule,
                    torch.nn.Conv2d: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                max_num_param=num_persistent_param_in_dit,
                overflow_module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
                vram_limit=vram_limit,
            )
        if self.vae is not None:
            dtype = next(iter(self.vae.parameters())).dtype
            enable_vram_management(
                self.vae,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    RMS_norm: AutoWrappedModule,
                    CausalConv3d: AutoWrappedModule,
                    Upsample: AutoWrappedModule,
                    torch.nn.SiLU: AutoWrappedModule,
                    torch.nn.Dropout: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device=self.device,
                    computation_dtype=self.torch_dtype,
                    computation_device=self.device,
                ),
            )
        if self.image_encoder is not None:
            dtype = next(iter(self.image_encoder.parameters())).dtype
            enable_vram_management(
                self.image_encoder,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                    torch.nn.Conv2d: AutoWrappedModule,
                    torch.nn.LayerNorm: AutoWrappedModule,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=dtype,
                    computation_device=self.device,
                ),
            )
        if self.motion_controller is not None:
            dtype = next(iter(self.motion_controller.parameters())).dtype
            enable_vram_management(
                self.motion_controller,
                module_map = {
                    torch.nn.Linear: AutoWrappedLinear,
                },
                module_config = dict(
                    offload_dtype=dtype,
                    offload_device="cpu",
                    onload_dtype=dtype,
                    onload_device="cpu",
                    computation_dtype=dtype,
                    computation_device=self.device,
                ),
            )


    def initialize_usp(self):
        import torch.distributed as dist
        from xfuser.core.distributed import initialize_model_parallel, init_distributed_environment
        dist.init_process_group(backend="nccl", init_method="env://")
        init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
        initialize_model_parallel(
            sequence_parallel_degree=dist.get_world_size(),
            ring_degree=1,
            ulysses_degree=dist.get_world_size(),
        )
        torch.cuda.set_device(dist.get_rank())


    def enable_usp(self):
        from xfuser.core.distributed import get_sequence_parallel_world_size
        from ..distributed.xdit_context_parallel import usp_attn_forward, usp_dit_forward

        for block in self.dit.blocks:
            block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
        self.dit.forward = types.MethodType(usp_dit_forward, self.dit)
        if self.dit2 is not None:
            for block in self.dit2.blocks:
                block.self_attn.forward = types.MethodType(usp_attn_forward, block.self_attn)
            self.dit2.forward = types.MethodType(usp_dit_forward, self.dit2)
        self.sp_size = get_sequence_parallel_world_size()
        self.use_unified_sequence_parallel = True


    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = "cuda",
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/*"),
        redirect_common_files: bool = True,
        use_usp=False,
    ):
        # Redirect model path
        if redirect_common_files:
            redirect_dict = {
                "models_t5_umt5-xxl-enc-bf16.pth": "Wan-AI/Wan2.1-T2V-1.3B",
                "Wan2.1_VAE.pth": "Wan-AI/Wan2.1-T2V-1.3B",
                "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth": "Wan-AI/Wan2.1-I2V-14B-480P",
            }
            for model_config in model_configs:
                if model_config.origin_file_pattern is None or model_config.model_id is None:
                    continue
                if model_config.origin_file_pattern in redirect_dict and model_config.model_id != redirect_dict[model_config.origin_file_pattern]:
                    print(f"To avoid repeatedly downloading model files, ({model_config.model_id}, {model_config.origin_file_pattern}) is redirected to ({redirect_dict[model_config.origin_file_pattern]}, {model_config.origin_file_pattern}). You can use `redirect_common_files=False` to disable file redirection.")
                    model_config.model_id = redirect_dict[model_config.origin_file_pattern]

        # Initialize pipeline
        pipe = WanVideoPipeline(device=device, torch_dtype=torch_dtype)
        if use_usp: pipe.initialize_usp()

        # Download and load models
        model_manager = ModelManager()
        for model_config in model_configs:
            model_config.download_if_necessary(use_usp=use_usp)
            model_manager.load_model(
                model_config.path,
                device=model_config.offload_device or device,
                torch_dtype=model_config.offload_dtype or torch_dtype
            )

        # Load models
        print(f"[DEBUG] Available models in model_manager: {list(set(model_manager.model_name))}")

        pipe.text_encoder = model_manager.fetch_model("wan_video_text_encoder")
        if pipe.text_encoder is None:
            print(f"[WARNING] Failed to fetch text_encoder from model_manager")
            print(f"[DEBUG] All loaded model names: {model_manager.model_name}")

        dit = model_manager.fetch_model("wan_video_dit")  # Removed index=2 which causes IndexError
        if isinstance(dit, list):
            pipe.dit, pipe.dit2 = dit
        else:
            pipe.dit = dit
        pipe.vae = model_manager.fetch_model("wan_video_vae")
        pipe.image_encoder = model_manager.fetch_model("wan_video_image_encoder")
        pipe.motion_controller = model_manager.fetch_model("wan_video_motion_controller")
        pipe.vace = model_manager.fetch_model("wan_video_vace")

        # Size division factor
        if pipe.vae is not None:
            pipe.height_division_factor = pipe.vae.upsampling_factor * 2
            pipe.width_division_factor = pipe.vae.upsampling_factor * 2

        # Initialize tokenizer
        tokenizer_config.download_if_necessary(use_usp=use_usp)
        pipe.prompter.fetch_models(pipe.text_encoder)
        pipe.prompter.fetch_tokenizer(tokenizer_config.path)

        # Unified Sequence Parallel
        if use_usp: pipe.enable_usp()
        return pipe


    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str,
        negative_prompt: Optional[str] = "",
        # Image-to-video
        input_image: Optional[Image.Image] = None,
        precomputed_clip_feature: Optional[torch.Tensor] = None,
        precomputed_y: Optional[torch.Tensor] = None,
        precomputed_reference_latents: Optional[torch.Tensor] = None,
        # First-last-frame-to-video
        end_image: Optional[Image.Image] = None,
        # Video-to-video
        input_video: Optional[list[Image.Image]] = None,
        denoising_strength: Optional[float] = 1.0,
        # ControlNet
        control_video: Optional[list[Image.Image]] = None,
        reference_image: Optional[Image.Image] = None,
        # Camera control
        camera_control_direction: Optional[Literal["Left", "Right", "Up", "Down", "LeftUp", "LeftDown", "RightUp", "RightDown"]] = None,
        camera_control_speed: Optional[float] = 1/54,
        camera_control_origin: Optional[tuple] = (0, 0.532139961, 0.946026558, 0.5, 0.5, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0),
        # VACE
        vace_video: Optional[list[Image.Image]] = None,
        vace_video_mask: Optional[Image.Image] = None,
        vace_reference_image: Optional[Image.Image] = None,
        vace_scale: Optional[float] = 1.0,
        # Randomness
        seed: Optional[int] = None,
        rand_device: Optional[str] = "cpu",
        # Shape
        height: Optional[int] = 480,
        width: Optional[int] = 832,
        num_frames=81,
        # Classifier-free guidance
        cfg_scale: Optional[float] = 5.0,
        cfg_merge: Optional[bool] = False,
        phantom_cfg: Optional[bool] = False,
        image_cfg_scale: Optional[float] = None,
        text_cfg_scale: Optional[float] = None,
        # Boundary
        switch_DiT_boundary: Optional[float] = 0.875,
        # Scheduler
        num_inference_steps: Optional[int] = 50,
        sigma_shift: Optional[float] = 5.0,
        # Speed control
        motion_bucket_id: Optional[int] = None,
        # VAE tiling
        tiled: Optional[bool] = True,
        tile_size: Optional[tuple[int, int]] = (30, 52),
        tile_stride: Optional[tuple[int, int]] = (15, 26),
        # Sliding window
        sliding_window_size: Optional[int] = None,
        sliding_window_stride: Optional[int] = None,
        # Teacache
        tea_cache_l1_thresh: Optional[float] = None,
        tea_cache_model_id: Optional[str] = "",
        # Original I2V condition
        original_i2v_condition: Optional[bool] = False,
        # progress_bar
        progress_bar_cmd=tqdm,
    ):
        print('[INFO] Inference started.')
        print('>> Original I2V condition:', original_i2v_condition)
        if phantom_cfg and cfg_merge:
            warnings.warn("phantom_cfg uses explicit multi-pass guidance; disabling cfg_merge.")
            cfg_merge = False
        image_cfg_scale = cfg_scale if image_cfg_scale is None else image_cfg_scale
        text_cfg_scale = cfg_scale if text_cfg_scale is None else text_cfg_scale
        force_negative_prompt = phantom_cfg and (image_cfg_scale != 1.0 or text_cfg_scale != 1.0)
        if phantom_cfg:
            print(f'>> Phantom CFG: image_cfg_scale={image_cfg_scale}, text_cfg_scale={text_cfg_scale}')
        args_ = Argument_Store()
        args_.original_i2v_condition = original_i2v_condition
        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength, shift=sigma_shift)

        # Inputs
        inputs_posi = {
            "prompt": prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh, "tea_cache_model_id": tea_cache_model_id, "num_inference_steps": num_inference_steps,
        }
        inputs_shared = {
            "input_image": input_image,
            "end_image": end_image,
            "clip_feature": precomputed_clip_feature,
            "y": precomputed_y,
            "reference_latents": precomputed_reference_latents,
            "input_video": input_video, "denoising_strength": denoising_strength,
            "control_video": control_video, "reference_image": reference_image,
            "camera_control_direction": camera_control_direction, "camera_control_speed": camera_control_speed, "camera_control_origin": camera_control_origin,
            "vace_video": vace_video, "vace_video_mask": vace_video_mask, "vace_reference_image": vace_reference_image, "vace_scale": vace_scale,
            "seed": seed, "rand_device": rand_device,
            "height": height, "width": width, "num_frames": num_frames,
            "cfg_scale": cfg_scale, "cfg_merge": cfg_merge,
            "force_negative_prompt": force_negative_prompt,
            "sigma_shift": sigma_shift,
            "motion_bucket_id": motion_bucket_id,
            "tiled": tiled, "tile_size": tile_size, "tile_stride": tile_stride,
            "sliding_window_size": sliding_window_size, "sliding_window_stride": sliding_window_stride,
        }

        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        has_first_frame = "first_frame_latents" in inputs_shared
        has_native_first_frame_condition = has_first_frame and torch.is_tensor(inputs_shared.get("first_frame_latents"))
        if phantom_cfg and has_native_first_frame_condition:
            print(">> Phantom CFG native TI2V first-frame decoupling enabled.")
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            # Switch DiT if necessary
            if timestep.item() < switch_DiT_boundary * self.scheduler.num_train_timesteps and self.dit2 is not None and not models["dit"] is self.dit2:
                self.load_models_to_device(self.in_iteration_models_2)
                models["dit"] = self.dit2

            # Timestep
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            # args = {}
            # args["original_i2v_condition"] = False
            # Inference
            model_inputs_shared = inputs_shared
            if has_first_frame:
                model_inputs_shared = dict(inputs_shared)
                first_frame_latents = inputs_shared["first_frame_latents"]
                if (
                    first_frame_latents.device != inputs_shared["latents"].device
                    or first_frame_latents.dtype != inputs_shared["latents"].dtype
                ):
                    first_frame_latents = first_frame_latents.to(
                        device=inputs_shared["latents"].device,
                        dtype=inputs_shared["latents"].dtype,
                    )
                model_inputs_shared["latents"] = torch.concat(
                    (first_frame_latents, inputs_shared["latents"]),
                    dim=2,
                )
            args_.image_drop = False
            noise_pred_posi = self.model_fn(
                args_,
                **models,
                **model_inputs_shared,
                **inputs_posi,
                timestep=timestep,
                first_frame=has_first_frame,
            )
            use_guidance = cfg_scale != 1.0 or (phantom_cfg and (image_cfg_scale != 1.0 or text_cfg_scale != 1.0))
            has_reference_condition = any(
                torch.is_tensor(model_inputs_shared.get(name))
                for name in ("y", "clip_feature", "reference_latents")
            )
            if use_guidance:
                if phantom_cfg and has_native_first_frame_condition:
                    model_inputs_no_ref = dict(inputs_shared)
                    model_inputs_no_ref["latents"] = inputs_shared["latents"]
                    model_inputs_no_ref.pop("first_frame_latents", None)
                    model_inputs_no_ref.pop("fuse_vae_embedding_in_latents", None)
                    for name in ("y", "clip_feature", "reference_latents"):
                        tensor = model_inputs_no_ref.get(name)
                        if torch.is_tensor(tensor):
                            model_inputs_no_ref[name] = torch.zeros_like(tensor)
                    args_.image_drop = False
                    noise_pred_no_ref = self.model_fn(
                        args_,
                        **models,
                        **model_inputs_no_ref,
                        **inputs_nega,
                        timestep=timestep,
                        first_frame=False,
                    )
                    noise_pred_posi_video = noise_pred_posi[:, :, 1:]
                    if image_cfg_scale == text_cfg_scale:
                        noise_pred = noise_pred_no_ref + text_cfg_scale * (noise_pred_posi_video - noise_pred_no_ref)
                    else:
                        args_.image_drop = False
                        noise_pred_ref_only = self.model_fn(
                            args_,
                            **models,
                            **model_inputs_shared,
                            **inputs_nega,
                            timestep=timestep,
                            first_frame=True,
                        )
                        noise_pred_ref_only = noise_pred_ref_only[:, :, 1:]
                        noise_pred = (
                            noise_pred_no_ref
                            + image_cfg_scale * (noise_pred_ref_only - noise_pred_no_ref)
                            + text_cfg_scale * (noise_pred_posi_video - noise_pred_ref_only)
                        )
                elif phantom_cfg and not has_first_frame and has_reference_condition:
                    model_inputs_no_ref = dict(model_inputs_shared)
                    for name in ("y", "clip_feature", "reference_latents"):
                        tensor = model_inputs_no_ref.get(name)
                        if torch.is_tensor(tensor):
                            model_inputs_no_ref[name] = torch.zeros_like(tensor)
                    args_.image_drop = False
                    noise_pred_no_ref = self.model_fn(
                        args_,
                        **models,
                        **model_inputs_no_ref,
                        **inputs_nega,
                        timestep=timestep,
                        first_frame=False,
                    )
                    if image_cfg_scale == text_cfg_scale:
                        noise_pred = noise_pred_no_ref + text_cfg_scale * (noise_pred_posi - noise_pred_no_ref)
                    else:
                        args_.image_drop = False
                        noise_pred_ref_only = self.model_fn(
                            args_,
                            **models,
                            **model_inputs_shared,
                            **inputs_nega,
                            timestep=timestep,
                            first_frame=False,
                        )
                        noise_pred = (
                            noise_pred_no_ref
                            + image_cfg_scale * (noise_pred_ref_only - noise_pred_no_ref)
                            + text_cfg_scale * (noise_pred_posi - noise_pred_ref_only)
                        )
                elif cfg_merge:
                    noise_pred_posi, noise_pred_nega = noise_pred_posi.chunk(2, dim=0)
                    if has_first_frame:
                        noise_pred_posi = noise_pred_posi[:, :, 1:]
                        noise_pred_nega = noise_pred_nega[:, :, 1:]
                    noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
                else:
                    # model_inputs_shared["latents"] =  model_inputs_shared["latents"][:,:,1:]
                    neg_first_frame = True
                    args_.image_drop = False
                    noise_pred_nega = self.model_fn(
                        args_,
                        **models,
                        **model_inputs_shared,
                        **inputs_nega,
                        timestep=timestep,
                        first_frame=neg_first_frame,
                    )
                    if has_first_frame:
                        noise_pred_posi = noise_pred_posi[:, :, 1:]
                        noise_pred_nega = noise_pred_nega[:, :, 1:]
                    noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                if has_first_frame:
                    noise_pred_posi = noise_pred_posi[:, :, 1:]
                noise_pred = noise_pred_posi

            # Scheduler
            inputs_shared["latents"] = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"])

        # VACE (TODO: remove it)
        if vace_reference_image is not None:
            inputs_shared["latents"] = inputs_shared["latents"][:, :, 1:]

        # Decode
        self.load_models_to_device(['vae'])
        video = self.vae.decode(inputs_shared["latents"], device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        video = self.vae_output_to_video(video)
        self.load_models_to_device([])

        return video



class WanVideoUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames):
        height, width, num_frames = pipe.check_resize_height_width(height, width, num_frames)
        return {"height": height, "width": width, "num_frames": num_frames}



class WanVideoUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("height", "width", "num_frames", "seed", "rand_device", "vace_reference_image", "input_video", "input_image"))

    def process(self, pipe: WanVideoPipeline, height, width, num_frames, seed, rand_device, vace_reference_image, input_video, input_image):
        length = (num_frames - 1) // 4 + 1
        batch_size = 1
        if pipe.scheduler.training:
            if isinstance(input_video, list):
                batch_size = len(input_video)
            elif torch.is_tensor(input_video) and input_video.dim() >= 5:
                batch_size = input_video.shape[0]
            elif isinstance(input_image, list):
                batch_size = len(input_image)
            elif torch.is_tensor(input_image) and input_image.dim() >= 5:
                batch_size = input_image.shape[0]
        shape = (batch_size, pipe.vae.model.z_dim, length, height // pipe.vae.upsampling_factor, width // pipe.vae.upsampling_factor)
        noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device)
        if vace_reference_image is not None:
            noise = torch.concat((noise[:, :, -1:], noise[:, :, :-1]), dim=2)
        return {"noise": noise}



class WanVideoUnit_InputVideoEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_video", "input_latents", "noise", "tiled", "tile_size", "tile_stride", "vace_reference_image"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_video, input_latents, noise, tiled, tile_size, tile_stride, vace_reference_image):
        # If we already have pre-computed latents (from replay), use them directly
        if input_latents is not None:
            if pipe.scheduler.training:
                return {"latents": noise, "input_latents": input_latents}
            else:
                latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
                return {"latents": latents}

        if input_video is None:
            return {"latents": noise}
        pipe.load_models_to_device(["vae"])
        if type(input_video) is list:
            # make it as one batch
            input_latents = []
            ##### image latent processing
            if type(input_video[0]) is torch.Tensor and input_video[0].shape[0] == 16: # if we load the latent directly , not using the image, and not video (image is already encoded -> then channel is 16 so 16 here)
                input_latents = torch.stack(input_video, dim=0) # making it B, C, T, H, W
            else:
                for vid in input_video:
                    ###### standard preprocessing
                    if type(vid) is not torch.Tensor:
                        vid = pipe.preprocess_video([vid])
                    # Handle different tensor shapes for video input
                    ###### replay videos
                    if vid.shape[1] != 3:  # [C, T, H, W] - replay videos - the stochastic video results in shape of T, C, H, W meaning that it would give shape[1] as 3
                        vid = vid.unsqueeze(0)  # Add batch dimension -> [1, C, T, H, W]
                    ###### standard unpaired video processing in stochastic training
                    elif vid.shape[0] != 1:  # Other cases that need reshaping  (stochastic)
                        vid = vid.permute(1,0,2,3).unsqueeze(0)
                    # pass to vae.encode the tensor of B, C, T, H, W
                    input_latent = pipe.vae.encode(vid.to(dtype=pipe.torch_dtype, device=pipe.device), device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
                    input_latents.append(input_latent)
                input_latents = torch.cat(input_latents, dim=0)
        elif type(input_video) is torch.Tensor:
            input_latents = pipe.vae.encode(input_video.to(dtype=pipe.torch_dtype, device=pipe.device), device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
        else:
            input_video = pipe.preprocess_video(input_video)
            input_latents = pipe.vae.encode(input_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
            # if vace_reference_image is not None:
            #     vace_reference_image = pipe.preprocess_video([vace_reference_image])
            #     vace_reference_latents = pipe.vae.encode(vace_reference_image, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
            #     input_latents = torch.concat([vace_reference_latents, input_latents], dim=2)
        if pipe.scheduler.training:
            return {"latents": noise, "input_latents": input_latents}
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
            return {"latents": latents}



class WanVideoUnit_PromptEmbedder(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt", "positive": "positive"},
            input_params_nega={"prompt": "negative_prompt", "positive": "positive"},
            onload_model_names=("text_encoder",)
        )

    def process(self, pipe: WanVideoPipeline, prompt, positive) -> dict:
        def _encode_prompts(prompts, device):
            embeddings = []
            for p in prompts:
                p_emb = pipe.prompter.encode_prompt(p, positive=positive, device=device)
                embeddings.append(p_emb)
            prompt_emb = torch.cat(embeddings, dim=0)
            return prompt_emb

        is_tensor_prompt = torch.is_tensor(prompt)
        is_list_non_str = isinstance(prompt, list) and prompt and not isinstance(prompt[0], str)
        if is_tensor_prompt or is_list_non_str:
            return {"context": prompt}

        # Normalize to list[str]
        if isinstance(prompt, list):
            prompt_list = prompt
        else:
            prompt_list = [prompt]

        keep_cpu = getattr(pipe, "keep_text_encoder_on_cpu", False)
        if keep_cpu:
            if pipe.text_encoder is None:
                raise RuntimeError("Text encoder is required for on-the-fly prompt encoding.")
            if next(pipe.text_encoder.parameters()).device.type != "cpu":
                pipe.text_encoder = pipe.text_encoder.to('cpu')
                pipe.prompter.fetch_models(pipe.text_encoder)
            prompt_emb = _encode_prompts(prompt_list, device='cpu')
            prompt_emb = prompt_emb.to(dtype=pipe.torch_dtype, device=pipe.device)
            return {"context": prompt_emb}

        pipe.load_models_to_device(self.onload_model_names)
        prompt_emb = _encode_prompts(prompt_list, device=pipe.device)
        return {"context": prompt_emb}



class WanVideoUnit_ImageEmbedder(PipelineUnit):
    """
    Deprecated
    """
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("image_encoder", "vae")
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
        if input_image is None or pipe.image_encoder is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        clip_context = pipe.image_encoder.encode_image([image])
        msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
        msk[:, 1:] = 0
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0,1), torch.zeros(3, num_frames-2, height, width).to(image.device), end_image.transpose(0,1)],dim=1)
            if pipe.dit.has_image_pos_emb:
                clip_context = torch.concat([clip_context, pipe.image_encoder.encode_image([end_image])], dim=1)
            msk[:, -1:] = 1
        else:
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)

        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
        msk = msk.transpose(1, 2)[0]

        y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = torch.concat([msk, y])
        y = y.unsqueeze(0)
        clip_context = clip_context.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"clip_feature": clip_context, "y": y}



class WanVideoUnit_ImageEmbedderCLIP(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "height", "width"),
            onload_model_names=("image_encoder",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, height, width):
        if input_image is None or not pipe.dit.require_clip_embedding:
            return {}
        if pipe.image_encoder is None:
            raise RuntimeError(
                "Wan CLIP conditioning requires the CLIP image encoder. "
                "Add `Wan-AI/Wan2.1-I2V-14B-480P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth` "
                "to --model_id_with_origin_paths, or let train.py auto-add it with a T2V CLIP conditioning flag."
            )
        pipe.load_models_to_device(self.onload_model_names)

        def _preprocess_single_image(image):
            if torch.is_tensor(image):
                raise ValueError(
                    "Wan CLIP conditioning needs reference_image pixels, but got a tensor. "
                    "Disable --image_dataset_latent_load or provide preloaded CLIP features."
                )
            return pipe.preprocess_image(image.resize((width, height))).to(pipe.device)

        if isinstance(input_image, list):
            images = [_preprocess_single_image(image) for image in input_image]
            clip_context = pipe.image_encoder.encode_image(images)
        else:
            image = _preprocess_single_image(input_image)
            clip_context = pipe.image_encoder.encode_image([image])

        if end_image is not None and pipe.dit.has_image_pos_emb:
            if isinstance(end_image, list):
                end_images = [_preprocess_single_image(image) for image in end_image]
                end_clip_context = pipe.image_encoder.encode_image(end_images)
            else:
                end_image = _preprocess_single_image(end_image)
                end_clip_context = pipe.image_encoder.encode_image([end_image])
            clip_context = torch.concat([clip_context, end_clip_context], dim=1)
        clip_context = clip_context.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"clip_feature": clip_context}



class WanVideoUnit_ImageEmbedderVAE(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
        if input_image is None or not pipe.dit.require_vae_embedding:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        msk = torch.ones(1, num_frames, height//8, width//8, device=pipe.device)
        msk[:, 1:] = 0
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0,1), torch.zeros(3, num_frames-2, height, width).to(image.device), end_image.transpose(0,1)],dim=1)
            msk[:, -1:] = 1
        else:
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames-1, height, width).to(image.device)], dim=1)

        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=4, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // 4, 4, height//8, width//8)
        msk = msk.transpose(1, 2)[0]

        y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        y = torch.concat([msk, y])
        y = y.unsqueeze(0)
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"y": y}

class WanVideoUnit_CustomImageEmbedderVAE(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
        if input_image is None or not pipe.dit.require_vae_embedding:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        if type(input_image) is list:
            if type(input_image[0]) is torch.Tensor:
                y = torch.stack(input_image, dim=0) # making it B, C, T, H, W

            else:
                image_list = []
                for img in input_image:
                    img = pipe.preprocess_image(img.resize((width, height))).to(pipe.device)
                    image_list.append(img)
                vae_input = torch.concat(image_list, dim=0)
                y = pipe.vae.encode(vae_input.unsqueeze(2), device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)

            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
            return {"y": y}
        else:
            # center crop the input image by resizing with maintained aspect ratio
            r = max(width / input_image.width, height / input_image.height)
            new_w = int(input_image.width * r)
            new_h = int(input_image.height * r)
            input_image = input_image.resize((new_w, new_h), resample=Image.LANCZOS)
            left = (new_w - width) // 2
            top = (new_h - height) // 2
            input_image = input_image.crop((left, top, left + width, top + height))
            image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)

            vae_input = image.transpose(0, 1)

            y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)

            y = y.unsqueeze(0)
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
            return {"y": y}


# class WanVideoUnit_PreloadedLatentEmbedder(PipelineUnit):
#     """Pipeline unit for handling pre-extracted VAE latents."""
#     def __init__(self):
#         super().__init__(
#             input_params=("input_image", "num_frames", "height", "width"),
#             onload_model_names=()  # No models needed - latents are pre-computed
#         )

#     def process(self, pipe: WanVideoPipeline, input_image, num_frames, height, width):
#         if input_image is None or not pipe.dit.require_vae_embedding:
#             return {}

#         # Check if input is already a latent (tensor)
#         if isinstance(input_image, list):
#             # List of latents
#             y = torch.stack(input_image).to(dtype=pipe.torch_dtype, device=pipe.device)
#             if y.dim() == 4:  # [B, C, F, H, W] expected
#                 y = y.unsqueeze(2)  # Add frame dimension if missing
#         else:
#             # Single latent tensor
#             y = input_image.to(dtype=pipe.torch_dtype, device=pipe.device)

#             # Ensure correct dimensions
#             if y.dim() == 3:  # [C, H, W]
#                 y = y.unsqueeze(0).unsqueeze(2)  # Add batch and frame dims -> [1, C, 1, H, W]
#             elif y.dim() == 4:  # [C, F, H, W]
#                 y = y.unsqueeze(0)  # Add batch dim -> [1, C, F, H, W]

#         return {"y": y}


class WanVideoUnit_Channelwise_CustomImageEmbedderVAE(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
        if input_image is None or not pipe.dit.require_vae_embedding:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        if type(input_image) is list:
            image_list = []
            for img in input_image:
                img = pipe.preprocess_image(img.resize((width, height))).to(pipe.device)
                image_list.append(img)
            vae_input = torch.concat(image_list, dim=0)
            y = pipe.vae.encode(vae_input.unsqueeze(2), device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)

            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
            return {"y": y}
        else:
            # center crop the input image by resizing with maintained aspect ratio
            r = max(width / input_image.width, height / input_image.height)
            new_w = int(input_image.width * r)
            new_h = int(input_image.height * r)
            input_image = input_image.resize((new_w, new_h), resample=Image.LANCZOS)
            left = (new_w - width) // 2
            top = (new_h - height) // 2
            input_image = input_image.crop((left, top, left + width, top + height))
            image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)

            vae_input = image.transpose(0, 1)

            y = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)

            y = y.unsqueeze(0)
            y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
            return {"y": y}



class WanVideoUnit_ImageEmbedderFused(PipelineUnit):
    """
    Encode input image to latents using VAE. This unit is for Wan-AI/Wan2.2-TI2V-5B.
    """
    def __init__(self):
        super().__init__(
            input_params=("input_image", "latents", "height", "width", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, latents, height, width, tiled, tile_size, tile_stride):
        if input_image is None or not pipe.dit.fuse_vae_embedding_in_latents:
            return {}

        pipe.load_models_to_device(self.onload_model_names)
        if type(input_image) is list:
            if torch.is_tensor(input_image[0]):
                z = torch.stack(input_image, dim=0)
                if z.dim() == 4:
                    z = z.unsqueeze(2)
                z = z.to(dtype=pipe.torch_dtype, device=pipe.device)
            else:
                image_list = []
                for img in input_image:
                    img = pipe.preprocess_image(img.resize((width, height))).to(pipe.device)
                    image_list.append(img)
                vae_input = torch.concat(image_list, dim=0)
                z = pipe.vae.encode(vae_input.unsqueeze(2), device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            z_first = z[:, :, 0:1]
            return {"fuse_vae_embedding_in_latents": True, "first_frame_latents": z_first}
        else:
            if torch.is_tensor(input_image):
                z = input_image
                if z.dim() == 3:
                    z = z.unsqueeze(1)
                if z.dim() == 4:
                    z = z.unsqueeze(0)
                z = z.to(dtype=pipe.torch_dtype, device=pipe.device)
                z_first = z[:, :, 0:1]
                return {"fuse_vae_embedding_in_latents": True, "first_frame_latents": z_first}
            image = pipe.preprocess_image(input_image.resize((width, height))).transpose(0, 1)
            z = pipe.vae.encode([image], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)
            return {"fuse_vae_embedding_in_latents": True, "first_frame_latents": z}



class WanVideoUnit_FunControl(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("control_video", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride", "clip_feature", "y"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, control_video, num_frames, height, width, tiled, tile_size, tile_stride, clip_feature, y):
        if control_video is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        control_video = pipe.preprocess_video(control_video)
        control_latents = pipe.vae.encode(control_video, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
        control_latents = control_latents.to(dtype=pipe.torch_dtype, device=pipe.device)
        if clip_feature is None or y is None:
            clip_feature = torch.zeros((1, 257, 1280), dtype=pipe.torch_dtype, device=pipe.device)
            y = torch.zeros((1, 16, (num_frames - 1) // 4 + 1, height//8, width//8), dtype=pipe.torch_dtype, device=pipe.device)
        else:
            y = y[:, -16:]
        y = torch.concat([control_latents, y], dim=1)
        return {"clip_feature": clip_feature, "y": y}



class WanVideoUnit_FunReferenceCustom(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("reference_image", "height", "width", "reference_image"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, reference_image, height, width):
        if reference_image is None:
            return {}
        pipe.load_models_to_device(["vae"])
        reference_image = reference_image.resize((width, height))
        reference_latents = pipe.preprocess_video([reference_image])
        reference_latents = pipe.vae.encode(reference_latents, device=pipe.device)
        # clip_feature = pipe.preprocess_image(reference_image)
        # clip_feature = pipe.image_encoder.encode_image([clip_feature])
        return {"reference_latents": reference_latents}

class WanVideoUnit_FunReference(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("reference_image", "height", "width", "reference_image"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, reference_image, height, width):
        if reference_image is None:
            return {}
        pipe.load_models_to_device(["vae"])
        reference_image = reference_image.resize((width, height))
        reference_latents = pipe.preprocess_video([reference_image])
        reference_latents = pipe.vae.encode(reference_latents, device=pipe.device)
        clip_feature = pipe.preprocess_image(reference_image)
        clip_feature = pipe.image_encoder.encode_image([clip_feature])
        return {"reference_latents": reference_latents, "clip_feature": clip_feature}



class WanVideoUnit_FunCameraControl(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "num_frames", "camera_control_direction", "camera_control_speed", "camera_control_origin", "latents", "input_image"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, height, width, num_frames, camera_control_direction, camera_control_speed, camera_control_origin, latents, input_image):
        if camera_control_direction is None:
            return {}
        camera_control_plucker_embedding = pipe.dit.control_adapter.process_camera_coordinates(
            camera_control_direction, num_frames, height, width, camera_control_speed, camera_control_origin)

        control_camera_video = camera_control_plucker_embedding[:num_frames].permute([3, 0, 1, 2]).unsqueeze(0)
        control_camera_latents = torch.concat(
            [
                torch.repeat_interleave(control_camera_video[:, :, 0:1], repeats=4, dim=2),
                control_camera_video[:, :, 1:]
            ], dim=2
        ).transpose(1, 2)
        b, f, c, h, w = control_camera_latents.shape
        control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, 4, c, h, w).transpose(2, 3)
        control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, c * 4, h, w).transpose(1, 2)
        control_camera_latents_input = control_camera_latents.to(device=pipe.device, dtype=pipe.torch_dtype)

        input_image = input_image.resize((width, height))
        input_latents = pipe.preprocess_video([input_image])
        pipe.load_models_to_device(self.onload_model_names)
        input_latents = pipe.vae.encode(input_latents, device=pipe.device)
        y = torch.zeros_like(latents).to(pipe.device)
        y[:, :, :1] = input_latents
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"control_camera_latents_input": control_camera_latents_input, "y": y}



class WanVideoUnit_SpeedControl(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=("motion_bucket_id",))

    def process(self, pipe: WanVideoPipeline, motion_bucket_id):
        if motion_bucket_id is None:
            return {}
        motion_bucket_id = torch.Tensor((motion_bucket_id,)).to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"motion_bucket_id": motion_bucket_id}



class WanVideoUnit_VACE(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("vace_video", "vace_video_mask", "vace_reference_image", "vace_scale", "height", "width", "num_frames", "tiled", "tile_size", "tile_stride"),
            onload_model_names=("vae",)
        )

    def process(
        self,
        pipe: WanVideoPipeline,
        vace_video, vace_video_mask, vace_reference_image, vace_scale,
        height, width, num_frames,
        tiled, tile_size, tile_stride
    ):
        if vace_video is not None or vace_video_mask is not None or vace_reference_image is not None:
            pipe.load_models_to_device(["vae"])
            if vace_video is None:
                vace_video = torch.zeros((1, 3, num_frames, height, width), dtype=pipe.torch_dtype, device=pipe.device)
            else:
                vace_video = pipe.preprocess_video(vace_video)

            if vace_video_mask is None:
                vace_video_mask = torch.ones_like(vace_video)
            else:
                vace_video_mask = pipe.preprocess_video(vace_video_mask, min_value=0, max_value=1)

            inactive = vace_video * (1 - vace_video_mask) + 0 * vace_video_mask
            reactive = vace_video * vace_video_mask + 0 * (1 - vace_video_mask)
            inactive = pipe.vae.encode(inactive, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
            reactive = pipe.vae.encode(reactive, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
            vace_video_latents = torch.concat((inactive, reactive), dim=1)

            vace_mask_latents = rearrange(vace_video_mask[0,0], "T (H P) (W Q) -> 1 (P Q) T H W", P=8, Q=8)
            vace_mask_latents = torch.nn.functional.interpolate(vace_mask_latents, size=((vace_mask_latents.shape[2] + 3) // 4, vace_mask_latents.shape[3], vace_mask_latents.shape[4]), mode='nearest-exact')

            if vace_reference_image is None:
                pass
            else:
                vace_reference_image = pipe.preprocess_video([vace_reference_image])
                vace_reference_latents = pipe.vae.encode(vace_reference_image, device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride).to(dtype=pipe.torch_dtype, device=pipe.device)
                vace_reference_latents = torch.concat((vace_reference_latents, torch.zeros_like(vace_reference_latents)), dim=1)
                vace_video_latents = torch.concat((vace_reference_latents, vace_video_latents), dim=2)
                vace_mask_latents = torch.concat((torch.zeros_like(vace_mask_latents[:, :, :1]), vace_mask_latents), dim=2)

            vace_context = torch.concat((vace_video_latents, vace_mask_latents), dim=1)
            return {"vace_context": vace_context, "vace_scale": vace_scale}
        else:
            return {"vace_context": None, "vace_scale": vace_scale}



class WanVideoUnit_UnifiedSequenceParallel(PipelineUnit):
    def __init__(self):
        super().__init__(input_params=())

    def process(self, pipe: WanVideoPipeline):
        if hasattr(pipe, "use_unified_sequence_parallel"):
            if pipe.use_unified_sequence_parallel:
                return {"use_unified_sequence_parallel": True}
        return {}



class WanVideoUnit_TeaCache(PipelineUnit):
    def __init__(self):
        super().__init__(
            seperate_cfg=True,
            input_params_posi={"num_inference_steps": "num_inference_steps", "tea_cache_l1_thresh": "tea_cache_l1_thresh", "tea_cache_model_id": "tea_cache_model_id"},
            input_params_nega={"num_inference_steps": "num_inference_steps", "tea_cache_l1_thresh": "tea_cache_l1_thresh", "tea_cache_model_id": "tea_cache_model_id"},
        )

    def process(self, pipe: WanVideoPipeline, num_inference_steps, tea_cache_l1_thresh, tea_cache_model_id):
        if tea_cache_l1_thresh is None:
            return {}
        return {"tea_cache": TeaCache(num_inference_steps, rel_l1_thresh=tea_cache_l1_thresh, model_id=tea_cache_model_id)}



class WanVideoUnit_CfgMerger(PipelineUnit):
    def __init__(self):
        super().__init__(take_over=True)
        self.concat_tensor_names = ["context", "clip_feature", "y", "reference_latents"]

    def process(self, pipe: WanVideoPipeline, inputs_shared, inputs_posi, inputs_nega):
        if not inputs_shared["cfg_merge"]:
            return inputs_shared, inputs_posi, inputs_nega
        for name in self.concat_tensor_names:
            tensor_posi = inputs_posi.get(name)
            tensor_nega = inputs_nega.get(name)
            tensor_shared = inputs_shared.get(name)
            if tensor_posi is not None and tensor_nega is not None:
                inputs_shared[name] = torch.concat((tensor_posi, tensor_nega), dim=0)
            elif tensor_shared is not None:
                inputs_shared[name] = torch.concat((tensor_shared, tensor_shared), dim=0)
        inputs_posi.clear()
        inputs_nega.clear()
        return inputs_shared, inputs_posi, inputs_nega



class TeaCache:
    def __init__(self, num_inference_steps, rel_l1_thresh, model_id):
        self.num_inference_steps = num_inference_steps
        self.step = 0
        self.accumulated_rel_l1_distance = 0
        self.previous_modulated_input = None
        self.rel_l1_thresh = rel_l1_thresh
        self.previous_residual = None
        self.previous_hidden_states = None

        self.coefficients_dict = {
            "Wan2.1-T2V-1.3B": [-5.21862437e+04, 9.23041404e+03, -5.28275948e+02, 1.36987616e+01, -4.99875664e-02],
            "Wan2.1-T2V-14B": [-3.03318725e+05, 4.90537029e+04, -2.65530556e+03, 5.87365115e+01, -3.15583525e-01],
            "Wan2.1-I2V-14B-480P": [2.57151496e+05, -3.54229917e+04,  1.40286849e+03, -1.35890334e+01, 1.32517977e-01],
            "Wan2.1-I2V-14B-720P": [ 8.10705460e+03,  2.13393892e+03, -3.72934672e+02,  1.66203073e+01, -4.17769401e-02],
        }
        if model_id not in self.coefficients_dict:
            supported_model_ids = ", ".join([i for i in self.coefficients_dict])
            raise ValueError(f"{model_id} is not a supported TeaCache model id. Please choose a valid model id in ({supported_model_ids}).")
        self.coefficients = self.coefficients_dict[model_id]

    def check(self, dit: WanModel, x, t_mod):
        modulated_inp = t_mod.clone()
        if self.step == 0 or self.step == self.num_inference_steps - 1:
            should_calc = True
            self.accumulated_rel_l1_distance = 0
        else:
            coefficients = self.coefficients
            rescale_func = np.poly1d(coefficients)
            self.accumulated_rel_l1_distance += rescale_func(((modulated_inp-self.previous_modulated_input).abs().mean() / self.previous_modulated_input.abs().mean()).cpu().item())
            if self.accumulated_rel_l1_distance < self.rel_l1_thresh:
                should_calc = False
            else:
                should_calc = True
                self.accumulated_rel_l1_distance = 0
        self.previous_modulated_input = modulated_inp
        self.step += 1
        if self.step == self.num_inference_steps:
            self.step = 0
        if should_calc:
            self.previous_hidden_states = x.clone()
        return not should_calc

    def store(self, hidden_states):
        self.previous_residual = hidden_states - self.previous_hidden_states
        self.previous_hidden_states = None

    def update(self, hidden_states):
        hidden_states = hidden_states + self.previous_residual
        return hidden_states



class TemporalTiler_BCTHW:
    def __init__(self):
        pass

    def build_1d_mask(self, length, left_bound, right_bound, border_width):
        x = torch.ones((length,))
        if border_width == 0:
            return x

        shift = 0.5
        if not left_bound:
            x[:border_width] = (torch.arange(border_width) + shift) / border_width
        if not right_bound:
            x[-border_width:] = torch.flip((torch.arange(border_width) + shift) / border_width, dims=(0,))
        return x

    def build_mask(self, data, is_bound, border_width):
        _, _, T, _, _ = data.shape
        t = self.build_1d_mask(T, is_bound[0], is_bound[1], border_width[0])
        mask = repeat(t, "T -> 1 1 T 1 1")
        return mask

    def run(self, model_fn, sliding_window_size, sliding_window_stride, computation_device, computation_dtype, model_kwargs, tensor_names, batch_size=None):
        tensor_names = [tensor_name for tensor_name in tensor_names if model_kwargs.get(tensor_name) is not None]
        tensor_dict = {tensor_name: model_kwargs[tensor_name] for tensor_name in tensor_names}
        B, C, T, H, W = tensor_dict[tensor_names[0]].shape
        if batch_size is not None:
            B *= batch_size
        data_device, data_dtype = tensor_dict[tensor_names[0]].device, tensor_dict[tensor_names[0]].dtype
        value = torch.zeros((B, C, T, H, W), device=data_device, dtype=data_dtype)
        weight = torch.zeros((1, 1, T, 1, 1), device=data_device, dtype=data_dtype)
        for t in range(0, T, sliding_window_stride):
            if t - sliding_window_stride >= 0 and t - sliding_window_stride + sliding_window_size >= T:
                continue
            t_ = min(t + sliding_window_size, T)
            model_kwargs.update({
                tensor_name: tensor_dict[tensor_name][:, :, t: t_:, :].to(device=computation_device, dtype=computation_dtype) \
                    for tensor_name in tensor_names
            })
            model_output = model_fn(**model_kwargs).to(device=data_device, dtype=data_dtype)
            mask = self.build_mask(
                model_output,
                is_bound=(t == 0, t_ == T),
                border_width=(sliding_window_size - sliding_window_stride,)
            ).to(device=data_device, dtype=data_dtype)
            value[:, :, t: t_, :, :] += model_output * mask
            weight[:, :, t: t_, :, :] += mask
        value /= weight
        model_kwargs.update(tensor_dict)
        return value



def model_fn_wan_video(
    args,
    dit: WanModel,
    motion_controller: WanMotionControllerModel = None,
    vace: VaceWanModel = None,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    first_frame: bool = False,
    context: torch.Tensor = None,
    clip_feature: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    reference_latents = None,
    vace_context = None,
    vace_scale = 1.0,
    tea_cache: TeaCache = None,
    use_unified_sequence_parallel: bool = False,
    motion_bucket_id: Optional[torch.Tensor] = None,
    sliding_window_size: Optional[int] = None,
    sliding_window_stride: Optional[int] = None,
    cfg_merge: bool = False,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    control_camera_latents_input = None,
    fuse_vae_embedding_in_latents: bool = False,
    batch_mode: bool = False,  # New parameter for batch processing
    **kwargs,
):
    pefix = getattr(args, "pefix", False)
    image_drop = getattr(args, "image_drop", False)
    if dit.fuse_vae_embedding_in_latents and image_drop and first_frame:
        raise ValueError("image_drop and first_frame are inconsistent.")
    # Batch processing mode: handle multiple samples efficiently
    if batch_mode and latents.shape[0] > 1:
        # Process all samples in the batch together
        batch_size = latents.shape[0]

        # Ensure timestep is properly batched
        # if timestep.shape[0] == 1:
        #     timestep = timestep.repeat(batch_size)
        # elif timestep.shape[0] != batch_size:
        #     timestep = timestep[:batch_size]

        # Ensure context is properly batched
        if context.shape[0] != batch_size:
            if context.shape[0] == 1:
                context = context.repeat(batch_size, 1, 1)
            else:
                context = context[:batch_size]

        # Handle other batched inputs
        if y is not None and y.shape[0] != batch_size:
            if y.shape[0] == 1:
                y = y.repeat(batch_size, 1, 1, 1, 1)
            else:
                y = y[:batch_size]

        if reference_latents is not None and reference_latents.shape[0] != batch_size:
            if reference_latents.shape[0] == 1:
                reference_latents = reference_latents.repeat(batch_size, 1, 1, 1, 1)
            else:
                reference_latents = reference_latents[:batch_size]

        # Continue with normal processing - everything is now properly batched

    if sliding_window_size is not None and sliding_window_stride is not None:
        model_kwargs = dict(
            dit=dit,
            motion_controller=motion_controller,
            vace=vace,
            latents=latents,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            reference_latents=reference_latents,
            vace_context=vace_context,
            vace_scale=vace_scale,
            tea_cache=tea_cache,
            use_unified_sequence_parallel=use_unified_sequence_parallel,
            motion_bucket_id=motion_bucket_id,
        )
        return TemporalTiler_BCTHW().run(
            model_fn_wan_video,
            sliding_window_size, sliding_window_stride,
            latents.device, latents.dtype,
            model_kwargs=model_kwargs,
            tensor_names=["latents", "y"],
            batch_size=2 if cfg_merge else 1
        )

    if use_unified_sequence_parallel:
        import torch.distributed as dist
        from xfuser.core.distributed import (get_sequence_parallel_rank,
                                            get_sequence_parallel_world_size,
                                            get_sp_group)

    # Timestep
    if dit.seperated_timestep and fuse_vae_embedding_in_latents and first_frame: # for Wan TI2V 2.2 5B with image given
        timestep = torch.concat([
            torch.zeros((1, latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device),
            torch.ones((latents.shape[2] - 1, latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device) * timestep
        ]).flatten() # + 1 done
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
        if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
            t_chunks = torch.chunk(t, get_sequence_parallel_world_size(), dim=1)
            t_chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, t_chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in t_chunks]
            t = t_chunks[get_sequence_parallel_rank()]
        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    elif dit.seperated_timestep and not first_frame: # for Wan TI2V 2.2 5B with image not given
        timestep = torch.ones((latents.shape[2], latents.shape[3] * latents.shape[4] // 4), dtype=latents.dtype, device=latents.device) * timestep
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep.flatten()).unsqueeze(0))
        if use_unified_sequence_parallel and dist.is_initialized() and dist.get_world_size() > 1:
            t_chunks = torch.chunk(t, get_sequence_parallel_world_size(), dim=1)
            t_chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, t_chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in t_chunks]
            t = t_chunks[get_sequence_parallel_rank()]
        t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
    else:
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
    if motion_bucket_id is not None and motion_controller is not None:
        t_mod = t_mod + motion_controller(motion_bucket_id).unflatten(1, (6, dit.dim))

    context = dit.text_embedding(context)

    x = latents
    # Merged cfg
    if x.shape[0] != context.shape[0]:
        x = torch.concat([x] * context.shape[0], dim=0)
    if timestep.shape[0] != context.shape[0]:
        timestep = torch.concat([timestep] * context.shape[0], dim=0)

    patch_embedding = getattr(dit.patch_embedding, "module", dit.patch_embedding)
    patch_in_channels = getattr(patch_embedding, "in_channels", None)
    use_original_i2v_condition = (
        getattr(args, "original_i2v_condition", False)
        or (
            dit.has_image_input
            and dit.require_vae_embedding
            and not dit.fuse_vae_embedding_in_latents
            and patch_in_channels is not None
            and patch_in_channels != 16
        )
    )

    clip_conditioning_mode = getattr(
        dit,
        "clip_conditioning_mode",
        "image_branch" if dit.has_image_input else None,
    )
    if dit.require_clip_embedding:
        if clip_feature is None:
            raise RuntimeError("Wan CLIP conditioning requires `clip_feature`, but no CLIP image embedding was produced.")
        clip_embdding = dit.img_emb(clip_feature)
        if clip_conditioning_mode == "context":
            clip_scale = getattr(dit, "clip_context_scale", None)
            if clip_scale is not None:
                clip_embdding = clip_embdding * clip_scale.to(dtype=clip_embdding.dtype, device=clip_embdding.device)
            context = torch.cat([context, clip_embdding], dim=1)
        elif dit.has_image_input:
            context = torch.cat([clip_embdding, context], dim=1)

    # Custom image embedding
    if use_original_i2v_condition:
        if y is None:
            raise RuntimeError("Wan 2.1 I2V conditioning requires `y` VAE image latents.")
        msk = torch.ones_like(x)
        if msk.shape[2] > 1:
            msk[:, :, 1:] = 0
            msk = msk[:,:4,...] # only use the first 4 channels of the mask
            # match the y's shape to mask with zero pad to the frames
            y = torch.concat([y, torch.zeros((y.shape[0], y.shape[1], msk.shape[2]-y.shape[2], y.shape[3], y.shape[4]), dtype=y.dtype, device=y.device)], dim=2)
            y = torch.cat([y, msk], dim=1)
        else:
            msk = torch.ones_like(x)
            msk = msk[:,:4,...] # only use the first 4 channels of the mask
            y = torch.cat([y, msk], dim=1)


        x = torch.cat([x, y], dim=1)

    else:
        if y is not None and dit.require_vae_embedding:
            x = torch.cat([x, y], dim=2) # fixed

    # Before patchify : 6, 16, 22, 60, 104 : B, C, F, H, W
    # # Add camera control
    x, (f, h, w) = dit.patchify(x, None) # check x.shape
    # After patchify : 6,34320, 1560 : B, N, C (N=f*h*w) 34320 = 22 * 60 * 104 / 4
    # Reference image

    if reference_latents is not None:
        if len(reference_latents.shape) == 5:
            reference_latents = reference_latents[:, :, 0]
        reference_latents = dit.ref_conv(reference_latents).flatten(2).transpose(1, 2)
        x = torch.concat([reference_latents, x], dim=1)
        f += 1
    # PE FIX applied with image dropping
    if not pefix:
        freqs = torch.cat([
            dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
    else: # PE FIX when image is dropped
        if image_drop:
            freqs = torch.cat([
                dit.freqs[0][1:f+1].view(f, 1, 1, -1).expand(f, h, w, -1),
                dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
            ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
        else:
            freqs = torch.cat([
                dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
            ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)


    # TeaCache
    if tea_cache is not None:
        tea_cache_update = tea_cache.check(dit, x, t_mod)
    else:
        tea_cache_update = False

    ## FIXME RECHECK up to here
    # distinguish the reference frame patches and noisy video latent patches
    if y is not None and dit.require_vae_embedding:
        # x_condition = x[:, :1560,...]
        # x = x[:, 1560:,...]
        pass

    ## RECHECK up to here

    # blocks
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            chunks = torch.chunk(x, get_sequence_parallel_world_size(), dim=1)
            pad_shape = chunks[0].shape[1] - chunks[-1].shape[1]
            chunks = [torch.nn.functional.pad(chunk, (0, 0, 0, chunks[0].shape[1]-chunk.shape[1]), value=0) for chunk in chunks]
            x = chunks[get_sequence_parallel_rank()]
    if tea_cache_update:
        x = tea_cache.update(x)
    else:
        def create_custom_forward(module):
            def custom_forward(*inputs):
                return module(*inputs)
            return custom_forward

        for block_id, block in enumerate(dit.blocks):
            # if x_condition is not None:
            #     if use_gradient_checkpointing_offload:
            #         with torch.autograd.graph.save_on_cpu():
            #             x, x_condition = torch.utils.checkpoint.checkpoint(
            #                 create_custom_forward(block),
            #                 x, x_condition, context, t_mod, freqs,
            #                 use_reentrant=False,
            #             )
            #     elif use_gradient_checkpointing:
            #         x, x_condition = torch.utils.checkpoint.checkpoint(
            #             create_custom_forward(block),
            #             x, x_condition, context, t_mod, freqs,
            #             use_reentrant=False,
            #         )
            #     else:
            #         x, x_condition = block(x, x_condition, context, t_mod, freqs)
            # else:
            x_condition = None
            if use_gradient_checkpointing_offload:
                with torch.autograd.graph.save_on_cpu():
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x, x_condition, context, t_mod, freqs,
                        use_reentrant=False,
                    )
            elif use_gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, x_condition, context, t_mod, freqs,
                    use_reentrant=False,
                )
            else:
                x = block(x, x_condition, context, t_mod, freqs)
        if tea_cache is not None:
            tea_cache.store(x)

    x = dit.head(x, t)
    if use_unified_sequence_parallel:
        if dist.is_initialized() and dist.get_world_size() > 1:
            x = get_sp_group().all_gather(x, dim=1)
            x = x[:, :-pad_shape] if pad_shape > 0 else x
    # Remove reference latents
    # if reference_latents is not None:
    #     x = x[:, reference_latents.shape[1]:]
    #     f -= 1
    if y is not None:
        if use_original_i2v_condition:
            pass
        else:
            x = x[:,:-h*w]
            f -= 1
    x = dit.unpatchify(x, (f, h, w))
    return x
