import torch, os, json, glob
from diffsynth import load_state_dict
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.trainers.utils import DiffusionTrainingModule, ModelLogger, launch_training_task
from diffsynth.trainers.argparser import wan_parser
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from PIL import Image
import PIL
import wandb  # Import wandb

import random
import numpy as np

from diffsynth.datasets import CustomImageDataset, CustomUnpairedVideoDataset, CustomS2VVideoDataset, CombinedDataset

from transformers import get_cosine_schedule_with_warmup

seed = 42  # You can make this configurable via args.seed if desired
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)



# os.environ["NCCL_IB_TIMEOUT"] = "100"
# os.environ["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = "3600"

class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="q,k,v,o,ffn.0,ffn.2", lora_rank=32, lora_checkpoint=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        args=None,
    ):
        super().__init__()
        # Load models
        # model_configs = []
        # if model_paths is not None:
        #     model_paths = json.loads(model_paths)
        #     model_configs += [ModelConfig(path=path) for path in model_paths]
        # if model_id_with_origin_paths is not None:
        #     model_id_with_origin_paths = model_id_with_origin_paths.split(",")
        #     model_configs += [ModelConfig(model_id=i.split(":")[0], origin_file_pattern=i.split(":")[1]) for i in model_id_with_origin_paths]
        # Load models based on specified paths
        model_configs = []
        text_encoder_filename = "models_t5_umt5-xxl-enc-bf16.pth"
        default_pretrained_base = os.environ.get("WAN_PRETRAINED_ROOT", "./models")
        load_from_mnt = bool(args and getattr(args, 'load_from_mnt_for_wan_pretrained', False))
        local_pretrained_base = default_pretrained_base if load_from_mnt else None

        model_download_path = getattr(args, 'model_download_path', None)
        if model_download_path:
            model_download_path = os.path.abspath(os.path.expanduser(model_download_path))
            os.makedirs(model_download_path, exist_ok=True)
            if load_from_mnt:
                print(f"[INFO] Overriding --load_from_mnt_for_wan_pretrained base with custom model_download_path={model_download_path}")

        if model_paths is not None:
            resolved_paths = json.loads(model_paths)
            expanded_paths = [os.path.abspath(os.path.expanduser(path)) for path in resolved_paths]
            model_configs += [ModelConfig(path=path) for path in expanded_paths]

        model_specs = []
        if model_id_with_origin_paths is not None:
            for item in model_id_with_origin_paths.split(","):
                item = item.strip()
                if not item:
                    continue
                if ":" not in item:
                    raise ValueError(f"Invalid model_id_with_origin_paths entry: '{item}'. Expected format 'model_id:origin_file_pattern'.")
                model_id, origin_file_pattern = item.split(":", 1)
                model_specs.append((model_id.strip(), origin_file_pattern.strip()))

        def _resolve_local_matches(model_id, origin_file_pattern):
            matches = []
            search_roots = []
            if model_download_path:
                search_roots.append(model_download_path)
            elif local_pretrained_base is not None:
                search_roots.append(local_pretrained_base)
            for root in search_roots:
                root = os.path.abspath(os.path.expanduser(root))
                candidate_patterns = [os.path.join(root, origin_file_pattern)]
                if model_id:
                    candidate_patterns.append(os.path.join(root, model_id, origin_file_pattern))
                for candidate in candidate_patterns:
                    found = glob.glob(candidate)
                    if found:
                        matches.extend(found)
                if matches:
                    matches = sorted({os.path.abspath(path) for path in matches})
                    break
            return matches

        def _append_model_spec(model_id, origin_file_pattern):
            if not origin_file_pattern:
                return
            matches = _resolve_local_matches(model_id, origin_file_pattern)
            if matches:
                resolved_path = matches if len(matches) > 1 else matches[0]
                print(f"[INFO] Using local WAN model for '{origin_file_pattern}' at {resolved_path}")
                model_configs.append(ModelConfig(path=resolved_path))
                return
            cfg_kwargs = dict(model_id=model_id, origin_file_pattern=origin_file_pattern)
            if model_download_path:
                cfg_kwargs["local_model_path"] = model_download_path
                print(f"[INFO] Will download '{origin_file_pattern}' for {model_id} into {model_download_path}")
            model_configs.append(ModelConfig(**cfg_kwargs))

        for model_id, origin_file_pattern in model_specs:
            _append_model_spec(model_id, origin_file_pattern)

        def _has_text_encoder_config(configs):
            def _contains_identifier(value):
                if not isinstance(value, str):
                    return False
                lower_val = value.lower()
                return "t5" in lower_val or "text_encoder" in lower_val

            for cfg in configs:
                candidates = []
                for attr in (getattr(cfg, "origin_file_pattern", None), getattr(cfg, "path", None)):
                    if attr is None:
                        continue
                    if isinstance(attr, (list, tuple)):
                        candidates.extend(attr)
                    else:
                        candidates.append(attr)
                for candidate in candidates:
                    if _contains_identifier(candidate):
                        return True
            return False

        def _has_clip_encoder_config(configs):
            def _contains_identifier(value):
                if not isinstance(value, str):
                    return False
                lower_val = value.lower()
                return "clip" in lower_val or "image_encoder" in lower_val

            for cfg in configs:
                candidates = []
                for attr in (getattr(cfg, "origin_file_pattern", None), getattr(cfg, "path", None)):
                    if attr is None:
                        continue
                    if isinstance(attr, (list, tuple)):
                        candidates.extend(attr)
                    else:
                        candidates.append(attr)
                for candidate in candidates:
                    if _contains_identifier(candidate):
                        return True
            return False

        needs_text_encoder = bool(args and (
            getattr(args, 't5_embed_on_the_fly', False) or getattr(args, 's2v', False)
        ))
        if needs_text_encoder and not _has_text_encoder_config(model_configs):
            fallback_model_id = "Wan-AI/Wan2.1-T2V-1.3B"
            _append_model_spec(fallback_model_id, text_encoder_filename)
            print(f"[INFO] Added Wan text encoder weights ({text_encoder_filename}) for on-the-fly prompt encoding.")

        needs_clip_encoder = (
            bool(args and getattr(args, "t2v_clip_conditioning", False))
            or bool(args and getattr(args, "t2v_clip_context_conditioning", False))
            or any("wan2.1-i2v" in model_id.lower() for model_id, _ in model_specs if model_id)
        )
        if needs_clip_encoder and not _has_clip_encoder_config(model_configs):
            clip_model_id = next(
                (model_id for model_id, _ in model_specs if model_id and "wan2.1-i2v" in model_id.lower()),
                "Wan-AI/Wan2.1-I2V-14B-480P",
            )
            clip_filename = "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
            _append_model_spec(clip_model_id, clip_filename)
            print(f"[INFO] Added Wan CLIP image encoder weights ({clip_filename}).")

        # Reuse the same UMT5 tokenizer cache as the inference pipeline.
        tokenizer_id = "Wan-AI/Wan2.1-T2V-1.3B"
        tokenizer_config = ModelConfig(
            model_id=tokenizer_id,
            origin_file_pattern="google/*",
            local_model_path=model_download_path,
            skip_download=bool(_resolve_local_matches(tokenizer_id, "google/*")),
        )
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cpu",
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
        )

        if (
            bool(args and getattr(args, "t2v_clip_conditioning", False))
            and bool(args and getattr(args, "t2v_clip_context_conditioning", False))
        ):
            raise ValueError("Use only one of --t2v_clip_conditioning or --t2v_clip_context_conditioning.")

        if bool(args and getattr(args, "t2v_clip_conditioning", False)):
            if self.pipe.dit is None:
                raise RuntimeError("--t2v_clip_conditioning requires a Wan DiT model.")
            clip_vae_mode = getattr(args, "t2v_clip_vae_mode", "fused_first_frame")
            self.pipe.dit.enable_clip_conditioning(
                require_vae_embedding=clip_vae_mode == "append",
                fuse_vae_embedding_in_latents=clip_vae_mode == "fused_first_frame",
                image_branch_scale=getattr(args, "t2v_clip_branch_scale", 1.0),
            )
            print(
                "[INFO] Enabled trainable CLIP conditioning branch on the T2V DiT "
                f"(vae_mode={clip_vae_mode}, branch_scale={getattr(args, 't2v_clip_branch_scale', 1.0)})."
            )
        elif bool(args and getattr(args, "t2v_clip_context_conditioning", False)):
            if self.pipe.dit is None:
                raise RuntimeError("--t2v_clip_context_conditioning requires a Wan DiT model.")
            self.pipe.dit.enable_clip_context_conditioning(
                require_vae_embedding=True,
                clip_context_scale=getattr(args, "t2v_clip_context_scale", 0.05),
            )
            print("[INFO] Enabled CLIP-as-context conditioning with T2V VAE latent append.")

        # Reset training scheduler
        self.pipe.scheduler.set_timesteps(1000, training=True)

        # Freeze untrainable models
        self.pipe.freeze_except([] if trainable_models is None else trainable_models.split(","))

        # Add LoRA to the base models
        if lora_base_model is not None:
            model = self.add_lora_to_model(
                getattr(self.pipe, lora_base_model),
                target_modules=lora_target_modules.split(","),
                lora_rank=lora_rank
            )
            if lora_checkpoint is not None:
                state_dict = load_state_dict(lora_checkpoint)
                state_dict = self.mapping_lora_state_dict(state_dict)
                load_result = model.load_state_dict(state_dict, strict=False)
                if len(load_result[1]) > 0:
                    print(f"Warning, LoRA key mismatch! Unexpected keys in LoRA checkpoint: {load_result[1]}")
            setattr(self.pipe, lora_base_model, model)

        if bool(args and getattr(args, "t2v_clip_conditioning", False)):
            self._set_t2v_clip_conditioning_trainable(self.pipe.dit, include_image_branch=True)
        elif bool(args and getattr(args, "t2v_clip_context_conditioning", False)):
            self._set_t2v_clip_conditioning_trainable(self.pipe.dit, include_image_branch=False)

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        self.args = args

    def _set_t2v_clip_conditioning_trainable(self, dit, include_image_branch: bool = True):
        if hasattr(dit, "img_emb"):
            dit.img_emb.requires_grad_(True)
        if hasattr(dit, "clip_context_scale"):
            dit.clip_context_scale.requires_grad_(True)
        if include_image_branch:
            for block in dit.blocks:
                cross_attn = block.cross_attn
                for name in ("k_img", "v_img", "norm_k_img"):
                    module = getattr(cross_attn, name, None)
                    if module is not None:
                        module.requires_grad_(True)
                image_branch_scale = getattr(cross_attn, "image_branch_scale", None)
                if image_branch_scale is not None:
                    image_branch_scale.requires_grad_(True)
        print("[INFO] T2V CLIP conditioning adapter parameters are trainable.")

    def forward_preprocess(self, data):
        # CFG-sensitive parameters
        inputs_posi = {"prompt": data["prompt"]} # FIXED (prompt_emb)
        # For training, we need a negative prompt even with cfg_scale=1
        # Use empty embedding or zeros for negative prompt
        inputs_nega = {"prompt": ""}  # Will be encoded as empty string by the prompter

        # Process samples uniformly
        # Determine num_frames correctly for both image and video samples
        if type(data["video"][0]) is PIL.Image.Image:
            num_frames = 1  # Single image
            # print('[DEBUG INFO] num_frames: 1 (image input)')
        else:
            # Video tensor: shape is [T, C, H, W]
            # The temporal dimension is at index 0 (81, 3, 480, 832)
            # Image tensor (if latent loaded) : [C, T, H, W]
            if data['video'][0].shape[0] == 16 or data['video'][0].shape[0] == 3:
                num_frames = data['video'][0].shape[1] # meaning that data['video'][0] is [C, T, H, W]
            else:
                num_frames = data['video'][0].shape[0] # meaning that data['video'][0] is [T, C, H, W]
            # num_frames = data['video'][0].shape[0] if data['video'][0].dim() == 4 else data['video'][0].shape[0]
            # print('[DEBUG INFO] num_frames:', num_frames)
        inputs_shared = {
            "input_video": data["video"],
            "height": self.args.height, # data["video"][0].size[1], # 480
            "width": self.args.width, # data["video"][0].size[0], # 832
            "num_frames": num_frames,
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
            }

        # Extra inputs
        # self.extra_inputs[0] == "input_image_custom"
        image_drop=False
        if self.args.random_image_drop is True and (not type(data["video"][0]) is PIL.Image.Image):
            drop_prob = float(getattr(self.args, "random_drop_prob", 0.5))
            if random.random() < drop_prob:
                print('[DEBUG INFO] num_frames:', num_frames, '-> input_image dropped') # should only be like that when num_frames is not 1
                inputs_shared["input_image"] = None
                image_drop = True
            else:
                print('[DEBUG INFO] num_frames:', num_frames, '-> input_image kept')
                inputs_shared['input_image'] = data['reference_image']
                image_drop = False
        else:
            inputs_shared["input_image"] = data["reference_image"]
            image_drop = False
        self.args.image_drop = image_drop  # Store for PE fix switching

        # Pipeline units will automatically process the input parameters.
        for unit in self.pipe.units:
            inputs_shared, inputs_posi, inputs_nega = self.pipe.unit_runner(unit, self.pipe, inputs_shared, inputs_posi, inputs_nega)
        # Must include negative context for proper training (even with cfg_scale=1)
        # Merge contexts if both exist
        if 'context' in inputs_posi and 'context' in inputs_nega:
            # Stack positive and negative contexts for the model
            return {**inputs_shared, **inputs_posi, "context_nega": inputs_nega['context']}
        else:
            return {**inputs_shared, **inputs_posi}


    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.forward_preprocess(data)
        models = {name: getattr(self.pipe, name) for name in self.pipe.in_iteration_models}
        loss = self.pipe.training_loss(self.args, **models, **inputs)
        return loss


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()

    # Auto-detect step number from checkpoint filename if not explicitly provided
    # if there are already checkpoints inside the given output directory
    list_of_checkpoints = os.listdir(args.output_path) if os.path.exists(args.output_path) else []
    latest_checkpoint = None
    # get latest step-xxx.safetensors
    if len(list_of_checkpoints) != 0:
        step_checkpoints = [ckpt for ckpt in list_of_checkpoints if ckpt.startswith('step-') and ckpt.endswith('.safetensors')]
        if len(step_checkpoints) > 0:
            latest_checkpoint = max(step_checkpoints, key=lambda x: int(x.split('-')[1].split('.')[0]))
            import re
            step_match = re.search(r'step-(\d+)', latest_checkpoint)
            if step_match:
                detected_step = int(step_match.group(1))
                args.start_step = detected_step
                print(f'[INFO] Auto-detected start_step={detected_step} from existing checkpoint in output directory: {latest_checkpoint}')

    if args.lora_checkpoint is None and latest_checkpoint is not None:
        args.lora_checkpoint = os.path.join(args.output_path, latest_checkpoint)
    if args.lora_checkpoint and args.start_step == 0:
        import re
        checkpoint_name = os.path.basename(args.lora_checkpoint)
        # Try to extract step number from filename (e.g., "step-650.safetensors")
        step_match = re.search(r'step-(\d+)', checkpoint_name)
        if step_match:
            detected_step = int(step_match.group(1))
            args.start_step = detected_step
            print(f'[INFO] Auto-detected start_step={detected_step} from checkpoint: {checkpoint_name}')
        else:
            print(f'[WARNING] Could not detect step number from checkpoint: {checkpoint_name}')
            print(f'[WARNING] Using default start_step=0. To specify manually, use --start_step')

    # Keep user-provided wandb_run_id if present; otherwise auto-detect from output_path on resume.
    requested_wandb_run_id = getattr(args, "wandb_run_id", None)
    if isinstance(requested_wandb_run_id, str):
        requested_wandb_run_id = requested_wandb_run_id.strip()
    args.wandb_run_id = requested_wandb_run_id or None

    if args.wandb_run_id:
        print(f"[INFO] Using user-provided wandb_run_id={args.wandb_run_id}")
    elif args.start_step > 0:
        wandb_run_id_path = os.path.join(args.output_path, "wandb_run_id.txt")
        if os.path.isfile(wandb_run_id_path):
            with open(wandb_run_id_path, "r", encoding="utf-8") as f:
                saved_wandb_run_id = f.read().strip()
            if saved_wandb_run_id:
                args.wandb_run_id = saved_wandb_run_id
                print(f"[INFO] Auto-detected wandb_run_id={saved_wandb_run_id} for resume")
        elif args.lora_checkpoint:
            print(f"[INFO] Resume checkpoint found but no wandb_run_id.txt at {wandb_run_id_path}; starting a new W&B run")

    # print(f'[INFO] Arguments: {args}')

    # Initialize model first to get access to VAE
    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        args=args,
    )
    print('[INFO] Model Initialized.')

    # gradient_buffer = None
    # if args.gradient_check:
    #     from diffsynth.trainers.utils import GradientBuffer
    #     gradient_buffer = GradientBuffer(max_size=5)
    #     print('[INFO] Gradient buffer initialized for gradient alignment checking')
    #     if not args.stochastic:
    #         print('[WARNING] Gradient checking is most useful with stochastic training (--stochastic flag)')
    gradient_buffer = None
    enable_alignment = bool(getattr(args, "gradient_check", False)) or bool(getattr(args, "grad_orthog", False))
    if enable_alignment:
        from diffsynth.trainers.utils import GradientBuffer
        gradient_buffer = GradientBuffer(
            max_size=getattr(args, "grad_buffer_size", 5),
            force_full_orthog=getattr(args, "force_full_orthog", False)
        )
        if getattr(args, "grad_orthog", False):
            print('[INFO] Gradient buffer initialized (orthog + alignment)')
        else:
            print('[INFO] Gradient buffer initialized (alignment only)')
        if not args.stochastic and not args.stochastic_hard_switch:
            print('[WARNING] Gradient alignment/orthog is most useful with stochastic training (--stochastic flag)')


    # Initialize dataset with optional text encoder for on-the-fly embedding
    if getattr(args, 't5_embed_on_the_fly', False):
        print('[INFO] Using on-the-fly prompt encoding via pipeline text encoder (kept on default device)')
        dataset = CustomImageDataset(args=args)
    else:
        dataset = CustomImageDataset(args=args)

    video_dataset_cls = CustomS2VVideoDataset if getattr(args, "s2v", False) else CustomUnpairedVideoDataset
    if getattr(args, "s2v", False):
        print("[INFO] S2V mode enabled: video batches will use segment reference images.")

    if args.stochastic or args.stochastic_hard_switch:
        dataset2 = video_dataset_cls(num_frames=args.num_frames, height=args.height, width=args.width, args=args)
        train_dataset = CombinedDataset(dataset2, dataset)
    elif args.i2v_bootstrap:
        dataset2 = video_dataset_cls(num_frames=args.num_frames, height=args.height, width=args.width, args=args)
        train_dataset = CombinedDataset(dataset, dataset2)
    else:
        train_dataset = dataset
    print(f'[INFO] Dataset Loaded, {len(train_dataset)} samples found.')
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        start_step=args.start_step
    )

    optimizer = torch.optim.AdamW(model.trainable_modules(),
                                    lr=args.learning_rate,
                                    weight_decay=args.weight_decay)

    # If resuming, set initial_lr in optimizer param_groups to fix scheduler initialization
    if args.start_step > 0:
        for param_group in optimizer.param_groups:
            param_group['initial_lr'] = args.learning_rate
        print(f'[INFO] Set initial_lr={args.learning_rate} in optimizer param_groups for resume')

    # Initialize scheduler based on lr_scheduler argument
    if args.lr_scheduler == "cosine_annealing":
        # Calculate total training steps
        total_steps = args.num_epochs * len(train_dataset) // args.batch_size
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_steps,
            eta_min=args.lr_min
        )
        print(f'[INFO] Using CosineAnnealingLR scheduler with T_max={total_steps}, eta_min={args.lr_min}')
    elif args.lr_scheduler == "cosine_annealing_warmup":
        # With multi-GPU, warmup_steps=1200 completes at global_step=300 (with 4 GPUs)
        # This means scheduler internally progresses 4x faster than global_step
        num_gpus = int(os.environ.get("WORLD_SIZE", "1"))

        # For resume: global_step=400 means scheduler has progressed 1600 steps
        scheduler_last_epoch = (args.start_step * num_gpus - 1) if args.start_step > 0 else -1

        scheduler = get_cosine_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=1200,  # Completes at global_step 300 with 4 GPUs
            num_training_steps=120000,  # Completes at global_step 30000 with 4 GPUs
            last_epoch=scheduler_last_epoch
        )

        if args.start_step > 0:
            print(f'[INFO] Resuming cosine_annealing_warmup from global_step={args.start_step} '
                  f'(scheduler last_epoch={scheduler_last_epoch})')
    elif args.lr_scheduler == "onecycle":
        len_of_data = len(train_dataset) // args.batch_size
        pct_start = 2000 / len_of_data
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=0.00005, steps_per_epoch=len_of_data, epochs=1, pct_start=pct_start
        )
    elif args.lr_scheduler == "cosine_annealing_warm_restarts":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=args.T_0,
            T_mult=args.T_mult,
            eta_min=args.lr_min
        )
        print(f'[INFO] Using CosineAnnealingWarmRestarts scheduler with T_0={args.T_0}, T_mult={args.T_mult}, eta_min={args.lr_min}')
    else:
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
        print('[INFO] Using ConstantLR scheduler')

    print('[INFO] Model, Optimizer, Scheduler Initialized.. NOW Launching Training Task')
    launch_training_task(
        train_dataset, model, model_logger, optimizer, scheduler,
        num_epochs=args.num_epochs,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        save_steps=args.save_steps,
        find_unused_parameters=args.find_unused_parameters,
        num_workers=args.dataset_num_workers,
        batch_size=args.batch_size,
        video_batch_size=args.video_batch_size,
        args=args,  # Pass args to launch_training_task
        gradient_buffer=gradient_buffer  # Pass the gradient buffer
    )
