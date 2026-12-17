"""One-block, randomly initialized CPU models and a pair of synthetic inputs."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import s2v


class ModelTests(unittest.TestCase):
    def setUp(self):
        paths = [str(s2v.MODELS / model) for model in ("cogvideox", "wan")]
        self.enterContext(patch.object(sys, "path", paths + sys.path))

    def test_sampler_epoch_ends(self):
        from itertools import islice
        from diffsynth.datasets import CustomBatchSampler as WanSampler
        from training.datasets import CustomBatchSampler as CogSampler

        for kind in (WanSampler, CogSampler):
            sampler = kind(5, 7, batch_size=2, video_batch_size=1)
            batches = list(islice(sampler, len(sampler) + 1))
            self.assertEqual(len(batches), len(sampler))
            for batch in batches:
                self.assertEqual(len(batch), 2 if batch[0] < 7 else 1)
                self.assertTrue(all((i < 7) == (batch[0] < 7) for i in batch))

    def test_image_pair(self):
        from diffsynth.datasets import CustomImageDataset
        from PIL import Image
        from training.datasets import ImageDataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for side in ("left", "right"):
                folder = root / (side + "_images_1280")
                folder.mkdir()
                Image.new("RGB", (800, 600), "red").save(folder / (side + "_1.png"))
                # A pair with no caption in the index must not enter either sampler.
                Image.new("RGB", (64, 64)).save(folder / (side + "_2.png"))
            meta = root / "pairs.json"
            meta.write_text(json.dumps({"1": {"description_0": "left view", "description_1": "right view"}}))
            cog = ImageDataset(
                instance_data_root=tmp,
                anno_path=str(meta),
                decode_image_on_the_fly=True,
                vae_add=True,
                omini200k_fixed=True,
                add_special=True,
            )
            self.assertEqual(len(cog), 1)
            self.assertEqual(cog[0]["instance_prompt"], "<cls> right view")
            args = SimpleNamespace(
                dataset_base_path=tmp,
                subset_count=-1,
                dataset_repeat=1,
                data_augmentation=False,
                use_item_text=False,
                t5_embed_on_the_fly=True,
                omini_metadata_path=str(meta),
                height=704,
                width=1280,
            )
            wan = CustomImageDataset(args)
            self.assertEqual(len(wan), 1)
            self.assertEqual(wan[0]["prompt"], "right view")
            self.assertEqual(wan[0]["reference_image"].size, (1280, 704))

    def test_cogvideox_inference_and_backward(self):
        import infer
        import torch
        from peft import LoraConfig, get_peft_model_state_dict
        from safetensors.torch import save_file

        def tiny():
            return infer.CogVideoXTransformer3DModel(
                num_layers=1,
                num_attention_heads=2,
                attention_head_dim=16,
                time_embed_dim=16,
                text_embed_dim=32,
                sample_width=8,
                sample_height=8,
                sample_frames=5,
                max_text_seq_length=8,
                use_rotary_positional_embeddings=True,
                customization=True,
                vae_add=True,
            )

        m = tiny()
        m.add_adapter(LoraConfig(r=4, lora_alpha=2, target_modules=infer.TARGETS))
        d = {"transformer." + k: t for k, t in get_peft_model_state_dict(m).items()}
        with tempfile.TemporaryDirectory() as f:
            save_file(d, f + "/test.safetensors")
            model = tiny()
            infer.attach_adapter(model, f + "/test.safetensors", rank=4, alpha=2)
        for train in (False, True):
            model.float().train(train)
            if train:
                model.enable_gradient_checkpointing()
            x = torch.randn(2, 2, 16, 8, 8)
            ref = torch.randn(2 if train else 1, 1, 16, 8, 8)
            pe = lambda n: (torch.ones(n, 16), torch.zeros(n, 16))
            z = model(
                x,
                ref,
                torch.randn(2, 8, 32),
                None,
                torch.tensor([1, 1]),
                image_rotary_emb=pe(32),
                ref_image_rotary_emb=pe(16),
                return_dict=False,
                customization=True,
                eval=not train,
                vae_add=True,
                pos_embed=True,
                layernorm_fix=True,
                joint_train=train,
                random_drop_full=train,
                random_drop_prob=0.0,
            )[0]
            self.assertEqual(z.shape, x.shape)
            self.assertTrue(torch.isfinite(z).all())
            if train:
                z.square().mean().backward()
                self.assertTrue(
                    any(p.grad is not None for name, p in model.named_parameters() if "lora_" in name)
                )

    def test_wan21_reference_and_backward(self):
        import torch
        from diffsynth.models.wan_video_dit import WanModel
        from diffsynth.pipelines.wan_video import model_fn_wan_video

        model = WanModel(
            has_image_input=False, patch_size=[1, 2, 2], in_dim=16, dim=64, ffn_dim=128,
            freq_dim=16, text_dim=32, out_dim=16, num_heads=2, num_layers=1, eps=1e-6,
            require_clip_embedding=False, require_vae_embedding=True,
        )
        x = torch.randn(1, 16, 2, 8, 8)
        y = torch.randn(1, 16, 1, 8, 8, requires_grad=True)
        z = model_fn_wan_video(
            None, model, latents=x, timestep=torch.tensor([10.0]),
            context=torch.randn(1, 8, 32), y=y,
        )
        self.assertEqual(z.shape, x.shape)
        z.square().mean().backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertGreater(y.grad.abs().sum().item(), 0)

    def test_wan22_inference_and_backward(self):
        import torch
        from diffsynth.models.wan_video_dit import WanModel

        model = WanModel(
            has_image_input=False,
            patch_size=[1, 2, 2],
            in_dim=48,
            dim=64,
            ffn_dim=128,
            freq_dim=16,
            text_dim=32,
            out_dim=48,
            num_heads=2,
            num_layers=1,
            eps=1e-6,
            seperated_timestep=True,
            require_clip_embedding=False,
            require_vae_embedding=False,
            fuse_vae_embedding_in_latents=True,
        )
        from diffsynth.pipelines.wan_video import model_fn_wan_video

        x = torch.randn(1, 48, 2, 8, 8)
        for train in (False, True):
            model.train(train)
            z = model_fn_wan_video(
                None,
                model,
                latents=x,
                timestep=torch.tensor([10.0]),
                context=torch.randn(1, 8, 32),
                first_frame=True,
                fuse_vae_embedding_in_latents=True,
                use_gradient_checkpointing=train,
            )
            self.assertEqual(z.shape, x.shape)
            self.assertTrue(torch.isfinite(z).all())
            if train:
                z.square().mean().backward()
                self.assertIsNotNone(model.patch_embedding.weight.grad)
