"""Offline launcher tests. No GPU, model cache, or credentials required."""

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import s2v


class LauncherTest(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.enterContext(patch.dict(os.environ, HF_HUB_OFFLINE="0"))
        self.root = Path(workspace.name).resolve()
        self.image = self.root / "subject photo.png"
        self.checkpoint = self.root / "adapter.safetensors"
        self.output = self.root / "my video.mp4"
        self.image.touch()
        self.checkpoint.write_bytes(b"adapter")
        self.args = [
            "--image",
            str(self.image),
            "--checkpoint",
            str(self.checkpoint),
            "--prompt",
            "A toy car on the coast",
            "--output",
            str(self.output),
        ]

    def test_offline_cog_cache(self):
        hub = Mock()
        hub.snapshot_download.return_value = str(self.root)
        with patch.dict(sys.modules, huggingface_hub=hub), patch.dict(os.environ, HF_HUB_OFFLINE="1"):
            model_id = "THUDM/CogVideoX-5b"
            self.assertEqual(s2v.cog_base(model_id, True), model_id)
            self.assertEqual(s2v.cog_base(str(self.root), False), str(self.root))
            self.assertEqual(s2v.cog_base(model_id, False), str(self.root))
            hub.snapshot_download.assert_called_once_with(model_id, local_files_only=True)

    def test_dispatch(self):
        for model in s2v.ADAPTERS:
            with self.subTest(model=model), patch.object(s2v, "launch") as launch:

                def run(cmd, dry):
                    self.assertFalse(dry)
                    self.assertTrue(Path(cmd[1]).is_file())
                    self.assertIn(self.checkpoint, cmd)
                    if model in ("wan21", "wan22"):
                        manifest = cmd[cmd.index("--manifest_json") + 1]
                        (sample,) = json.loads(manifest.read_text())
                        self.assertEqual(sample["output_name"], self.output.name)
                        self.assertEqual(sample["image_path"], str(self.image))
                        self.assertEqual(sample["prompt"], self.args[5])
                        self.assertEqual(cmd[cmd.index("--preset") + 1], model)
                    else:
                        self.assertIn(self.image, cmd)
                        self.assertIn(self.output, cmd)
                    self.output.write_bytes(b"video")

                launch.side_effect = run
                s2v.main(["infer", "--model", model, *self.args])
                launch.assert_called_once()
                self.output.unlink()

    def test_wan_presets(self):
        from backends.wan.scripts import infer

        for model, height, width, image, text, vae, backbone in (
            ("wan21", 480, 832, 1.0, 4.0, "Wan2.1_VAE.pth", "Wan-AI/Wan2.1-T2V-1.3B"),
            ("wan22", 704, 1280, 2.5, 5.0, "Wan2.2_VAE.pth", "Wan-AI/Wan2.2-TI2V-5B"),
        ):
            args = ["infer", "--preset", model, "--lora_path", str(self.checkpoint)]
            with self.subTest(model=model), patch.object(sys, "argv", args):
                cfg = infer.parse_args()
                self.assertTrue(cfg.phantom_cfg)
                self.assertEqual((cfg.height, cfg.width, cfg.fps, cfg.num_frames), (height, width, 16, 81))
                self.assertEqual((cfg.image_cfg_scale, cfg.text_cfg_scale), (image, text))
                self.assertEqual(cfg.no_tiled, model == "wan21")
                configs, tokenizer = infer.make_wan_model_configs(cfg, dict, True)
                self.assertEqual(configs[0]["model_id"], backbone)
                self.assertEqual(configs[2]["origin_file_pattern"], vae)
                self.assertEqual(tokenizer["model_id"], "Wan-AI/Wan2.1-T2V-1.3B")

    def test_bundled_demos(self):
        folder = s2v.ROOT / "examples"
        examples = json.loads((folder / "examples.json").read_text())
        self.assertEqual({row["model"] for row in examples.values()}, set(s2v.ADAPTERS))
        for name, row in examples.items():
            with self.subTest(example=name), patch.object(s2v, "infer") as run:
                s2v.main(["demo", name])
                args = run.call_args.args[0]
                self.assertEqual(args.model, row["model"])
                self.assertEqual(args.prompt, row["prompt"])
                self.assertEqual(args.seed, row["seed"])
                self.assertEqual(args.steps, 50)
                self.assertEqual(args.image, folder / row["image"])
                self.assertTrue(args.image.is_file())
                self.assertEqual(args.output, s2v.ROOT / "outputs" / f"{name}.mp4")
                with contextlib.redirect_stdout(io.StringIO()):
                    s2v.main(["demo", name, "--seed", "0", "--output", str(self.output)])
                self.assertEqual(run.call_args.args[0].seed, 0)
                self.assertEqual(run.call_args.args[0].output, self.output)

    def test_demo_typo(self):
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
            patch.object(s2v, "adapter") as load,
        ):
            s2v.main(["demo", "missing-example"])
        load.assert_not_called()

    def test_prevent_overwrite(self):
        self.output.touch()
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
            patch.object(s2v, "launch") as launch,
        ):
            s2v.main(["infer", "--model", "wan22", *self.args])
        launch.assert_not_called()

    def test_train(self):
        metadata = self.root / "metadata.json"
        metadata.write_text("{}")
        for model in s2v.ADAPTERS:
            with self.subTest(model=model), patch.object(s2v, "launch") as launch:
                flag = "--num_epochs" if model in ("wan21", "wan22") else "--num_train_epochs"
                s2v.main(
                    [
                        "train",
                        "--model",
                        model,
                        "--image-root",
                        str(self.root),
                        "--video-root",
                        str(self.root),
                        "--image-metadata",
                        str(metadata),
                        "--video-metadata",
                        str(metadata),
                        "--output",
                        str(self.root / "run"),
                        "--",
                        flag,
                        "1",
                    ]
                )
                cmd, dry, env = launch.call_args.args
                self.assertTrue(cmd[1].is_file())
                if model == "cogvideox":
                    self.assertIn(model, cmd[1].parts)
                else:
                    self.assertIn("wan", cmd[1].parts)
                    self.assertEqual(env["WAN_MODEL"], model)
                self.assertEqual(cmd[2:], [flag, "1"])
                self.assertFalse(dry)
                self.assertEqual(env["IMAGE_ROOT"], str(self.root))
                self.assertEqual(env["VIDEO_METADATA"], str(metadata))

    def test_verify_download(self):
        path = "adapter.safetensors"
        digest = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        hub = Mock()
        hub.hf_hub_download.return_value = self.checkpoint
        with patch.dict(sys.modules, huggingface_hub=hub), patch.dict(s2v.ADAPTERS, fake=(path, digest)):
            self.assertEqual(s2v.adapter("fake", None, False), self.checkpoint)
            self.assertEqual(hub.hf_hub_download.call_args.kwargs["revision"], s2v.REVISION)
            self.checkpoint.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                s2v.adapter("fake", None, False)
