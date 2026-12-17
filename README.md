# Learning Zero-Shot Subject-Driven Video Generation Using 1% Compute

**ECCV 2026** · [Paper](https://arxiv.org/abs/2504.17816) · [Project page](https://carpedkm.github.io/projects/disentangled_sub/) · [Video gallery](https://carpedkm.github.io/projects/disentangled_sub/gallery.html) · [Hugging Face weights](https://huggingface.co/carpedkm/disentangled-subject-to-vid)

Daneul Kim, Jingxu Zhang, Wonjoon Jin, Sunghyun Cho, Qi Dai, Jaesik Park, Chong Luo

Give the model a subject image and describe a new scene. The model learns identity from paired images and motion from a separate set of videos. At inference time, one reference image is enough to introduce a new subject.

[![Examples of subject-driven video generation](assets/s2v_teaser.gif)](https://carpedkm.github.io/projects/disentangled_sub/)

## Choose a model

Both backbones support inference and joint LoRA training through [`s2v.py`](s2v.py). Each checkpoint contains the adapter only. Use its matching backbone and the conditioning code in this repository.

| `--model` | Base model | Public adapter | Output | Guidance |
| --- | --- | --- | --- | --- |
| `cogvideox` | [CogVideoX-5B](https://huggingface.co/THUDM/CogVideoX-5b) | [Step 4000, rank 128](https://huggingface.co/carpedkm/disentangled-subject-to-vid/blob/main/cogvideox/checkpoint-4000/pytorch_lora_weights_transformer.safetensors) | 720 × 480, 49 frames at 8 fps | CFG 6.0 |
| `wan22` | [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | [Step 5200, rank 32](https://huggingface.co/carpedkm/disentangled-subject-to-vid/blob/main/wan22/step-5200.safetensors) | 1280 × 704, 81 frames at 16 fps | Image 2.5, text 5.0 |

## Wan2.2 inference update

The public **Wan2.2-TI2V-5B** preset uses the step 5200 adapter with Phantom-style classifier-free guidance (CFG). It controls the reference image and text separately, with scales of **2.5** and **5.0** respectively.

| Wan2.2-5B inference | OpenS2V-Eval v1.1 Single-Domain total ↑ | Change |
| --- | ---: | ---: |
| [ECCV 2026 paper](https://carpedkm.github.io/projects/disentangled_sub/quantitative.html#opens2v) | 56.8 | — |
| **Improved release · separate image and text CFG** | **59.2** | **+2.4 points** |

The paper reports 56.84. On the 90-video evaluation, the improved preset scored 59.22 using either NaturalScore trial 2 or 3. With all three NaturalScore trials averaged, the total was 59.15. All other metric inputs were held fixed across these recalculations.

The [guidance implementation](backends/wan22/diffsynth/pipelines/wan_video.py#L536-L572) combines predictions with no reference, the reference alone, and both reference and prompt. The [evaluation launcher](backends/wan22/scripts/run_opens2v.sh) uses the same settings as the released preset.

## Install

Use Linux x86-64, Python 3.11, and an NVIDIA GPU with BF16 support. Start in a fresh environment.

```bash
git clone https://github.com/carpedkm/disentangled-subject-to-vid.git
cd disentangled-subject-to-vid
python3.11 -m venv .venv
source .venv/bin/activate
bash installer.sh
```

The installer selects PyTorch 2.7.1 with CUDA 12.6 and installs the local [Diffusers fork](diffusers/). If you already have a compatible PyTorch and torchvision pair, run `INSTALL_TORCH=0 bash installer.sh`. Keep the local fork active for CogVideoX.

## Generate a video

Put a reference photo at `subject.png`. Choose one command and describe the subject, action, and scene in plain text. The pipeline adds its own subject token.

```bash
python s2v.py infer --model cogvideox \
  --image subject.png --prompt "A toy car driving along the coast" \
  --output outputs/cog.mp4

python s2v.py infer --model wan22 \
  --image subject.png --prompt "A toy car driving along the coast" \
  --output outputs/wan.mp4
```

- Both presets use seed 42 and 50 sampling steps. Override them with `--seed` and `--steps`. Select a GPU with `CUDA_VISIBLE_DEVICES`. Existing videos are protected unless you pass `--overwrite`.
- The launcher fetches the selected adapter from a pinned Hugging Face revision into `checkpoints/` and verifies its [SHA-256 digest](https://huggingface.co/carpedkm/disentangled-subject-to-vid/blob/main/SHA256SUMS). To fetch it separately, run `python s2v.py download --model wan22` or substitute `cogvideox`. Use `--checkpoint /path/to/adapter.safetensors` for your own weights.
- CogVideoX loads its backbone and `openai/clip-vit-base-patch16` from Hugging Face. Its `--base` accepts a model ID or local backbone directory.
- Wan loads the DiT and VAE from `Wan-AI/Wan2.2-TI2V-5B` and the UMT5 encoder and tokenizer from `Wan-AI/Wan2.1-T2V-1.3B` via ModelScope into `models/`. For cached inference pass `--base /path/to/models` pointing to the directory containing `Wan-AI/`.

For a batch of OpenS2V single-domain examples, first download the Wan adapter and populate its model cache. Then set `OPENS2V_ROOT` to the directory containing `Single-Domain_Eval.json` and `Images/` and run `bash backends/wan22/scripts/run_opens2v.sh`. This generates videos for evaluation. The benchmark data and scoring models are separate.

## Train a LoRA

Prepare paired images showing the same subject in two contexts. Use a separate collection of captioned videos. The training data is not bundled. Both recipes decode files on the fly and use the following layout.

```text
data/
├── images/
│   ├── left_images_1280/left_1.png
│   └── right_images_1280/right_1.png
├── pairs.json
├── videos/clip01.mp4
└── videos.json
```

In `pairs.json`, use the numeric filename ID as the key. `description_0` describes the left image and `description_1` the right.

```json
{"1": {"description_0": "A red toy car on a shelf.", "description_1": "The red toy car on a road."}}
```

In `videos.json`, use the filename stem for the key so both loaders can locate the clip.

```json
{"clip01": {"filename": "clip01.mp4", "text": "A sailboat turns toward the harbor."}}
```

The example shows one record of each type. Supply more examples than the respective batch sizes. Choose a model and a new output directory for each run.

```bash
MODEL=cogvideox  # or wan22
python s2v.py train --model "$MODEL" \
  --image-root data/images --image-metadata data/pairs.json \
  --video-root data/videos --video-metadata data/videos.json \
  --output "outputs/train-$MODEL"
```

| Recipe | Image / video batch | Video batch probability | Learning rate | Adapter checkpoints |
| --- | --- | --- | --- | --- |
| [CogVideoX](backends/cogvideox/train.sh) | 32 / 4 | 0.2 | 5e-5 | Every 50 steps, `checkpoint-*/pytorch_lora_weights_transformer.safetensors` |
| [Wan2.2](backends/wan22/scripts/train_wan22.sh) | 56 / 4 | 0.2 | 1e-4 | Every 100 steps, `step-*.safetensors` |

The launchers use Accelerate with four GPUs by default. For a single GPU, set `export S2V_ACCELERATE_CONFIG="$PWD/backends/single_gpu.yaml"` in the repository root and reduce both batch sizes. For other configurations, adjust `num_processes` and `distributed_type` in the [CogVideoX](backends/cogvideox/accelerate_config.yaml) or [Wan](backends/wan22/accelerate_config.yaml) configuration for your hardware. Use a fresh Wan output directory to avoid automatically loading the latest step. W&B defaults to offline mode.

Pass trainer options after `--`, for example `-- --train_batch_size 4 --video_batch_size 1` for CogVideoX or `-- --batch_size 4 --video_batch_size 1` for Wan. Wan can also use `--video-embeddings DIR` before the separator. Each `DIR/clip01.pt` should contain a `prompt_emb` tensor of shape `(1, 512, 4096)`. Without this option it encodes the captions during training.

## Checks and earlier releases

We tested both public adapters on A100 GPUs with two sampling steps and checked the decoded frame counts, resolution, and frame rate. Short, single-GPU training runs on synthetic data also produced adapters matching all 676 CogVideoX and 600 Wan tensor names and shapes. These checks exercise the code paths. They do not measure video quality or reproduce the full training runs.

Append `--dry-run` to a launcher command to inspect it without downloading weights or using a GPU. After installation, run `python -m unittest discover -s tests -v` for offline launcher, dataset, and small-model forward and backward tests.

The [v1 inference code](src/inference.py) uses the [original checkpoint](https://drive.google.com/file/d/190lmjS_tPmutSruDmgGthyg_N5wRF3Nl/view?usp=sharing). Extract it and supply a 720 × 480 reference image.

```bash
bash s2v_inference_demo.sh subject.png ./disentangled_s2v_ckpt "A toy car driving along the coast" ./outputs/v1
```

## Acknowledgements

This project builds on [CogVideoX](https://github.com/THUDM/CogVideo), [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Diffusers](https://github.com/huggingface/diffusers), and [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio). Our data sources include [OminiControl](https://github.com/Yuanshi9815/OminiControl) and [Pexels](https://huggingface.co/datasets/jovianzm/Pexels-400k). Please follow the terms of the base models and datasets you use.

## Citation

```bibtex
@inproceedings{kim2026learning,
  author    = {Kim, Daneul and Zhang, Jingxu and Jin, Wonjoon and Cho, Sunghyun and Dai, Qi and Park, Jaesik and Luo, Chong},
  title     = {Learning Zero-Shot Subject-Driven Video Generation Using 1\% Compute},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```
