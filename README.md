# Learning Zero-Shot Subject-Driven Video Generation Using 1% Compute

**ECCV 2026** · [Paper](https://arxiv.org/abs/2504.17816) · [Project page](https://carpedkm.github.io/projects/disentangled_sub/) · [Hugging Face weights](https://huggingface.co/carpedkm/disentangled-subject-to-vid)

[Run a demo](#run-a-demo) · [Train a LoRA](#train-a-lora) · [Download data](https://huggingface.co/datasets/carpedkm/disentangled-s2v-training-data)

Daneul Kim, Jingxu Zhang, Wonjoon Jin, Sunghyun Cho, Qi Dai, Jaesik Park, Chong Luo

Give the model a subject image and describe a new scene. The model learns identity from paired images and motion from a separate set of videos. At inference time, one reference image is enough to introduce a new subject.

## Choose a model

Both backbones support inference and joint LoRA training through [`s2v.py`](s2v.py). Each checkpoint contains the adapter only. Use its matching backbone and the conditioning code in this repository.

| `--model` | Base model | Public adapter | Output | Guidance |
| --- | --- | --- | --- | --- |
| `cogvideox` | [CogVideoX-5B](https://huggingface.co/THUDM/CogVideoX-5b) | [LoRA · rank 128](https://huggingface.co/carpedkm/disentangled-subject-to-vid/blob/main/cogvideox/checkpoint-4000/pytorch_lora_weights_transformer.safetensors) | 720 × 480, 49 frames at 8 fps | CFG 6.0 |
| `wan22` | [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | [LoRA · rank 32](https://huggingface.co/carpedkm/disentangled-subject-to-vid/blob/main/wan22/step-5200.safetensors) | 1280 × 704, 81 frames at 16 fps | Image 2.5, text 5.0 |

## Wan2.2 inference update

The public **Wan2.2-TI2V-5B** preset uses Phantom-style classifier-free guidance (CFG). It controls the reference image and text separately, with scales of **2.5** and **5.0** respectively.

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

## Run a demo

Try a reference image and prompt from our project demos. This command downloads the matching adapter and writes the video to `outputs/pig-surf.mp4`.

```bash
python s2v.py demo pig-surf
```

Each example uses a bundled reference image and the original prompt and seed from a project demo or evaluation. These previews use the released adapters and 50 sampling steps. Click a reference image to open the full-size input.

| Reference | Model, prompt and command | Output |
| :---: | --- | :---: |
| [<img src="examples/inputs/stmv_pig.png" width="144" alt="Pig reference">](examples/inputs/stmv_pig.png) | **CogVideoX-5B** · Seed 2025<br>A pig surfing on a blue wave.<br><br>`python s2v.py demo pig-surf` | [<img src="examples/previews/pig-surf.gif" width="260" alt="A pig surfing on a blue wave.">](examples/previews/pig-surf.gif) |
| [<img src="examples/inputs/dr_shirts.png" width="144" alt="Hawaiian shirt reference">](examples/inputs/dr_shirts.png) | **Wan2.2-TI2V-5B** · Seed 42<br>A street musician, wearing a Hawaiian shirt, strums a ukulele on a busy boardwalk, filling the air with cheerful island tunes.<br><br>`python s2v.py demo hawaiian-shirt` | [<img src="examples/previews/hawaiian-shirt.gif" width="260" alt="A street musician, wearing a Hawaiian shirt, strums a ukulele on a busy boardwalk, filling the air with cheerful island tunes.">](examples/previews/hawaiian-shirt.gif) |
| [<img src="examples/inputs/streamer.jpg" width="144" alt="Portrait reference">](examples/inputs/streamer.jpg) | **Wan2.2-TI2V-5B** · Seed 42<br><details><summary>A streamer wearing red headphones speaks into a microphone in a neon-lit room. Full prompt</summary>The video features a young man who appears to be a content creator or streamer. he is wearing a green sleeveless top and red headphones. The background is illuminated with vibrant neon lights, predominantly in shades of purple and blue, creating a lively and energetic atmosphere. The man is seated in front of a microphone, suggesting he is recording a podcast, streaming a live broadcast, or engaging in some form of online communication. The setting appears to be a well-lit room with a curtain and a lamp visible in the background, adding to the cozy and inviting ambiance. The man's expression and body language indicate he is actively speaking or singing into the microphone, possibly sharing his thoughts, stories, or performing music. The overall scene conveys a sense of engagement and interaction, likely aimed at an audience who is tuned in to his content.</details><code>python s2v.py demo headphones</code> | [<img src="examples/previews/headphones.gif" width="260" alt="A streamer wearing red headphones speaks into a microphone in a neon-lit room.">](examples/previews/headphones.gif) |
| [<img src="examples/inputs/stmv_pig.png" width="144" alt="Pig reference">](examples/inputs/stmv_pig.png) | **Wan2.2-TI2V-5B** · Seed 42<br>A pig eagerly chases a butterfly across a meadow, its ears flopping with each step.<br><br>`python s2v.py demo pig-meadow` | [<img src="examples/previews/pig-meadow.gif" width="260" alt="A pig eagerly chases a butterfly across a meadow, its ears flopping with each step.">](examples/previews/pig-meadow.gif) |
| [<img src="examples/inputs/dr_dog.png" width="144" alt="Dog reference">](examples/inputs/dr_dog.png) | **Wan2.2-TI2V-5B** · Seed 42<br>A dog races through the waves on the beach, splashing water with every excited step.<br><br>`python s2v.py demo dog-beach` | [<img src="examples/previews/dog-beach.gif" width="260" alt="A dog races through the waves on the beach, splashing water with every excited step.">](examples/previews/dog-beach.gif) |
| [<img src="examples/inputs/chosen_bluecar.png" width="144" alt="Blue car reference">](examples/inputs/chosen_bluecar.png) | **Wan2.2-TI2V-5B** · Seed 2029<br>A blue car skids through a snowy mountain pass, kicking up powder as it drifts around icy turns.<br><br>`python s2v.py demo car-snow` | [<img src="examples/previews/car-snow.gif" width="260" alt="A blue car skids through a snowy mountain pass, kicking up powder as it drifts around icy turns.">](examples/previews/car-snow.gif) |

The [example settings](examples/examples.json) include the input paths, prompts, models, and seeds. Use `--output` to choose a filename or `--dry-run` to inspect the command before loading the model.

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

### Start from the public training data

Run this block on a Linux machine with Python 3.11 and four BF16-capable NVIDIA GPUs. Choose one backbone by setting `MODEL`. All data downloads are public.

```bash
git clone https://github.com/carpedkm/disentangled-subject-to-vid.git
cd disentangled-subject-to-vid
python3.11 -m venv .venv
source .venv/bin/activate
bash installer.sh

MODEL=wan22  # or cogvideox
export DATA_DIR="$PWD/data"
export RUN_DIR="$PWD/outputs/train-$MODEL"
bash scripts/train.sh "$MODEL"
```

If you already completed [installation](#install), run `bash scripts/train.sh wan22` or `bash scripts/train.sh cogvideox` from the repository root. The [launcher](scripts/train.sh) prepares the data, builds matching caption files and starts Accelerate. It reuses the same data for both models.

**Storage** — The download is about 1.07 TB. Use a volume with roughly 2 TB free for the data, extraction workspace and model files. Change `DATA_DIR` before running the command if necessary. To inspect the plan without downloading anything, run `bash scripts/train.sh wan22 --dry-run`.

| Public data | Files | Used for |
| --- | --- | --- |
| [Omini 200K left](https://huggingface.co/datasets/carpedkm/omini1280left/tree/main/chunks) · [right](https://huggingface.co/datasets/carpedkm/omini1280right/tree/main/chunks) | 99 + 74 parts | Paired 1280-pixel images of the same subject |
| [Pexels 4K](https://huggingface.co/datasets/carpedkm/pexels4000vid) | 4,000 videos | Motion |
| [Training captions](https://huggingface.co/datasets/carpedkm/disentangled-s2v-training-data) | Omini and Pexels JSONL | Captions and filename matching for both backbones |

[Data preparation](scripts/prepare_data.py) verifies SHA-256 against a [pinned manifest](scripts/training_data.json), reads the split Zstandard archives in order, and removes each downloaded archive after extraction. Rerun the same command after an interruption. Use `python scripts/prepare_data.py --output ./data` for preparation only, or add `--keep-archives` to retain the compressed files.

The loaders use matching left and right images with captions. The caption index excludes 60 Omini records and one Pexels video with blank captions, leaving 3,999 captioned videos. Both recipes encode captions during training.

### Hardware and settings

Use a fresh `RUN_DIR` for a new experiment. Wan loads the latest adapter when it finds existing checkpoints in that directory. W&B defaults to offline mode. For a single GPU, select the single-process configuration and smaller batches after installation.

```bash
export CUDA_VISIBLE_DEVICES=0
export S2V_ACCELERATE_CONFIG="$PWD/backends/single_gpu.yaml"
bash scripts/train.sh wan22 --batch_size 1 --video_batch_size 1
# For CogVideoX, use the following command instead.
# bash scripts/train.sh cogvideox --train_batch_size 1 --video_batch_size 1
```

| Recipe | Image / video batch | Video batch probability | Learning rate | Adapter checkpoints |
| --- | --- | --- | --- | --- |
| [CogVideoX](backends/cogvideox/train.sh) | 32 / 4 | 0.2 | 5e-5 | Every 50 steps, `checkpoint-*/pytorch_lora_weights_transformer.safetensors` |
| [Wan2.2](backends/wan22/scripts/train_wan22.sh) | 56 / 4 | 0.2 | 1e-4 | Every 100 steps, `step-*.safetensors` |

For multi-GPU settings, edit the [CogVideoX](backends/cogvideox/accelerate_config.yaml) or [Wan](backends/wan22/accelerate_config.yaml) Accelerate config.

<details>
<summary>Use your own images and videos</summary>

Prepare paired images showing the same subject in two contexts. Use a separate collection of captioned videos. Both recipes decode files on the fly and use the following layout.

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

With `s2v.py train`, pass trainer options after `--`, for example `-- --train_batch_size 4 --video_batch_size 1` for CogVideoX or `-- --batch_size 4 --video_batch_size 1` for Wan. Wan can also use `--video-embeddings DIR` before the separator. Each `DIR/clip01.pt` should contain a `prompt_emb` tensor of shape `(1, 512, 4096)`. Without this option it encodes the captions during training.

</details>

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
