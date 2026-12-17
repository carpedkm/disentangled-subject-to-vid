# Learning Zero-Shot Subject-Driven Video Generation Using 1% Compute

**ECCV 2026** · [Paper](https://arxiv.org/abs/2504.17816) · [Project page](https://carpedkm.github.io/projects/disentangled_sub/) · [Checkpoints](https://huggingface.co/carpedkm/disentangled-subject-to-vid)

Daneul Kim, Jingxu Zhang, Wonjoon Jin, Sunghyun Cho, Qi Dai, Jaesik Park, Chong Luo

Generate a video from a single reference image and a text prompt. We train on paired images to learn subject identity and on captioned videos to learn motion.

[Examples](#run-a-demo) · [Models](#choose-a-model) · [Training](#train-a-lora) · [Citation](#citation)

## Install

Use Linux, Python 3.11 and an NVIDIA GPU with BF16 support.

```bash
git clone https://github.com/carpedkm/disentangled-subject-to-vid.git
cd disentangled-subject-to-vid
python3.11 -m venv .venv
source .venv/bin/activate
bash installer.sh
```

## Run a demo

Each command uses a bundled image, prompt and seed. The first run downloads the model and adapter. Videos are saved to `outputs/`.

| Reference | Prompt and command | Result |
| :---: | :--- | :---: |
| [<img src="examples/inputs/dr_shirts.png" width="124" alt="Hawaiian shirt">](examples/inputs/dr_shirts.png) | **Wan2.2**<br>A street musician, wearing a Hawaiian shirt, strums a ukulele on a busy boardwalk, filling the air with cheerful island tunes.<br><br><code>python s2v.py demo hawaiian-shirt</code> | [<img src="examples/previews/hawaiian-shirt.gif" width="280" alt="Hawaiian shirt video">](examples/previews/hawaiian-shirt.gif) |
| [<img src="examples/inputs/streamer.jpg" width="124" alt="Man wearing red headphones">](examples/inputs/streamer.jpg) | **Wan2.2**<br><details><summary>A streamer wearing red headphones speaks into a microphone in a neon-lit room. (Full prompt)</summary>The video features a young man who appears to be a content creator or streamer. he is wearing a green sleeveless top and red headphones. The background is illuminated with vibrant neon lights, predominantly in shades of purple and blue, creating a lively and energetic atmosphere. The man is seated in front of a microphone, suggesting he is recording a podcast, streaming a live broadcast, or engaging in some form of online communication. The setting appears to be a well-lit room with a curtain and a lamp visible in the background, adding to the cozy and inviting ambiance. The man's expression and body language indicate he is actively speaking or singing into the microphone, possibly sharing his thoughts, stories, or performing music. The overall scene conveys a sense of engagement and interaction, likely aimed at an audience who is tuned in to his content.</details><code>python s2v.py demo headphones</code> | [<img src="examples/previews/headphones.gif" width="280" alt="Man wearing red headphones video">](examples/previews/headphones.gif) |
| [<img src="examples/inputs/fox.png" width="124" alt="Fox">](examples/inputs/fox.png) | **Wan2.1**<br>A fox sneaks through a moonlit meadow, its fur glowing under the soft silver light of the full moon.<br><br><code>python s2v.py demo fox-moon</code> | [<img src="examples/previews/fox-moon.gif" width="280" alt="Fox walking in moonlight">](examples/previews/fox-moon.gif) |
| [<img src="examples/inputs/stmv_pig.png" width="124" alt="Pig">](examples/inputs/stmv_pig.png) | **CogVideoX**<br>A pig surfing on a blue wave.<br><br><code>python s2v.py demo pig-surf</code> | [<img src="examples/previews/pig-surf.gif" width="280" alt="Pig video">](examples/previews/pig-surf.gif) |
| [<img src="examples/inputs/stmv_pig.png" width="124" alt="Pig">](examples/inputs/stmv_pig.png) | **Wan2.2**<br>A pig eagerly chases a butterfly across a meadow, its ears flopping with each step.<br><br><code>python s2v.py demo pig-meadow</code> | [<img src="examples/previews/pig-meadow.gif" width="280" alt="Pig video">](examples/previews/pig-meadow.gif) |
| [<img src="examples/inputs/dr_dog.png" width="124" alt="Dog">](examples/inputs/dr_dog.png) | **Wan2.2**<br>A dog races through the waves on the beach, splashing water with every excited step.<br><br><code>python s2v.py demo dog-beach</code> | [<img src="examples/previews/dog-beach.gif" width="280" alt="Dog video">](examples/previews/dog-beach.gif) |

See [all prompts and seeds](examples/examples.json).

## Generate a video

Run the Hawaiian shirt demo with Wan2.2. To try your own subject, change `--image` and `--prompt`.

```bash
python s2v.py infer --model wan22 \
  --image examples/inputs/dr_shirts.png \
  --prompt "A street musician, wearing a Hawaiian shirt, strums a ukulele on a busy boardwalk, filling the air with cheerful island tunes." \
  --seed 42 \
  --output outputs/hawaiian-shirt.mp4
```

## Choose a model

| Model ID | Backbone | Adapter | Video |
| --- | --- | --- | --- |
| `cogvideox` | [CogVideoX-5B](https://huggingface.co/THUDM/CogVideoX-5b) | [Rank 128](https://huggingface.co/carpedkm/disentangled-subject-to-vid/blob/main/cogvideox/checkpoint-4000/pytorch_lora_weights_transformer.safetensors) | 720 × 480, 49 frames at 16 fps |
| `wan21` | [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) | [Rank 32](https://huggingface.co/carpedkm/disentangled-subject-to-vid/blob/main/wan21/adapter.safetensors) | 832 × 480, 81 frames at 16 fps |
| `wan22` | [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | [Rank 32](https://huggingface.co/carpedkm/disentangled-subject-to-vid/blob/main/wan22/step-5200.safetensors) | 1280 × 704, 81 frames at 16 fps |

Use the model ID with `--model` for inference or pass it to the training script. See the [inference guide](docs/inference.md) for local weights and sampling options.

### Wan2.2 results

The improved preset uses separate guidance scales for the reference image (2.5) and text (5.0).

| Wan2.2-5B | [OpenS2V-Eval v1.1 Single-Domain](https://carpedkm.github.io/projects/disentangled_sub/quantitative.html#opens2v) ↑ |
| --- | ---: |
| ECCV 2026 paper | 56.8 |
| **Separate image and text CFG** | **59.2** |

## Train a LoRA

After [installation](#install), choose a model and run the following commands. The script downloads the public data, matches captions and starts training.

```bash
MODEL=wan22  # wan21, wan22 or cogvideox
export DATA_DIR="$PWD/data"
export RUN_DIR="$PWD/outputs/train-$MODEL"
bash scripts/train.sh "$MODEL"
```

The default setup uses four GPUs. Allow about 2 TB of free space for the 1.07 TB download, extraction and model files. See the [training guide](docs/training.md) for single-GPU settings and custom datasets.

| Public data | Files | Used for |
| --- | --- | --- |
| [Omini 200K left](https://huggingface.co/datasets/carpedkm/omini1280left/tree/main/chunks) · [right](https://huggingface.co/datasets/carpedkm/omini1280right/tree/main/chunks) | 99 + 74 parts | Paired views of the same subject |
| [Pexels 4K](https://huggingface.co/datasets/carpedkm/pexels4000vid) | 4,000 videos | Motion |
| [Training captions](https://huggingface.co/datasets/carpedkm/disentangled-s2v-training-data) | Omini and Pexels JSONL | Captions matched to filenames |

We upscaled both images in each Omini pair to 1280 × 1280 with the [FLUX.1-dev ControlNet Upscaler](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Upscaler).

## Acknowledgements

This project builds on [CogVideoX](https://github.com/THUDM/CogVideo), [Wan2.1](https://github.com/Wan-Video/Wan2.1), [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Diffusers](https://github.com/huggingface/diffusers), and [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio). Our data sources include [OminiControl](https://github.com/Yuanshi9815/OminiControl) and [Pexels](https://huggingface.co/datasets/jovianzm/Pexels-400k). Please follow the terms of the base models and datasets you use.

## Citation

```bibtex
@inproceedings{kim2026learning,
  author    = {Kim, Daneul and Zhang, Jingxu and Jin, Wonjoon and Cho, Sunghyun and Dai, Qi and Park, Jaesik and Luo, Chong},
  title     = {Learning Zero-Shot Subject-Driven Video Generation Using 1\% Compute},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```
