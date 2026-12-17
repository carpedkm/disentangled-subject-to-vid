# Training

We trained the original model on 128 A100 GPUs. We also tested the same training recipe on four A100 GPUs.

## Public training data

Run this block on a Linux machine with Python 3.11 and four BF16-capable NVIDIA GPUs. Choose one backbone by setting `MODEL`. All data downloads are public.

```bash
git clone https://github.com/carpedkm/disentangled-subject-to-vid.git
cd disentangled-subject-to-vid
python3.11 -m venv .venv
source .venv/bin/activate
bash installer.sh

MODEL=wan22  # wan21, wan22 or cogvideox
export DATA_DIR="$PWD/data"
export RUN_DIR="$PWD/outputs/train-$MODEL"
bash scripts/train.sh "$MODEL"
```

For later runs, set `MODEL` and `RUN_DIR` and repeat the last command. The three models share one data directory.

**Storage** — The download is about 1.07 TB. Use a volume with roughly 2 TB free for the data, extraction workspace and model files. Change `DATA_DIR` before running the command if necessary. To inspect the plan without downloading anything, run `bash scripts/train.sh wan22 --dry-run`.

| Public data | Files | Used for |
| --- | --- | --- |
| [Omini 200K left](https://huggingface.co/datasets/carpedkm/omini1280left/tree/main/chunks) · [right](https://huggingface.co/datasets/carpedkm/omini1280right/tree/main/chunks) | 99 + 74 parts | Paired views of the same subject |
| [Pexels 4K](https://huggingface.co/datasets/carpedkm/pexels4000vid) | 4,000 videos | Motion |
| [Training captions](https://huggingface.co/datasets/carpedkm/disentangled-s2v-training-data) | Omini and Pexels JSONL | Captions matched to filenames |

We upscaled both images in each Omini pair to 1280 × 1280 with the [FLUX.1-dev ControlNet Upscaler](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Upscaler).

The [download script](../scripts/prepare_data.py) verifies each archive against the [checksums](../scripts/training_data.json). Rerun the command to resume a download. To prepare data without starting training, use `python scripts/prepare_data.py --output ./data`.

## Hardware and settings

Use a fresh `RUN_DIR` for a new experiment. Wan loads the latest adapter when it finds existing checkpoints in that directory. W&B defaults to offline mode. For a single GPU, select the single-process configuration and smaller batches after installation.

```bash
export CUDA_VISIBLE_DEVICES=0
export S2V_ACCELERATE_CONFIG="$PWD/backends/single_gpu.yaml"
# For Wan2.1, change wan22 to wan21.
bash scripts/train.sh wan22 --batch_size 1 --video_batch_size 1
# For CogVideoX, use the following command instead.
# bash scripts/train.sh cogvideox --train_batch_size 1 --video_batch_size 1
```

| Recipe | Image / video batch | Video batch probability | Learning rate | Adapter checkpoints |
| --- | --- | --- | --- | --- |
| [CogVideoX](../backends/cogvideox/train.sh) | 32 / 4 | 0.2 | 5e-5 | Every 50 steps, `checkpoint-*/pytorch_lora_weights_transformer.safetensors` |
| [Wan2.1](../backends/wan/scripts/train.sh) | 48 / 6 | 0.2 | 1e-4 | Every 100 steps, `step-*.safetensors` |
| [Wan2.2](../backends/wan/scripts/train.sh) | 56 / 4 | 0.2 | 1e-4 | Every 100 steps, `step-*.safetensors` |

For multi-GPU settings, edit the [CogVideoX](../backends/cogvideox/accelerate_config.yaml) or [Wan](../backends/wan/accelerate_config.yaml) Accelerate config.

## Use your own images and videos

Prepare paired images showing the same subject in two contexts. Use a separate collection of captioned videos. All three recipes decode files on the fly and use the following layout.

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

Supply more image pairs and videos than their respective batch sizes.

```bash
MODEL=cogvideox  # wan21, wan22 or cogvideox
python s2v.py train --model "$MODEL" \
  --image-root data/images --image-metadata data/pairs.json \
  --video-root data/videos --video-metadata data/videos.json \
  --output "outputs/train-$MODEL"
```

With `s2v.py train`, pass trainer options after `--`, for example `-- --train_batch_size 4 --video_batch_size 1` for CogVideoX or `-- --batch_size 4 --video_batch_size 1` for Wan. Wan can also use `--video-embeddings DIR` before the separator. Each `DIR/clip01.pt` should contain a `prompt_emb` tensor of shape `(1, 512, 4096)`. Without this option it encodes the captions during training.
