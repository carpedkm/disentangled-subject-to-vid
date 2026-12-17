# Inference

Follow the [installation steps](../README.md#install) first.

Run one command from the repository root. The Wan2.2 example uses the bundled Hawaiian shirt image. For the other examples, supply your own `subject.png`.

```bash
python s2v.py infer --model wan22 \
  --image examples/inputs/dr_shirts.png \
  --prompt "A street musician, wearing a Hawaiian shirt, strums a ukulele on a busy boardwalk, filling the air with cheerful island tunes." \
  --seed 42 \
  --output outputs/hawaiian-shirt.mp4

python s2v.py infer --model cogvideox \
  --image subject.png --prompt "A toy car driving along the coast" \
  --output outputs/cog.mp4

python s2v.py infer --model wan21 \
  --image subject.png --prompt "A fox walking in the moonlight" \
  --output outputs/wan21.mp4
```

## Options

- Describe the subject, action and scene in plain text. The pipeline adds the subject token.
- All three presets use seed 42 and 50 sampling steps. Override them with `--seed` and `--steps`. Select a GPU with `CUDA_VISIBLE_DEVICES`. Existing videos are protected unless you pass `--overwrite`.
- The launcher fetches the selected adapter from a pinned Hugging Face revision into `checkpoints/` and verifies its [SHA-256 digest](https://huggingface.co/carpedkm/disentangled-subject-to-vid/blob/main/SHA256SUMS). To fetch it separately, run `python s2v.py download --model wan22` or substitute `wan21` or `cogvideox`. Use `--checkpoint /path/to/adapter.safetensors` for your own weights.
- CogVideoX loads its backbone and `openai/clip-vit-base-patch16` from Hugging Face. Its `--base` accepts a model ID or local backbone directory.
- Wan downloads the selected backbone and VAE via ModelScope into `models/`. Both Wan models use the UMT5 encoder and tokenizer from `Wan-AI/Wan2.1-T2V-1.3B`. For cached inference pass `--base /path/to/models` pointing to the directory containing `Wan-AI/`.

## Wan presets

| Model | Reference conditioning | Image CFG | Text CFG |
| --- | --- | ---: | ---: |
| Wan2.1-T2V-1.3B | Append a reference latent | 1.0 | 4.0 |
| Wan2.2-TI2V-5B | Condition the first frame | 2.5 | 5.0 |

The Wan2.1 adapter is the checkpoint used for the paper’s [240-video VBench evaluation](https://carpedkm.github.io/projects/disentangled_sub/quantitative.html#vbench). The Wan2.2 preset includes the [updated guidance](../README.md#wan22-results).

## OpenS2V-Eval

To generate the Single-Domain videos, point `OPENS2V_ROOT` to the folder containing `Single-Domain_Eval.json` and `Images/`. Run these commands from the repository root.

```bash
export OPENS2V_ROOT=/path/to/OpenS2V-Eval
export WAN_MODEL=wan21  # or wan22
python s2v.py download --model "$WAN_MODEL"
bash backends/wan/scripts/run_opens2v.sh --allow_download
```

Set `GPUS=0,1,2,3` to distribute generation across four GPUs. Scoring requires the separate benchmark tools.
