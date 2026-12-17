# Inference

Follow the [installation steps](../README.md#install) first.

Put a reference photo at `subject.png`. Choose one command and describe the subject, action, and scene in plain text. The pipeline adds its own subject token.

```bash
python s2v.py infer --model cogvideox \
  --image subject.png --prompt "A toy car driving along the coast" \
  --output outputs/cog.mp4

python s2v.py infer --model wan22 \
  --image subject.png --prompt "A toy car driving along the coast" \
  --output outputs/wan.mp4
```

## Options

- Both presets use seed 42 and 50 sampling steps. Override them with `--seed` and `--steps`. Select a GPU with `CUDA_VISIBLE_DEVICES`. Existing videos are protected unless you pass `--overwrite`.
- The launcher fetches the selected adapter from a pinned Hugging Face revision into `checkpoints/` and verifies its [SHA-256 digest](https://huggingface.co/carpedkm/disentangled-subject-to-vid/blob/main/SHA256SUMS). To fetch it separately, run `python s2v.py download --model wan22` or substitute `cogvideox`. Use `--checkpoint /path/to/adapter.safetensors` for your own weights.
- CogVideoX loads its backbone and `openai/clip-vit-base-patch16` from Hugging Face. Its `--base` accepts a model ID or local backbone directory.
- Wan loads the DiT and VAE from `Wan-AI/Wan2.2-TI2V-5B` and the UMT5 encoder and tokenizer from `Wan-AI/Wan2.1-T2V-1.3B` via ModelScope into `models/`. For cached inference pass `--base /path/to/models` pointing to the directory containing `Wan-AI/`.

## OpenS2V-Eval

For a batch of OpenS2V single-domain examples, first download the Wan adapter and populate its model cache. Then set `OPENS2V_ROOT` to the directory containing `Single-Domain_Eval.json` and `Images/` and run `bash backends/wan22/scripts/run_opens2v.sh`. This generates videos for evaluation. The benchmark data and scoring models are separate.
