# Original v1 inference

This directory preserves the first release. For the current CogVideoX, Wan2.1 and Wan2.2 adapters, use the [project demos](../README.md#run-a-demo).

To run v1, extract the [original adapter](https://drive.google.com/file/d/190lmjS_tPmutSruDmgGthyg_N5wRF3Nl/view?usp=sharing) and prepare a 720 × 480 image. From the repository root, run

```bash
python src/inference.py \
  --ref_img_path subject.png \
  --checkpoint_path ./disentangled_s2v_ckpt \
  --prompt "<cls> A toy car driving along the coast" \
  --output_dir ./outputs/v1
```
