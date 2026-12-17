#!/usr/bin/env bash
# Fetch the training data once, then launch the selected recipe.
set -euo pipefail
cd "$(dirname "$0")/.."
model="${1:-}"
case "$model" in
  cogvideox|wan21|wan22) shift ;;
  *) echo 'Usage: bash scripts/train.sh {cogvideox|wan21|wan22} [trainer options]' >&2; exit 2 ;;
esac
root="${DATA_DIR:-$PWD/data}"
output="${RUN_DIR:-$PWD/outputs/train-$model}"
preview=()
if [[ "${1:-}" == "--dry-run" ]]; then
  preview=(--dry-run)
  shift
fi
python scripts/prepare_data.py --output "$root" --workers "${DOWNLOAD_WORKERS:-4}" "${preview[@]}"
exec python s2v.py train --model "$model" \
  --image-root "$root/images" --image-metadata "$root/pairs.json" \
  --video-root "$root/videos" --video-metadata "$root/videos.json" \
  --output "$output" "${preview[@]}" -- "$@"
