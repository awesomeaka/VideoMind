#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
PYTHON="${VIDEOMIND_PYTHON:-python}"
tag=${1:-$(date +%Y%m%d_%H%M%S)}
[[ "$tag" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
mkdir -p logs
for run in "charades_test_$tag" "qv_val_$tag"; do
    if [[ -e outputs/eval/$run ]]; then
        echo "Refusing to overwrite $run. Choose a fresh tag." >&2
        exit 2
    fi
done
for pair in charades:test qv:val; do
    dataset=${pair%:*}
    split=${pair#*:}
    name="${dataset}_${split}_$tag"
    echo "START $name $(date -Is)"
    "$PYTHON" -u -m videomind evaluate --dataset "$dataset" --split "$split" --run "$name" \
        --gpus 4 5 6 7 --window 5 --topk 10 --batch-size 32 --max-side 640
done
echo "FINISHED $tag $(date -Is)"
