#!/usr/bin/env bash
# Runs every Python step for real on a tiny model. CPU only, a few minutes.
# Usage: ./smoke_test.sh [work-folder]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="${1:-$here/smoke}"
mkdir -p "$work" && cd "$work"
python "$here/make_tiny_model.py" --model-dir tiny-base --data tiny-data.jsonl
python "$here/train.py" --model tiny-base --data tiny-data.jsonl --output tiny-tuned \
  --epochs 30 --batch-size 16 --grad-accum 1 --lr 1e-3
bash "$here/convert.sh" ./tiny-tuned ./out
python "$here/run_model.py" out/model.litertlm --data tiny-data.jsonl \
  --prompt "Turn on the flashlight" "Where is Pune" "Open wifi settings" \
  --eval 47 --min-accuracy 0.8
