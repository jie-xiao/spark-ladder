#!/usr/bin/env bash
# SFT 入口。用法:
#   scripts/sft.sh train.jsonl [more.jsonl ...] --base-ckpt ckpt/best.pt --eval-data eval.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-$PWD/src}"
python3 -m spark_ladder.sft --config configs/sft.yaml "$@"
