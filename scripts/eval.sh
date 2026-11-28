#!/usr/bin/env bash
# 评估：掩码 PPL + 裸续写探针
#   scripts/eval.sh --ckpt sft_ckpt/best.pt --vocab vocab/vocab_64k.csv \
#     --eval-data data/eval.jsonl --prompt "秋天..." --n-tokens 80
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-$PWD/src}"
python3 -m spark_ladder.evaluate "$@"
