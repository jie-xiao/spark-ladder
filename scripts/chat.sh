#!/usr/bin/env bash
# 本地对话 REPL
#   scripts/chat.sh --ckpt sft_ckpt/best.pt --vocab vocab/vocab_64k.csv
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-$PWD/src}"
python3 -m spark_ladder.chat "$@"
