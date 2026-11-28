#!/usr/bin/env bash
# 预训练入口。需先准备：vocab/vocab_64k.csv 与 datasets/text/*.txt
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-$PWD/src}"
python3 -m spark_ladder.pretrain --config configs/pretrain.yaml "$@"
