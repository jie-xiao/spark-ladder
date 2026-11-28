#!/usr/bin/env bash
# 教师蒸馏数据生成。凭据只走环境变量:
#   export SPARK_TEACHER_API_KEY=...
#   export SPARK_TEACHER_MODEL=qwen3.8-27b
#   export SPARK_TEACHER_BASE_URL=http://127.0.0.1:30000/v1   # 可选
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PYTHONPATH:-$PWD/src}"
python3 -m spark_ladder.teacher --config configs/teacher.yaml "$@"
