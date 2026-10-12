#!/usr/bin/env bash
set -euo pipefail
accel_root=/app/hzj/liujianjian/ljj-1-paper/acceleration_validation
/app/hzj/anaconda3/envs/ljj/bin/python "$accel_root/prepare_runtime.py"
export CUDA_VISIBLE_DEVICES=0,1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/tmp/aaai_acceleration_20261007/packages
export TRITON_CACHE_DIR=/tmp/aaai_acceleration_20261007/cache
export TMPDIR=/tmp/aaai_acceleration_20261007/tmp
exec /app/hzj/anaconda3/envs/ljj/bin/python -u "$accel_root/serve_accelerated.py" --config /app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata/configs/main_experiment_single_step_priority_v11_20261007_eval169.json --port 18389
