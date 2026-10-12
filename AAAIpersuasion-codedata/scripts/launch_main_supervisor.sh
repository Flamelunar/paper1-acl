#!/usr/bin/env bash
set -euo pipefail

cd /app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata
result_root=/app/hzj/liujianjian/ljj-1-paper/AAAI_main_results_qwen3_14b
mkdir -p "$result_root/supervisor"
nohup /app/hzj/anaconda3/envs/ljj/bin/python -u scripts/main_supervisor.py --poll-seconds 60 \
  > "$result_root/supervisor/main_launcher.log" 2>&1 < /dev/null &
printf '%s\n' "$!"
