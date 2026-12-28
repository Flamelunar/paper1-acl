#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONHASHSEED=101 TOKENIZERS_PARALLELISM=false
export PMM_MODELS="${PMM_MODELS:-$PWD/../models}"
export PMM_WORLD_MODEL="${PMM_WORLD_MODEL:-$PMM_MODELS/Qwen3.5-9B}"
export PMM_PERSUADER="${PMM_PERSUADER:-$PMM_MODELS/Qwen2.5-7B-Instruct}"
export PMM_PERSUADEE="${PMM_PERSUADEE:-$PMM_MODELS/Llama-3.1-8B-Instruct}"
export PMM_JUDGE="${PMM_JUDGE:-$PMM_MODELS/phi-4}"
PY="${PMM_PYTHON:-python}"
cmd="${1:-audit}"
if (($#)); then shift; fi
case "$cmd" in
  audit) export CUDA_VISIBLE_DEVICES=""; exec "$PY" -Bu pmm/audit.py "$@" ;;
  fit|inference|compare) ;;
  *) echo 'Use audit, fit, inference or compare' >&2; exit 2 ;;
esac
# fit and inference lock the physical GPU and the resolved output in Python.
if [[ "$cmd" == compare ]]; then
  exec 9>>"../baselines/common/.ctom.lock"
  flock 9
fi
exec "$PY" -Bu "pmm/$cmd.py" "$@"
