#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONHASHSEED=101 TOKENIZERS_PARALLELISM=false
PY="${PMM_PYTHON:-python}"
cmd="${1:-audit}"
if (($#)); then shift; fi
case "$cmd" in
  audit) export CUDA_VISIBLE_DEVICES=""; exec "$PY" -Bu pmm/audit.py "$@" ;;
  fit|inference|compare) ;;
  *) echo 'Use audit, fit, inference or compare' >&2; exit 2 ;;
esac
exec 9>>"../baselines/common/.ctom.lock"
flock -n 9 || { echo 'GPU experiment already active' >&2; exit 1; }
exec "$PY" -Bu "pmm/$cmd.py" "$@"
