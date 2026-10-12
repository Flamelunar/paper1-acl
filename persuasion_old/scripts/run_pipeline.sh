#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-/home1/liujianjian/anaconda3/envs/ljj/bin/python}"
STAGE="${1:-}"
if [[ -z "$STAGE" ]]; then
  echo "Usage: $0 {prepare|sft|evaluate|grpo|merge} [arguments...]" >&2
  exit 2
fi
shift

case "$STAGE" in
  prepare)
    exec "$PYTHON_BIN" prepare_data.py "$@"
    ;;
  sft)
    exec "$PYTHON_BIN" train_sft.py "$@"
    ;;
  evaluate)
    exec "$PYTHON_BIN" evaluate.py "$@"
    ;;
  grpo)
    exec "$PYTHON_BIN" train_grpo.py "$@"
    ;;
  merge)
    exec "$PYTHON_BIN" merge_adapter.py "$@"
    ;;
  *)
    echo "Unknown stage: $STAGE" >&2
    echo "Usage: $0 {prepare|sft|evaluate|grpo|merge} [arguments...]" >&2
    exit 2
    ;;
esac
