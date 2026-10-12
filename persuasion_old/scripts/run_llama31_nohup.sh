#!/usr/bin/env bash

set -uo pipefail

PROJECT_DIR="/home1/liujianjian/persuasion_new"
RUN_DIR="/data1/liujianjian/persuasion-new/llama31"
LOG_DIR="${RUN_DIR}/logs"

mkdir -p "${LOG_DIR}"
cd "${PROJECT_DIR}"

export CUDA_VISIBLE_DEVICES=2
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

echo "[$(date -Iseconds)] pipeline started on CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[$(date -Iseconds)] starting SFT"

python train_sft.py \
  --model /data1/liujianjian/model/Meta-Llama-3.1-8B-Instruct \
  --output-dir "${RUN_DIR}/sft_adapter" \
  --merged-output "${RUN_DIR}/sft_merged" \
  --resume-from-checkpoint \
  2>&1 | tee -a "${LOG_DIR}/sft.log"
sft_status=${PIPESTATUS[0]}
echo "[$(date -Iseconds)] SFT exit code: ${sft_status}"

if (( sft_status != 0 )); then
  echo "[$(date -Iseconds)] SFT failed; GRPO will not start"
  exit "${sft_status}"
fi

echo "[$(date -Iseconds)] starting GRPO"
python train_grpo.py \
  --sft-adapter "${RUN_DIR}/sft_adapter" \
  --output-dir "${RUN_DIR}/grpo_adapter" \
  --merged-output "${RUN_DIR}/grpo_merged" \
  --max-steps 400 \
  --resume-from-checkpoint \
  2>&1 | tee -a "${LOG_DIR}/grpo.log"
grpo_status=${PIPESTATUS[0]}
echo "[$(date -Iseconds)] GRPO exit code: ${grpo_status}"

if (( grpo_status != 0 )); then
  exit "${grpo_status}"
fi

echo "[$(date -Iseconds)] pipeline completed successfully"
