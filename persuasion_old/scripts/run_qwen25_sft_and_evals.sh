#!/usr/bin/env bash
# Run the requested jobs strictly in order on the single visible GPU.
# A failed stage stops the pipeline so later evaluation never uses a missing
# or partially merged Qwen SFT model.
set -euo pipefail

ROOT=/home1/liujianjian/persuasion_new
PYTHON=${PYTHON:-python}
GPU=${CUDA_VISIBLE_DEVICES:-2}
export CUDA_VISIBLE_DEVICES="$GPU"
# GPU is also the physical index in this one-GPU launch.  Wait rather than
# competing with another user's active CUDA jobs and risking an OOM.
GPU_INDEX=${GPU_INDEX:-$GPU}
MIN_FREE_GPU_MIB=${MIN_FREE_GPU_MIB:-51200}

QWEN_BASE=/data1/liujianjian/model/Qwen2.5-7B-Instruct
QWEN_ROOT=/data1/liujianjian/persuasion-new/qwen25
GEMMA_BASE=/data1/liujianjian/model/gemma-4-E4B-it
GEMMA_SFT=/data1/liujianjian/persuasion-new/gemma4/sft_merged

GEMMA_OUTPUT_ROOT=$ROOT/eval/outputs/gemma4
QWEN_OUTPUT_ROOT=$ROOT/eval/outputs/qwen2_5

mkdir -p "$QWEN_ROOT/logs" "$GEMMA_OUTPUT_ROOT/base" "$GEMMA_OUTPUT_ROOT/sft" \
  "$QWEN_OUTPUT_ROOT/base" "$QWEN_OUTPUT_ROOT/sft"

run_stage() {
  printf '\n[%s] %s\n' "$(date '+%F %T')" "$1"
}

wait_for_gpu_capacity() {
  while true; do
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_INDEX" | tr -d ' ')
    if [[ "$free_mib" =~ ^[0-9]+$ ]] && (( free_mib >= MIN_FREE_GPU_MIB )); then
      printf '[%s] GPU %s has %s MiB free (required: %s MiB)\n' \
        "$(date '+%F %T')" "$GPU_INDEX" "$free_mib" "$MIN_FREE_GPU_MIB"
      return
    fi
    printf '[%s] Waiting for GPU %s: %s MiB free; need %s MiB. Retrying in 30s.\n' \
      "$(date '+%F %T')" "$GPU_INDEX" "${free_mib:-unknown}" "$MIN_FREE_GPU_MIB"
    sleep 30
  done
}

wait_for_gpu_capacity

run_stage "1/3: Qwen2.5-7B-Instruct SFT"
"$PYTHON" "$ROOT/train_sft.py" \
  --model "$QWEN_BASE" \
  --output-dir "$QWEN_ROOT/sft_adapter" \
  --merged-output "$QWEN_ROOT/sft_merged" \
  --resume-from-checkpoint \
  >> "$QWEN_ROOT/logs/sft.log" 2>&1

run_stage "2/3: Gemma4 base/SFT world-model evaluation (100 items)"
"$PYTHON" "$ROOT/eval/0-generate-persuasion-data.py" \
  --mode world_model \
  --max_items 100 \
  --world_model_paths "$GEMMA_SFT" "$GEMMA_BASE" \
  --output_files \
    "$GEMMA_OUTPUT_ROOT/sft/persuasion_sft.json" \
    "$GEMMA_OUTPUT_ROOT/base/persuasion_base.json" \
  --model-placement auto \
  >> "$GEMMA_OUTPUT_ROOT/base+sft.log" 2>&1

run_stage "3/3: Qwen2.5 base/SFT world-model evaluation (100 items)"
"$PYTHON" "$ROOT/eval/0-generate-persuasion-data.py" \
  --mode world_model \
  --max_items 100 \
  --world_model_paths "$QWEN_BASE" "$QWEN_ROOT/sft_merged" \
  --output_files \
    "$QWEN_OUTPUT_ROOT/base/persuasion_base.json" \
    "$QWEN_OUTPUT_ROOT/sft/persuasion_sft.json" \
  --model-placement auto \
  >> "$QWEN_OUTPUT_ROOT/base+sft.log" 2>&1

run_stage "Completed: Qwen SFT, Gemma4 evaluation, and Qwen2.5 evaluation"
