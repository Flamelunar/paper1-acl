#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONHASHSEED=101 TOKENIZERS_PARALLELISM=false
export PMM_MODELS="${PMM_MODELS:-$PWD/models}"
export PMM_WORLD_MODEL="${PMM_WORLD_MODEL:-$PMM_MODELS/Qwen3.5-9B}"
export PMM_JUDGE="${PMM_JUDGE:-$PMM_MODELS/phi-4}"
export PMM_PERSUADEE="${PMM_PERSUADEE:-$PMM_MODELS/Llama-3.1-8B-Instruct}"
export PMM_PERSUADER="$PMM_MODELS/Qwen2.5-7B-Instruct"
wm() { bash our-pmm/run.sh "$@"; }
evaluate_case() { wm inference "$@" --batch "${BATCH:-1}"; }
case "${1:-check}" in
 check) if [[ -f prepare.py ]]; then python prepare.py; fi; python check.py; python verify35.py; wm audit ;;
 fit)
   for sender in Qwen2.5-7B-Instruct Qwen3.5-9B Olmo-3-7B-Instruct; do
     export PMM_PERSUADER="$PMM_MODELS/$sender"
     if [[ "$sender" != Qwen2.5-7B-Instruct || -z "${PMM_SFT:-}" ]]; then
       python baselines/Baseline6_SFT/train.py
     fi
     python baselines/Baseline7_SFT_GRPO/official.py
   done
   export PMM_PERSUADER="$PMM_MODELS/Qwen2.5-7B-Instruct"
   wm fit sft --run q35
   wm fit grpo --run q35 ;;
 main)
   for sender in Qwen2.5-7B-Instruct Qwen3.5-9B Olmo-3-7B-Instruct; do
     export PMM_PERSUADER="$PMM_MODELS/$sender"
     methods=(direct cot tomap strategic ma2p sft grpo)
     for ds in ctom daily inspired; do
       for seed in 101 202 303; do
         for method in "${methods[@]}" pmm; do
           evaluate_case --method "$method" --dataset "$ds" --seed "$seed"
         done
       done
     done
   done
   python summarize35.py ;;
 ablate)
   for sender in Qwen2.5-7B-Instruct Olmo-3-7B-Instruct; do
     export PMM_PERSUADER="$PMM_MODELS/$sender"
     for stage in self base sft; do evaluate_case "$stage"; done
   done ;;
 no-analysis|no-anchor)
   wm fit grpo --variant "$1" --sft-run q35 --run "$1"
   evaluate_case grpo --run "$1" ;;
 *) echo "Choose check, fit, main, ablate, no-analysis or no-anchor" >&2; exit 2 ;;
esac
