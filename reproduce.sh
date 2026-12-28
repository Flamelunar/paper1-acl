#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONHASHSEED=101 TOKENIZERS_PARALLELISM=false
count="${COUNT:-200}"
[[ "$count" == 200 || "$count" == 525 ]] || exit 2
python prepare.py
python check.py
bash our-pmm/run.sh audit
if [[ "${1:-check}" == check ]]; then exit 0; fi
[[ "$1" == all ]] || exit 2
python baselines/Baseline6_SFT/train.py
python baselines/Baseline7_SFT_GRPO/train.py --group-size 4
for m in direct cot tomap strategic ma2p sft grpo; do
  python baselines/benchmark.py "$m" --count "$count"
  bash our-pmm/run.sh compare --folder "../results/${m}_${count}"
done
bash our-pmm/run.sh fit sft --run main
bash our-pmm/run.sh fit grpo --run main
for stage in sft grpo; do
  bash our-pmm/run.sh inference "$stage" --run main --count "$count"
  bash our-pmm/run.sh compare --folder "runs/experiments/main/replay/${stage}_${count}"
done
