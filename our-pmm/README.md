# Our-PMM

从[仓库根目录](../README.md)执行训练和评测。训练样本位于 [data/PMM](../data/PMM/)，固定场景划分位于 [data/CToMPersu](../data/CToMPersu/)。所有模型使用本地目录。

```bash
bash our-pmm/run.sh fit sft --run q35
bash our-pmm/run.sh fit grpo --run q35
bash our-pmm/run.sh inference grpo --run q35 --dataset ctom --seed 101
```

默认训练输出位于仓库的 `weights/PMM/q35/{sft,sft+grpo}`，评测输出位于 `results/q35/eval/`。完整主实验请使用根目录的 reproduce.sh。
