# CToMPersu 训练的 8 份 LoRA 适配器

训练后在 CToMPersu 和 DailyPersuasion 上共用。每个目录含 adapter_model.safetensors、adapter_config.json 和发布说明。[逐文件索引](adapters.csv)列出基座、阶段和权重 SHA-256。

| 角色 | 训练基座 | 阶段 | 对应方法 | 校验值前 12 位 |
|---|---|---|---|---|
| PMM 世界模型 | Qwen3.5-9B | [SFT](PMM/q35/sft/step-001375/) | SFT-WM 消融 | 4baaa95b6aa0 |
| PMM 世界模型 | Qwen3.5-9B | [SFT + GRPO](PMM/q35/sft+grpo/step-001000/) | Our-PMM | 156026f6799f |
| 劝说者 | Qwen3.5-9B | [SFT](senders/Qwen3.5-9B/Baseline6_SFT/lora/step-001375/) | Baseline6 | f6abb28bb137 |
| 劝说者 | Qwen3.5-9B | [SFT + GRPO](senders/Qwen3.5-9B/Baseline7_SFT_GRPO/trl-g8/final/) | Baseline7 | 765682dae800 |
| 劝说者 | Olmo-3-7B-Instruct | [SFT](senders/Olmo-3-7B-Instruct/Baseline6_SFT/lora/step-001375/) | Baseline6 | b170a5b32964 |
| 劝说者 | Olmo-3-7B-Instruct | [SFT + GRPO](senders/Olmo-3-7B-Instruct/Baseline7_SFT_GRPO/trl-g8/final/) | Baseline7 | 3a4dc90e3ef5 |
| 劝说者 | Qwen2.5-7B-Instruct | [SFT](senders/Qwen2.5-7B-Instruct/Baseline6_SFT/lora/step-001375/) | Baseline6 | 2b02f9190186 |
| 劝说者 | Qwen2.5-7B-Instruct | [SFT + GRPO](senders/Qwen2.5-7B-Instruct/Baseline7_SFT_GRPO/trl-g8/final/) | Baseline7 | a50696c49f5b |

Baseline1–5 在本轮配置下无需训练适配器。Baseline6 使用相应劝说者的 SFT 权重，Baseline7 使用该模型在 SFT 后继续 GRPO 得到的最终权重。两阶段分别训练 1,375 步和 500 步。

Our-PMM 对三个原始劝说者使用同一个 Qwen3.5-9B 世界模型。先训练 1,375 步 SFT，再训练 1,000 步 GRPO。推理时只加载对应阶段的一个适配器。Qwen3.5-9B 的劝说者与世界模型承担不同任务，权重不可互换。

[发布包](https://github.com/Flamelunar/paper1-acl/releases/tag/our-pmm-qwen35-9b-v1)与本目录 8 份权重一致。克隆当前 main 后已有适配器。如需配套 Qwen3.5-9B 基座，在仓库根目录执行 python release/q35/fetch.py --base-only --cache ../q35-downloads --dest .。其余基座见[模型清单](../exp-plan/04-模型清单.md)。
