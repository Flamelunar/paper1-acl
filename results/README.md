# Our-PMM 实验结果与完整性清单

[主实验均值和样本标准差](summary-main.csv) · [消融](summary-ablation.csv) · [固定深度](summary-depth.csv) · [164 组索引](manifest.csv) · [原件对照表](source-map.csv) · [适配器](../weights/) · [PDF、Excel 和实验方案](reports/)

| 测试集 | Qwen2.5-7B-Instruct | Qwen3.5-9B | Olmo-3-7B-Instruct |
|---|---|---|---|
| CToMPersu | [24 组](CToMPersu-300/Qwen2.5-7B-Instruct/) | [24 组](CToMPersu-300/Qwen3.5-9B/) | [24 组](CToMPersu-300/Olmo-3-7B-Instruct/) |
| DailyPersuasion | [24 组](DailyPersuasion-300/Qwen2.5-7B-Instruct/) | [24 组](DailyPersuasion-300/Qwen3.5-9B/) | [24 组](DailyPersuasion-300/Olmo-3-7B-Instruct/) |

主实验按数据集、劝说者、方法和种子查找。每个组合有 Direct、CoT、ToMAP、Strategic、MA²P、SFT、SFT + GRPO、Our-PMM 八种方法。受方固定为 Llama-3.1-8B-Instruct，离线裁判为 Phi-4。PMM 的世界模型为 Qwen3.5-9B。逐种子成绩见 [101](seed-101.csv)、[202](seed-202.csv)、[303](seed-303.csv)。

| 项目 | 已有记录 | 核验结果 |
|---|---|---|
| 主实验 | 144 × 300 场 | 43,200 场，34 场无效 |
| 消融 | [CT](CToMPersu-300/Olmo-3-7B-Instruct/ablation/) 和 [DP](DailyPersuasion-300/Olmo-3-7B-Instruct/ablation/) 各 5 组 | Direct 和 Our-PMM 共 4 组复用主实验，新增 1,800 场 |
| [固定深度](DailyPersuasion-300/Olmo-3-7B-Instruct/fixed-depth/) | B=3，D 从 1 到 5 | 独立评测 1,500 场，包括 D=3 |
| [单卡计时](CToMPersu-300/Olmo-3-7B-Instruct/cost/) | 5 × 50 场 | 单列 250 场，不做裁判评测 |
| 逐场输出 | 160 份对话、配置、指标、异常和计时文件各一套 | 155 份判分文件含 186,000 条逐轮判定，105 份搜索记录含 122,000 次决策 |
| 最终权重 | 劝说者 6 份，世界模型 2 份 | SHA-256 与评测配置及发布包一致 |

按测试索引核对每组场景 ID、四轮对话、判分和计时。46,500 场独立质量评测中有 567 场无效，均保留在分母内。SelfSelect 有 533/600 场出现无效选择，[959 次事件](self-issues.csv)可在同一场重复发生。按逐场判分重算成功率、首轮成功率和平均轮数，与三张汇总表一致。

## 文件和范围

- dialogues.jsonl 为对话，judgements.jsonl 保存逐轮结构化判定和首次成功轮次，search.jsonl 随方法提供。metrics.json、config.json、timing.jsonl 和 exceptions.jsonl 保存指标、参数、计时与异常。无异常时文件可为空。
- manifest.csv 中 path、reuse 和 adapter_file 均以仓库根目录为起点。复用组保留原始 source.json。原件内的历史路径、config_sha256 和 checksums_sha256 对应原归档。当前交付文件以 source-map.csv 记录的 SHA-256 为准。两个交付包分别通过 23 和 1,089 条校验，重复文件只存一次。原始路径版 CSV 在 [original](reports/original/)。
- 本次归档覆盖所提供的三项实验及计时。未附完整训练日志、中间检查点、优化器状态、所有失败重试的独立目录、逐轮裁判自由文本和卡时核算的完整调度日志。无法从交付包确认这些原件是否仍留存在原实验服务器。EOS 恢复材料见 [protocol](protocol/eos/)。
- [首轮发布](../release/q35/)仅对应 seed 101。根目录 RESULTS.md 属于旧版。基础模型分发范围见[下载说明](../release/q35/README.md)。
