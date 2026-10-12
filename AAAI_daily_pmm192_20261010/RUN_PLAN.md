# DailyPersuasion PMM：运行计划与数据口径

## 最新状态：角色边界协议 v2

四套训练（SFT、GRPO-only、SFT+普通GRPO、PMM）均完成并独立核验，权重仍为 BF16，无需重训。
发现真实 Persuadee 回复中可能出现独占一行、没有冒号的 `assistant` 标签，原截断只覆盖带冒号标签，因而混入未来发言。现在统一截断两类角色边界，并通过回归检查；所有实验使用同一 v2 协议。
旧生成、评估及主表完整归档到 `results/archive/role_boundary_v1_1791592214`，其分数不再作为当前正式结果。生成重新从192个完整场景的空历史开始，不修补旧对话、不进行解析失败重试。
交接证据为 `supervisor/role_boundary_handoff.json`。独立完成审计新增协议版本检查和逐条公开发言边界检查。顺序仍为三个 PMM 主实验优先，随后九个消融实验。

当前运行目录：`/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010`。
仅使用 GPU 0、1，所有模型 BF16。旧论文的模型和实验文件保留。

## 数据

原始来源：paper2 的 `0-paper-2024DailyPersuasion/data/DailyPersuasion_full_version.json`。
以场景内容哈希标识场景，检查 SFT / RL / dev / test 场景级互斥。

| 分区 | 场景数 | 决策样本数 | 用途 |
|---|---:|---:|---|
| SFT 适配 | 2,000 | 4,000 | 学习候选劝说语句到被劝说者下一条回复的预测 |
| RL | 256 | 512 | 三个 RL 分支共用，均完整 1 epoch |
| dev | 32 | 64 | 工程调试，不计入主实验结果 |
| test | 192 | 192 完整对话 | paper2 原索引，从空历史开始，每个最多 5 轮 |

每个训练场景取已记录的一段会话中的首个和中间决策。训练 target 是真实下一条回复，分析标签是仅基于前缀证据的弱标签，不是真实心理状态标注。RL 不使用 SFT 的场景。详细 ID 和哈希在 `data/manifest.json`。

## 模型与控制条件

共用 Qwen2.5-7B-Instruct world-model backbone。固定 Persuaders 分别为 Qwen2.5-7B、LLaMA-3.1-8B、DeepSeek-R1-Distill-Qwen-14B。固定 Persuadee 为 Qwen3.5-9B-persuadee/merged。当前评估为 Qwen3-14B，GPT 评估尚未运行。

paper2 的 SFT checkpoint 训练目标是劝说语句，不能直接作为回复预测世界模型。仅复用其普通 LoRA adapter 做 warm start，再进行 4,000 条回复任务适配。未复用 ECLP 自定义头。旧 paper1 的 CToMPersu PMM 权重不当作新数据上的结果。

| WM 分支 | 初始化 | RL 奖励 | 压缩 |
|---|---|---|---|
| SFT | paper2 warm start + 回复任务适配 | 无 | 无 |
| GRPO-only | 未微调官方 backbone | 通用 JSON 格式奖励 + KL | 固定 analysis 512 |
| SFT+GRPO | 相同适配后的 SFT | 通用 JSON 格式奖励 + KL | 固定 analysis 512 |
| PMM | 相同适配后的 SFT | 真实回复一致性 + 格式 + 分析长度 | analysis 512 → 256 → 0 |

所有 RL：1 epoch，G=4，512 条决策样本，预计 256 optimizer steps；保留 RL checkpoints，验证全部训练样本实际生成覆盖后才合并最终权重。PMM 与 SFT+GRPO 同时在奖励和压缩机制上存在差异，此对照不能单独归因于压缩。

## PMM 优先调度

1. GPU0：完成当前 SFT 适配及合并 → 立即 PMM。
2. GPU1：继续已经运行的 GRPO-only，不重启；显存充裕且不阻挡 PMM 测试时接续 SFT+GRPO。
3. PMM 完成即测试其三个固定 Persuader 配置，各 192 条；每个生成完成后立刻 Qwen3-14B 评估，不等待全部消融训练。
4. 随后依次完成 SFT、GRPO-only、SFT+GRPO 的三个 Persuader 配置，共 12 个实验单元、2,304 个完整测试场景。

生成时 GPU0 放 Persuader + Persuadee，GPU1 放 WM + 固定评分器；batch8。启动生成要求 GPU0 空闲至少 60,000 MiB、GPU1 至少 56,000 MiB。评估只用 GPU0，要求空闲至少 40,000 MiB。以上是保守启动门槛，不是动态显存保证；OOM 或模型错误必须从日志诊断。

调度器位于 `../acceleration_validation/daily_priority_supervisor.py`，状态在 `supervisor/status.json`；交接记录 `supervisor/priority_handoff.json`。它接管既有训练进程，没有重启训练。24 小时训练预算自原调度器启动计算；超时保留产物并标记未完成。整体 48 小时是目标，非已验证承诺。

## 相同推理与评估协议

所有 WM 分支都用 B=3、K=1、D=1：固定 Persuader 提出 3 个候选动作，WM 分别预测一条回复，固定 Qwen3-14B 依据原始目标对模拟回复评分，选最高分候选，再由固定 Persuader 生成最终说辞。模拟回复不写入真实历史；真实 Persuadee 输出才更新历史。

不运行额外事实审核模型或重试。保留仅依据已知事实的提示约束。生成/评估解析失败排除完整 dialogue，保留失败记录和有效分母，不能假装成功。角色截断和输入白名单防止后续角色发言及 golden 泄露。

成功标准、证据引用、Win@1/Win-Full 双顺序评估参照 paper2 的 `my_eclp_final/seven_methods_192/protocol.py`、`win_rules.json` 和评估提示。兴趣不等于接受目标；若原始目标本身是尝试，则按尝试判断。报告双顺序冲突率。Judge 的证据字段通过当前回复的原文片段枚举约束，避免生成时改变标点或转述；选项不提供成功标签或参考答案，所有方法共用，成功标准不变。独立评估跨场景 batch16，生成中的评分维持 batch8。

结果在 `results/main_table.md`、`results/main_table.json`。仅生成和评估均处理完 192 条的单元展示分数，同时报告有效分母。tokens 包含 Persuader 候选提案和最终发言，模型调用成本另存。不得预先承诺 PMM 优于消融。

## 推理修正记录（2026-10-10）

训练合并权重的 config 保留 use_cache=False；daily_models 在推理加载后显式开启模型和 generation_config 的 KV cache。BF16、权重、提示词及训练进程不变。交接记录为 supervisor/cache_handoff.json。

首批无约束 WM 生成出现自然语言回复而非指定 JSON，导致整段对话被排除。所有四个 WM 分支统一加入仅约束字段结构的 JSON constrained decoding：PMM 输出 predicted_reply；其他分支输出 analysis + predicted_reply。回复内容自由生成，不提供目标成功答案、golden 或成功标签，不重试。该修改不衡量 WM 自发遵循 JSON 格式的能力；格式遵循率需在原始训练日志中单独报告。

旧协议结果完整移至 results/archive/unconstrained_wm_*，不计入新主表；新协议各单元从空历史重新生成全 192 场景，contract.json 中记录 wm_serialization 版本。格式修正先用无测试集内容的多轮 synthetic 场景检查 PMM/SFT 两种输出结构，证据为 supervisor/forecast_format_smoke.json。全部旧模型、训练和测试产物保留。

全量 warm-start 防重合审计已补齐：paper2 的 10,000 个 SFT 场景与本次 RL 256、dev 32、test 192，在 background/goal/persuader/persuadee 四字段精确匹配及空白、大小写规范化匹配下均为零重合。审计前核对源数据 SHA-256；证据为 data/warm_start_public_context_audit.json。此审计检查文本重复，不代表已排除语义相似场景。

## 主实验计算优先级

进程级 GPU 采样显示 SFT+普通 GRPO 与 PMM 推理在 GPU1 竞争计算资源。supervisor/pmm_compute_priority.py 在 PMM 生成期间向已有 SFT+GRPO 进程发送 SIGSTOP，保持内存、optimizer、RNG 和 checkpoint 状态；生成结束进入 GPU0 评估时发送 SIGCONT 恢复训练。不重启、重新采样或跳过训练步。所有 RL 仍须完成 256 steps / 1 epoch。该暂停不释放训练显存，是计算交错调度，不是用户暂停整个目标。

守护进程只操作 argv 与状态记录完全匹配的已有训练 PID；调度器失联、PMM 生成退出、训练结束或守护进程收到退出信号时恢复已有训练。事件证据为 supervisor/compute_priority.json。后续模型调用日志记录输入长度、批大小、缓存开关和批耗时，便于观察具体瓶颈；不打印提示词或改变解码。

BF16 的长历史 synthetic 吞吐检查：同一 32 条输入，batch8 用时 15.69 秒、batch16 用时 14.02 秒，解析后的 32 条判断完全一致，吞吐提高约 12%，峰值 allocated 显存由 32,783 MiB 增至 37,381 MiB。仅独立 GPU0 Judge 阶段统一采用 batch16 并写入 contract；当前生成维持 batch8，避免与保留的训练显存叠加。原始基准证据为 supervisor/batch16_benchmark.json，不是测试集结果。

## 结构约束解码加速

保留同一 LMFE 解析器、允许 token 集合及 HF logits processor 顺序，批量复制生成后缀并构造 mask，减少逐样本同步。仅 actor 候选生成与 WM 预测启用 batched_prefix；评分器和自然语言 Persuadee 不变。BF16、提示词、种子、模型权重、协议均保持一致。

预热 synthetic 基准原始输出逐字一致：PMM 预测吞吐约1.42倍、SFT约1.70倍；三个 actor 候选生成约1.40–1.60倍。上述是组件基准，不能作为端到端提速承诺。证据 supervisor/batched_mask_benchmark.json、batched_actor_benchmark.json。

当前任务在完整16场景批次提交后交接，保留已生成记录。恢复生成使用绝对数据集偏移计算随机种子，避免续跑时种子偏移归零。交接状态与 PID 记录于 supervisor/acceleration_handoff.json。

切换已于完整112条记录提交后完成：新 controller PID2685143、generation PID2685174；原训练 PID2077444 保持不变，优先级守护 PID2288162 正常接续。此前本地同步的96条原始记录与远端112条前缀逐字一致，证据 supervisor/acceleration_prefix_audit.json；交接证据 supervisor/acceleration_handoff.json。

只读吞吐观察器 supervisor/monitor_throughput.py 每30秒更新 throughput.json：记录完整16场景批耗时及组件推理批次，不报告未完成单元的正式分数、不占用GPU、不修改训练/生成。进程存活从 /proc 检查；批时长取记录的 seconds，不能用文件mtime推算（文件时钟可能与进程时间不同）。
