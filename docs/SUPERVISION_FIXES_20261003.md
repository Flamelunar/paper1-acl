# 2026-10-03 监督检查与运行修复记录

本记录补充 `TRAINING_AND_MAIN_RUN_20261003.md`，不改变三骨干、五方法、500 场景、三个重复和先做 Qwen3-14B 本地评估的主实验范围。最新运行读数见 `SUPERVISION_LATEST.md`；本文件记录已做的代码修复与验证。

## 已修复的 GRPO 运行问题

1. **Gemma 基座没有聊天模板。** 直接把聊天消息传给 TRL 时，真实 Gemma tokenizer 报 `Cannot use chat template functions because tokenizer.chat_template is not set`。GRPO 已改为通过公共 `utils.chat.render_chat` 渲染，与 SFT 和推理使用相同的模板或 BOS＋纯文本格式。
2. **渲染后的提示需要避免重复 BOS。** 安装的 TRL 在字符串路径默认再次添加特殊 token，真实 Gemma tokenizer 得到两个 BOS，而 SFT 为一个。现在编码预渲染提示时显式使用 `add_special_tokens=False`。
3. **阶段边界的提前读取。** Accelerate 的数据加载器会提前取下一批，即使 worker 为 0；这会让预算切换后仍出现上一阶段提示。现在按 Trainer 的当前 `global_step`，在实际采样前重新构造提示和阶段标签。奖励仍检查提示与阶段一致，真实下一回复仍仅进入奖励计算，不进入预测提示。

前两项是同一个提示格式兼容性修复，第三项是压缩阶段运行修复。修复前，六步 CPU 小模型在第一阶段切换时停于第 2 步；修复后完成 6 步，阶段序列为 `1,1,2,2,3,3`。这不是正式实验成绩。

**验证证据：**

- `supervisor/verification/grpo_prompt_fix/prompt_contract_tests.log` 和 `installed_tests.log`：5 项回归通过，覆盖真实 Qwen2.5、Llama3.1、Gemma2 tokenizer、单次 BOS、两次预算切换、奖励专用字段和数据不被原地改写。
- `supervisor/verification/grpo_prompt_fix/before_curriculum_fix_tiny_cpu_runtime.json`：修复前真实 TRL Trainer 的阶段预取错误。
- `supervisor/verification/grpo_prompt_fix/tiny_cpu_runtime.json`：修复后 CPU Trainer 完成 6 步及两个阶段切换。
- `supervisor/verification/completed_sft_integrity.json`：已完成五个 SFT 均训练 1419 步，合并权重的 9 个分片存在且 payload 尺寸与 safetensors 头一致。正式模型全文件 SHA-256 清单仍在全部训练完成后生成。

**代码与备份：** `AAAIpersuasion-codedata/train_world_grpo.py`；备份为 `supervisor/verification/grpo_prompt_fix/train_world_grpo.before.py`。部署前 SHA-256：`3d86c6e08ba8d494cf1a5782a0731d97283b18b04b16e359bceff9eecccc4368`；部署后：`b50ff5f773de149fbf43dec5803518dd06ad29835cdfde759654cc35135d0b13`。

正式 GRPO 仍执行 400 步、每组 8 个生成、分析预算 `512→256→0`、原定奖励和种子。现有 SFT 与监督器进程保持运行；未启动重复正式任务。

## 学术表格输出

聚合器新增 `AAAIpersuasion-codedata/paper_table_figures.py`，使用 Matplotlib 输出三线表风格的矢量 PDF/SVG 和 300 DPI PNG，并补充质量评分 Markdown。所有图表直接读取同一份聚合报告；不重新计算、补填或替换分数。

最终输出目录为 `AAAI_main_results_qwen3_14b/tables/`：

- `main_tables.json`、`main_table.csv`、`domain_table.csv`、`paired_comparisons.csv`。
- `main_success_table.md/.tex/.pdf/.svg/.png`：三骨干 × 五方法的严格成功率与场景级 95% bootstrap 区间。
- `main_score_table.md/.tex/.pdf/.svg/.png`：成功率、Persuasiveness、Coherence、Helpfulness；缺失评分显示横线。
- `paper_table_rendering.json`：报告、原始结果和渲染文件的哈希。

Zero-shot 只有一组共享结果，在三个骨干行中重复展示；实际是 13 个独立方法/骨干单元、39 个生成任务和 39 个本地裁判任务，不能把共享基线算成三份独立实验。最优值加粗，Gemma 明确标为 base checkpoint。

仅排版预览在 `supervisor/verification/paper_table_preview/layout_only_no_experiment_scores/`。所有分数为未知，不是正式实验表。CLI 验证记录在 `supervisor/verification/paper_table_preview/cli_verification.json`：没有评估结果时正确返回 `incomplete` 和退出码 2，同时可导出占位表；不会把图表文件存在当成实验已经完成。

## 监督与 GPU 调度

新增 `AAAIpersuasion-codedata/scripts/check_run_status.py`，只读取 `/proc` 活动进程、日志、GPU 快照与监督器状态，写出 `SUPERVISION_LATEST.md` 和 `supervisor/current_health.json`。它不启动或停止任务，不把启动器 shell 的存活冒充 Python 监督器存活。

资源门槛沿用原计划：SFT 优先物理卡 4 且空闲显存至少 42 GiB；GRPO 单卡至少 58 GiB，或卡 4 与另一卡各至少 42 GiB；生成角色分卡，固定对话模型共卡至少 48 GiB、本地裁判至少 38 GiB、世界模型至少 28 GiB。未满足门槛时等待，保持训练步数和推理配置，继续核对实际进程；不停止其他已有 GPU 任务。

本轮仅启用本地 Qwen3-14B；两个 API 评估器继续暂缓。整体目标仍在执行，只有完整训练、主实验生成、本地评估与最终表格全部核验后才算完成。


## 双卡接续补充

双卡 hostname rendezvous 故障的复现、loopback 修复、三架构双进程 CPU 验证与尚需执行的安全加载步骤见 `SUPERVISION_DDP_20261003.md`。现存训练监督器未加载这次修复，当前单卡 SFT 继续运行；必须在无活动训练的安全边界处理，不能重复启动监督器或中断训练。


## 当前 SFT 完成边界的自动接续

一次性自动接续已安排：当前 SFT 达到完整训练预算并完成模型合并后，加载修复后的训练控制器，再接续原训练计划。实际接续 PID、阶段、验收记录见 `SUPERVISION_DDP_20261003.md` 及 `AAAI_main_results_qwen3_14b/supervisor/maintenance/`。当前 SFT 不重启，主实验监督器保持等待；最终成绩仍须完整生成和本地评估后才能发布。Gemma 三类训练/验证数据的完整 tokenizer 检查已通过，证据见 `supervisor/verification/gemma_sft_data_audit.json`。


## 监督器安全替换已验收完成

2026-10-03 23:10:57 +0800：Llama Structured SFT 完成 1419 步并自然退出（退出码 0），九个合并权重分片通过验收。训练监督器已更换为 PID `2096322`，双卡 loopback 启动修复已经加载；主实验监督器继续运行。原计划六项 SFT 已完成，Gemma Strategy SFT 在物理卡 4 接续；训练预算和配置哈希未改动。详情见 `SUPERVISION_DDP_20261003.md` 与 `supervisor/maintenance/handoff_verified.json`。
