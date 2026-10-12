# AAAI 主实验监督记录

核对时间：2026-10-05T07:33:05+08:00

训练完成 **9/9**；训练状态 `completed`；主实验状态 `running`。

本文件由只读核对脚本生成；不会启动、重启或停止任何训练、生成或评估进程。

| 训练任务 | 状态 |
| --- | --- |
| qwen25-structured-sft | completed |
| llama31-structured-sft | completed |
| gemma2-structured-sft | completed |
| qwen25-grpo_only-grpo | completed |
| qwen25-sft_grpo-grpo | completed |
| llama31-grpo_only-grpo | completed |
| llama31-sft_grpo-grpo | completed |
| gemma2-grpo_only-grpo | completed |
| gemma2-sft_grpo-grpo | completed |

## 正在运行

- `qwen25-zero_shot-r0`，PID `912955`，物理卡 `[0, 4, 1]`，进程存活 `True`。

## GPU 实测

| 物理卡 | 空闲 GiB | 利用率 |
| --- | ---: | ---: |
| 0 | 14.5 | 100% |
| 1 | 20.9 | 98% |
| 2 | 5.6 | 0% |
| 3 | 5.6 | 0% |
| 4 | 35.8 | 93% |

资源门槛沿用执行计划：SFT 卡 4 ≥42 GiB 空闲；GRPO 单卡 4 ≥58 GiB，或卡 4 与另一卡各 ≥42 GiB。生成阶段要求角色分卡，Persuader+Persuadee ≥48 GiB、裁判 ≥38 GiB、世界模型 ≥28 GiB。不满足时监督器等待，不停止已有任务。

## 当前成果与后续验收

- 固定三骨干、六种 World-Model 方法、500 场景和三个重复；只有 Qwen3-14B 本地评估器启用，API 评估暂不调用。
- GRPO 的 Gemma 模板/BOS 与跨阶段预取问题已修复；CPU 回归及六步真实 Trainer 验证见 `AAAI_main_results_qwen3_14b/supervisor/verification/grpo_prompt_fix/`。
- 最终表格将写入 `AAAI_main_results_qwen3_14b/tables/`，包含 Markdown、LaTeX、CSV、PDF、SVG 和 PNG；统计均取自同一个已核验的聚合结果。
- 排版预览只位于 `supervisor/verification/paper_table_preview/`，显示缺失值；不能作为实验分数或已完成结果。
- 整体目标只有在所有训练、54 个生成任务、54 个本地裁判任务和表格产物核验通过后才算完成。

## 本次核对异常

未发现已退出的本轮监督器或活动任务进程。
