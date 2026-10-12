# 受控劝说世界模型对比

本项目实现六种方法的统一实验：Zero-shot、SFT、MA2P、GRPO-only、SFT + GRPO 和
PMM（Ours）。所有方法使用相同的 Qwen3.5-9B 固定 Persuader、合并后的
Qwen3.5-9B-persuadee、最多三轮真实交互、解码参数、500 条留出场景和 Qwen3-14B
离线裁判。每个真实轮次只由 World Model 生成一个策略，再由固定 Persuader 实现；
只有这条最终语句会发送给固定 Persuadee。

三个 World Model backbone 是 Qwen2.5-7B-Instruct、Meta-Llama-3.1-8B-Instruct 和
Gemma-2-9B。`zero_shot`、`ma2p` 使用未微调 backbone；`sft` 使用结构化 SFT 权重；
`grpo_only` 从原始 backbone 开始，`sft_grpo` 从结构化 SFT 开始，二者都只执行一轮、
固定 512 token、8 个样本的标准 GRPO，奖励仅校验 transition JSON 格式。只有 `ours`
使用已有 PMM 渐进压缩权重。`runs/main_v1` 下的全部权重均保留。

500 条测试场景位于 `data/eval/CToMPersu_top5_balanced_500.json`，修订训练文件和
来源哈希位于 `data/revision/`。可选的 GPT6-Luna 裁判从 `JUDGE_API_BASE_URL` 和
`JUDGE_API_KEY` 读取配置；当前没有凭据，所以表格对应单元保留 `--`，不估算数值。

只生成计划并进行预检：

```bash
/app/hzj/anaconda3/envs/ljj/bin/python -m unittest discover -s tests -v
/app/hzj/anaconda3/envs/ljj/bin/python run_main_experiment.py --phase preflight
```

正式远程任务由 `scripts/main_supervisor.py` 监督，产物位于
`/app/hzj/liujianjian/ljj-1-paper/AAAI_main_results_qwen3_14b/`。紧凑主表为
`tables/main_metric_table.md`，同时生成 LaTeX、PNG、PDF 和 SVG，列出严格成功率、
生成答案相对参考答案的说服力胜出比例、成功平均轮数，以及每段完整对话中固定
Persuader 的 token 消耗。缺失结果不会插值，也不会强行让 PMM 获胜。
