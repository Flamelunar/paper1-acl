本轮只修改测试与评估，未启动169条正式生成。

远端项目：`/app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata`

配置：`configs/main_experiment_strategy_v7_20261007_eval169shared.json`

新测试集：`data/eval/CToMPersu_top5_balanced_169_fresh_independent_seed20261007169.json`

五领域配额：Business 34、Career 34、Education 34、Lifestyle 34、Technology 33。固定种子20261007169，SHA-256为`c231f63f75b102242d7ebd57eda10efad602f21b35aaa3aa98550a7082a7d838`。
均为完整原始场景，参考对话有3或4个完整轮次。正式生成从空历史开始，最多3个真实轮次。未以参考成功结果或任何模型得分筛选数据。与2520个训练场景、315个验证场景、315个内部测试场景、所有旧500/249正式测试场景均无重叠。场景和参考答案并未由模型改写。

代码变更：

- `scripts/select_fresh169.py`：从原始CToMPersu重新抽样，保存冻结数据、领域配额及排除集校验清单。
- `evaluation/modern_pipeline.py`：移除在线事实Judge及事实失败重新规划；完整参考对话仅存到输出供离线评估，所有生成调用前移除参考字段；169条强制空历史。
- `evaluation/matched_protocol169.py`：采用论文2最新GOAL_RULE与win_prompt拼接规则。严格验证重复JSON键、布尔类型、进度一致性、当前Persuadee逐字证据。无效输出保留失败状态，不能当成功或失败分数。
- `judge_dialogues.py`：每个实际对话前缀判断严格成功；success按参考协议“任一轮accepted”汇总，另保留final_success。首次成功轮数用于成功对话平均轮数。win@1只比较首轮Persuader；win-Full比较双方完整对话。每项均执行A/B与B/A，映射后平均，win=1/tie=0.5/loss=0，保留交换冲突率。
- `aggregate_experiments.py`：主表保留每Judge的成功率、win-Full、成功平均轮数，单独Persuader真实回复输出token/dialogue；新增win@1、win-Full及两者位置冲突表，输出Markdown/CSV。

统一事实约束仍保留在生成提示词，离线比较同等考虑事实可信度；不再在线审核或以事实评分触发重新生成。仍保留最多1次格式解析重试（与事实审核无关），防止非法JSON静默变成默认策略。整段episode失败不重采样。匹配的目标判定schema不推断单独end_requested，所有方法按成功或统一3轮上限停止。

固定Persuader、Persuadee、6方法策略接口及bf16精度保留；旧权重、训练产物和249条结果均保留。GPU4不用于新版任务。Qwen与LLaMA标准GRPO训练仍由原v5监督器管理，没有使用新版测试配置重建训练。

参考来源真实路径均在：`/app/hzj/liujianjian/ljj-2-paper/my_eclp_final/`，包括`seven_methods_192/{evaluate.py,protocol.py,win_rules.json}`与`matched_eval_protocol_v2.py`、`matched_judge_prompts_v2.json`。保留这5个文件的本地副本及哈希用于审阅。

预检：7项单元检查通过（含实际生成流程不调用事实审核、不泄露参考、token保留、双向win映射、严格证据解析、离线成功与final_success区分及共享推理），远端环境/数据预检通过。尚未用模型跑169条，不能由这些代码检查推断实际指标。

正式计划18格×169=3042个新对话；Qwen3-14B对同一批冻结对话评分。GPT6-Luna端点仍未配置，保留deferred，不生成伪评分。

新版结果目录：`/app/hzj/liujianjian/ljj-1-paper/AAAI_main_results_strategy_v7_20261007_eval169shared`，不得续写旧v6缓存。后续共享服务、并行生成监督器均须传入新版v7配置，只用GPU0/1。

旧代码备份：`/app/hzj/liujianjian/ljj-1-paper/code_backups/protocol169_20261007/`。
