# AAAI 劝说世界模型训练与主实验执行记录

**目标：**在三种世界模型骨干上完成 Strategy-SFT、Transition-SFT、Structured-WM-SFT 和回复预测 GRPO；随后使用固定 Persuader/Persuadee 生成 500 个场景 × 3 次重复的五方法对话，先由本地 Qwen3-14B 裁判重评并制作论文表格。`gpt6-luna` 暂不调用。训练、生成、裁判和表格均在本目录下保留可追溯产物。

**项目代码：**`/app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata`  
**结果目录：**`/app/hzj/liujianjian/ljj-1-paper/AAAI_main_results_qwen3_14b`  
**Python：**`/app/hzj/anaconda3/envs/ljj/bin/python`

## 资源和次序

卡 4 是 SFT 默认卡，不触碰已有进程；开始每个任务前查询 GPU 剩余显存。SFT 先完成全部 9 项，次序为 Qwen2.5、Llama3.1、Gemma2 各自的 strategy、transition、structured。每项只用卡 4，BF16，LoRA `r=32/alpha=64/dropout=0.1`，3 epochs，学习率 `5e-5`，batch 1，累积 16，最长 4096 tokens，按验证损失选 checkpoint。若卡 4 少于 42 GiB 可用，等待并记录原因。

之后按骨干顺序执行 3 项 Compact-WM GRPO，每项从对应 `structured_merged` 开始，400 步、学习率 `5e-6`、8 个反应样本、`512→256→0` 分析预算，奖励只依据真实记录的下一回复和格式/长度。单卡 4 需至少 58 GiB 空闲；若卡 4 与另一张卡各有至少 42 GiB 空闲，则可用双卡 DDP：每卡 batch 1、累积 4，使全局优化步批量仍为 8。DDP 会在每卡复制模型，不能将剩余显存简单相加。可用卡不足则等待，不降低训练预算或自动改任务定义。各进程的奖励日志分文件记录，合并 checkpoint 只由主进程写入。

任务的真实命令和状态由 `artifacts/main_plan.json` 及运行监督器记录。中断后仅从相同任务和相同配置的 `checkpoint-*` 恢复；任何格式、数据、CUDA OOM 或 NaN 故障都停止当前任务，保留日志与现场，不把失败作业标为已完成。

## 训练结果验收

每项训练都应产出 `training_contract.json`、`trainer_metrics.json`、LoRA adapter 和合并 checkpoint。完成 9 个 SFT 与 3 个 GRPO 后，生成 `artifacts/models_main.json` 并核对权重与 tokenizer 哈希；在模型冻结前不开始 500 条评估。训练数据来自 `data/revision/`，场景拆分为 7,560/945/945 个决策点，与 500 条最终评估场景无重叠。

## 本地主裁判实验与表格

主表方法为 `zero_shot`（三骨干共享）、`ma2p`、`strategy_selector`、`simple`（Transition-SFT + 相同规划）、`ours`（Compact-WM + 规划）。每骨干均使用同一固定 Persuader、Persuadee 和 Qwen3-14B 在线进展评分/早停。主规划参数 `B=3,K=2,D=2,B_future=1`，真实交互至多 3 轮。共 13 个独立方法/骨干单元 × 3 次重复 = 39 个生成任务，每个 500 场景；之后仅运行 Qwen3-14B 离线重评，不运行 `gpt6-luna`。

生成阶段需要按实时 GPU 状态分配三类模型：Persuader+Persuadee 共卡至少 48 GiB 空闲，Qwen3-14B 评分器至少 38 GiB，世界模型至少 28 GiB。三种角色须分属可容纳的卡；条件不满足时等待。先在验证场景做简短联通检查，再按冻结配置运行正式 500 场景。生成输出与搜索轨迹位于结果目录 `generation/`，本地裁判位于 `judges/qwen3_14b/`。

表格位于结果目录 `tables/`：`main_table.csv`、`main_success_table.md`、`main_success_table.tex`、`domain_table.csv`、`paired_comparisons.csv` 和来源哈希 JSON。学术表格以三骨干为行、五方法为列，显示严格成功率和场景级 bootstrap 95% 区间，标记各骨干最优方法；零样本注明共享。若 500×3 条中有未知或缺失，单元格显示缺失数，不补填分数。双 API 裁判对照留待用户后续开启。

## 状态记录

训练监督器已启动，在物理卡 4 按顺序执行；最新任务与真实进程核对见 `SUPERVISION_LATEST.md`。主实验监督器也已启动，目前等待全部 12 项训练完成；之后自动执行权重哈希清单、7 个单场景验证联通任务、39 个正式生成任务、39 个 Qwen3-14B 本地裁判任务及最终聚合。验证联通任务从 `grpo_validation.jsonl` 取场景，不读取 500 条主测试场景。若训练、显存分配、生成或裁判出错，监督器记录故障并停止后续任务，不把缺失结果填成成功率。

训练状态、主实验状态分别在结果目录 `supervisor/train_status.json`、`supervisor/main_status.json`；总日志在 `supervisor/launcher.log`、`supervisor/main_launcher.log`，逐任务日志在 `supervisor/logs/train/`、`supervisor/logs/main/`。这份文件是执行协议；实际 PID、checkpoint、GPU 快照、完成时间和故障以这些状态与日志为准。不要把尚未执行的计划当成结果。


## 运行检查补充（2026-10-03）

GRPO 提示格式与阶段预取修复、CPU 验证证据、PDF/SVG/PNG 学术表格导出见 `SUPERVISION_FIXES_20261003.md`。固定实验配置及运行预算未改变；图表预览不代表正式评分结果。


## 双卡接续补充

双卡 hostname rendezvous 故障的复现、loopback 修复、三架构双进程 CPU 验证与尚需执行的安全加载步骤见 `SUPERVISION_DDP_20261003.md`。现存训练监督器未加载这次修复，当前单卡 SFT 继续运行；必须在无活动训练的安全边界处理，不能重复启动监督器或中断训练。


## 当前 SFT 完成边界的自动接续

一次性自动接续已安排：当前 SFT 达到完整训练预算并完成模型合并后，加载修复后的训练控制器，再接续原训练计划。实际接续 PID、阶段、验收记录见 `SUPERVISION_DDP_20261003.md` 及 `AAAI_main_results_qwen3_14b/supervisor/maintenance/`。当前 SFT 不重启，主实验监督器保持等待；最终成绩仍须完整生成和本地评估后才能发布。Gemma 三类训练/验证数据的完整 tokenizer 检查已通过，证据见 `supervisor/verification/gemma_sft_data_audit.json`。


## 监督器安全替换已验收完成

2026-10-03 23:10:57 +0800：Llama Structured SFT 完成 1419 步并自然退出（退出码 0），九个合并权重分片通过验收。训练监督器已更换为 PID `2096322`，双卡 loopback 启动修复已经加载；主实验监督器继续运行。原计划六项 SFT 已完成，Gemma Strategy SFT 在物理卡 4 接续；训练预算和配置哈希未改动。详情见 `SUPERVISION_DDP_20261003.md` 与 `supervisor/maintenance/handoff_verified.json`。

## 2026-10-04：论文表格模型标识与角色说明

已统一 Markdown、LaTeX、PDF、SVG、PNG 的 Gemma-2-9B (base) 标识，并明确披露：Qwen3-14B 同时用于规划进展评分、在线结果判断和离线终评。跨模型裁判继续暂缓。表格统计函数、训练预算、生成预算及冻结配置均未改变；训练进程没有重启。

源文件备份、部署哈希及排版核验保存在 `AAAI_main_results_qwen3_14b/supervisor/verification/paper_table_model_roles/`。预览位于其中的 `layout_only_no_experiment_scores/`，全部结果为 unknown，仅用于排版检查。两张 PNG 与远端记录的 SHA-256 一致，模型标签与裁判角色说明无遮挡或裁切。

本节记录表格展示修复，最新训练步数和监督进程仍读取 `SUPERVISION_LATEST.md`。正式成绩仍须完成 12 项训练、7 项验证联通、39 项生成、39 项本地评估和最终统计核验后产生。

## 2026-10-05：主指标表和比较定义

正式聚合会额外生成 `tables/main_metric_table.md`、`main_metric_table.tex`、`main_metric_table.pdf`、`main_metric_table.svg` 和 `main_metric_table.png`。表格每个骨干/方法行包含 Qwen3-14B 的严格说服成功率、相对 held-out 答案的说服性胜出比例和成功平均轮数；GPT6-Luna 的三列暂显示延期；末列是 Persuader 每个完整多轮对话的输入加输出 token 均值。

held-out 答案只从 500 条 `data/eval` 对话中提取原始 Persuader 回复，绝不注入生成提示。比较评估交换生成回复和答案的候选顺序各运行一次；两次均判生成回复胜出记 1.0，均判答案胜出记 0，平局或顺序分歧记 0.5。成功平均轮数只对判定成功的对话求均值，失败对话不填入该指标。当前监督器仍只启用本地 Qwen3-14B，GPT6-Luna/API 不调用。
