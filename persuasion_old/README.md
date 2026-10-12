# 劝说策略的 SFT + GRPO 内化训练

这个目录是一套独立实现，不会修改 `persuasion_2026_6` 或 `latent_agents`。核心思路来自 IMAD，但针对当前任务做了必要改造：数学任务有可验证的最终答案；劝说策略规划没有。因此 GRPO 的主奖励不能只看格式和长度，而必须先检查与隐藏参考策略及输入状态的语义一致性，压缩奖励只能在策略正确后启用。

## 原实现效果下降的主要原因

1. GRPO 奖励中大量分数来自“字段非空”和长度，内容写成泛化套话也能拿高分；这会把 SFT 已学到的语义能力冲掉。
2. 格式、状态、长度分数在同组候选间经常完全相同，四个 generation 的组内有效方差不足，更新容易由噪声主导。
3. 两个结构标签被添加为新 token，但原 SFT 的 LoRA 没有训练相应 embedding/output rows。这里使用 `trainable_token_indices` 只训练新增 token 行。
4. 原脚本没有真正的 held-out 评估。3150 条记录实际来自 525 个任务，每个任务有 6 个来源变体；必须按任务分组切分，不能按行随机切分。
5. 直接对 instruct 模型拼接原始文本绕过了 chat template。这里 SFT、GRPO 和评估共享完全一致的 prompt 渲染。
6. 原 GRPO 默认学习率和 KL 对当前弱可验证奖励偏激进。这里默认 `1e-6`、`beta=0.05`、8 个候选，并使用无长度偏置的 `dr_grpo` loss。

## 工程结构

- `prepare_data.py`：校验成对数据，按 525 个场景分组生成 train/validation/test。
- `data/raw/`：从原工程等值复制的两份 3150 条源数据；默认训练流程不再依赖旧工程路径。
- `data/processed/`：由 `prepare_data.py` 生成的成对、按场景隔离的数据切分与 manifest。
- `train_sft.py`：completion-only loss、chat template、LoRA 和新增标签行训练；默认不在 SFT 期间运行验证，完成后直接进入 GRPO。
- `train_grpo.py`：参考策略语义奖励、输入 grounding、KL 保护，以及单 Trainer 内的 IMAD 三段式格式衰减和 token clipping。
- `evaluate.py`：在未见过的场景上确定性生成，分别报告 JSON 有效率、类别、语义、grounding 和 clipped correctness。
- `merge_adapter.py`：需要部署完整模型时再合并；训练过程只写新目录。
- `eval/`：base、SFT、GRPO 三组 world-model 对话生成，以及成功率、A/B、劝说力、逻辑、帮助度和最终状态语义评估。
- `scripts/run_pipeline.sh`：从任意工作目录显式启动单个阶段；不会在 SFT 后绕过评估自动进入 GRPO。
- `persuasion_imad/`：数据、模型和奖励的可测试实现。

## 论文输出接口

SFT 和 GRPO 共用 `psychological_strategy_plan_v2` 模板。外层保持论文规定的 `<|StrategyPlan|>` 与 `<|endofstrategy|>` special tokens，内部仍是合法 JSON。`analysis` 不再复制整段对话，而是显式监督阻力类型、推断信念、深层愿望、核心担忧、当前心理需求、准备度和策略焦点；`strategy` 保留即时目标、方法、关键信息、下一步、成功信号和应避免行为。

```json
{
  "stage": "...",
  "analysis": {
    "barrier_type": "...",
    "inferred_belief": "...",
    "underlying_desire": "...",
    "core_concern": "...",
    "current_need": "...",
    "readiness": "...",
    "strategy_focus": "..."
  },
  "strategy": {
    "objective": "...",
    "approach": "...",
    "key_point": "...",
    "next_step": "...",
    "success_signal": "...",
    "avoid": "..."
  }
}
```

## 推荐运行顺序

当前环境已经有依赖；可先做本地可编辑安装，也可直接运行根目录脚本：

```bash
cd /home1/liujianjian/persuasion_new
python -m pip install -e . --no-deps --no-build-isolation
python prepare_data.py
```

`prepare_data.py` 默认只读取新根目录下的 `data/raw/train_sft_3150.json` 和
`data/raw/train_grpo_3150.json`，不会读写原来的 `persuasion_2026_6`。如需替换源数据，显式传入
`--sft-source` 和 `--grpo-source` 即可。

先训练 SFT：

Gemma4 与 Ministral3 的实验输出目录不是基座 checkpoint。它们分别应使用：

- Gemma4：`/data1/liujianjian/model/gemma-4-E4B-it`
- Qwen2.5：`/data1/liujianjian/model/Qwen2.5-7B-Instruct`

```bash
CUDA_VISIBLE_DEVICES=0,1 nohup python train_sft.py \
  --model /data1/liujianjian/model/gemma-4-E4B-it \
  --output-dir /data1/liujianjian/persuasion-new/gemma4/sft_adapter \
  --merged-output /data1/liujianjian/persuasion-new/gemma4/sft_merged \
  --resume-from-checkpoint \
  > /data1/liujianjian/persuasion-new/gemma4/logs/sft.log 2>&1 &
```
```bash
CUDA_VISIBLE_DEVICES=2 nohup python train_sft.py \
  --model /data1/liujianjian/model/Qwen2.5-7B-Instruct \
  --output-dir /data1/liujianjian/persuasion-new/qwen25/sft_adapter \
  --merged-output /data1/liujianjian/persuasion-new/qwen25/sft_merged \
  --resume-from-checkpoint \
  > /data1/liujianjian/persuasion-new/qwen25/logs/sft.log 2>&1 &
```
```bash
CUDA_VISIBLE_DEVICES=0,1 nohup python /home1/liujianjian/persuasion_new/train_sft.py \
  --model /data1/liujianjian/model/Ministral-3-8B-Instruct-2512 \
  --output-dir /data1/liujianjian/persuasion-new/ministral3/sft_adapter \
  --merged-output /data1/liujianjian/persuasion-new/ministral3/sft_merged \
  --resume-from-checkpoint \
  > /data1/liujianjian/persuasion-new/ministral3/logs/sft.log 2>&1 &
```


然后 grpo

```bash
CUDA_VISIBLE_DEVICES=2 nohup python /home1/liujianjian/persuasion_new/train_grpo_v1.py \
  --model_name ministral3 \
  --sft-merged /data1/liujianjian/persuasion-new/ministral3/sft_merged \
  --output-dir /data1/liujianjian/persuasion-new/ministral3/grpo_adapter_v1 \
  --merged-output /data1/liujianjian/persuasion-new/ministral3/grpo_merged_v1 \
  --max-steps 400 \
  --resume-from-checkpoint \
  > /data1/liujianjian/persuasion-new/ministral3/logs/grpo_v1.log 2>&1 & 
```
```bash
CUDA_VISIBLE_DEVICES=2 nohup python /home1/liujianjian/persuasion_new/train_grpo_v2.py \
  --model_name ministral3 \
  --sft-merged /data1/liujianjian/persuasion-new/ministral3/sft_merged \
  --output-dir /data1/liujianjian/persuasion-new/ministral3/grpo_adapter_v2 \
  --merged-output /data1/liujianjian/persuasion-new/ministral3/grpo_merged_v2 \
  --max-steps 400 \
  --resume-from-checkpoint \
  > /data1/liujianjian/persuasion-new/ministral3/logs/grpo_v2.log 2>&1 & 
```
```bash
CUDA_VISIBLE_DEVICES=2 nohup python /home1/liujianjian/persuasion_new/train_grpo_v2.py \
  --model_name llama3.1 \
  --sft-merged /data1/liujianjian/persuasion-new/llama31/sft_merged \
  --output-dir /data1/liujianjian/persuasion-new/llama31/grpo_adapter_v2 \
  --merged-output /data1/liujianjian/persuasion-new/llama31/grpo_merged_v2 \
  --max-steps 400 \
  --resume-from-checkpoint \
  > /data1/liujianjian/persuasion-new/llama31/logs/grpo_v2.log 2>&1 & 
```

```bash
CUDA_VISIBLE_DEVICES=0,1 nohup python /home1/liujianjian/persuasion_new/train_grpo_v2.py \
  --model_name gemma4 \
  --sft-merged /data1/liujianjian/persuasion-new/gemma4/sft_merged \
  --output-dir /data1/liujianjian/persuasion-new/gemma4/grpo_adapter_v2 \
  --merged-output /data1/liujianjian/persuasion-new/gemma4/grpo_merged_v2 \
  --max-steps 400 \
  --resume-from-checkpoint \
  > /data1/liujianjian/persuasion-new/gemma4/logs/grpo_v2.log 2>&1 & 
```

### 双卡协作运行
两张 24GB GPU 训练 Gemma4 时，如果要让同一个模型和同一个逻辑 batch 的
张量计算共同使用两张卡，使用原生 Tensor Parallel。必须用 `torchrun` 启动；
系统仍会显示两个 PID（每张 GPU 一个通信进程），但不是两个训练任务：
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=0,1 nohup torchrun --standalone --nproc_per_node=2 \
  /home1/liujianjian/persuasion_new/train_grpo_v1.py \
  --distributed-tp \
  --model_name gemma4 \
  --sft-merged /data1/liujianjian/persuasion-new/gemma4/sft_merged \
  --output-dir /data1/liujianjian/persuasion-new/gemma4/grpo_adapter_v1 \
  --merged-output /data1/liujianjian/persuasion-new/gemma4/grpo_merged_v1 \
  --max-steps 400 \
  --resume-from-checkpoint \
  > /data1/liujianjian/persuasion-new/gemma4/logs/grpo_tp.log 2>&1 &
```

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  /home1/liujianjian/persuasion_new/train_grpo_v1.py \
  --distributed-tp \
  --model_name gemma4 \
  --sft-merged /data1/liujianjian/persuasion-new/gemma4/sft_merged \
  --output-dir /data1/liujianjian/persuasion-new/gemma4/grpo_adapter_v1 \
  --merged-output /data1/liujianjian/persuasion-new/gemma4/grpo_merged_v1 \
  --max-steps 400 \
  --resume-from-checkpoint

Qwen2.5 的 GRPO 输入是上面 SFT 合并后生成的模型，而不是基础 checkpoint：

```bash
CUDA_VISIBLE_DEVICES=2 nohup python /home1/liujianjian/persuasion_new/train_grpo_v1.py \
  --model_name qwen2.5 \
  --sft-merged /data1/liujianjian/persuasion-new/qwen25/sft_merged \
  --output-dir /data1/liujianjian/persuasion-new/qwen25/grpo_adapter_v1 \
  --merged-output /data1/liujianjian/persuasion-new/qwen25/grpo_merged_v1 \
  --max-steps 400 \
  --resume-from-checkpoint \
  > /data1/liujianjian/persuasion-new/qwen25/logs/grpo.log 2>&1 &
```

```bash
CUDA_VISIBLE_DEVICES=0,1 python /home1/liujianjian/persuasion_new/train_grpo.py \
  --model_name llama3.1 \
  --sft-merged /data1/liujianjian/persuasion-new/llama31/sft_merged \
  --output-dir /data1/liujianjian/persuasion-new/llama31/grpo_adapter_v0 \
  --merged-output /data1/liujianjian/persuasion-new/llama31/grpo_merged_v0 \
  --max-steps 400 \
  --resume-from-checkpoint \
  > /data1/liujianjian/persuasion-new/llama31/logs/grpo.log 2>&1 &
```

CUDA_VISIBLE_DEVICES=0,1 python /home1/liujianjian/persuasion_new/train_grpo.py \
  --model_name llama3.1 \
  --sft-merged /data1/liujianjian/persuasion-new/llama31/sft_merged \
  --output-dir /data1/liujianjian/persuasion-new/llama31/grpo_adapter_v0 \
  --merged-output /data1/liujianjian/persuasion-new/llama31/grpo_merged_v0 \
  --max-steps 400 

默认在同一个 Trainer 中执行三个台阶，固定使用初始 SFT policy 作为 KL reference：`0–149` steps 使用 `448/0.25`，`150–299` 使用 `336/0.10`，`300–399` 使用 `272/0.03`，每组分别是 reward clipping 上限和结构权重。单次训练不重新加载 adapter，也不重置 optimizer 或 reference。用实际 Llama tokenizer 审计全部 3150 条新模板 completion，平均 199.34 token、95 分位 212、最长 244 token；272 可以完整容纳全部参考计划，同时仍对采样中的冗长输出施加压缩压力。

最后在同一 test split 上对比，GRPO 只有在语义指标不降、有效率不降且长度下降时才应被接受：

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --adapter /data1/liujianjian/persuasion-new/llama31/grpo_adapter \
  --output /data1/liujianjian/persuasion-new/llama31/grpo_test.json
```

## 调参顺序

先固定数据和 SFT，只调整 GRPO。若语义下降，依次把 `--learning-rate` 降到 `5e-7`、把 `--beta` 提到 `0.08`，或减少第三阶段的步数。若第三阶段 JSON 经常在末标签前截断，把 `--phase3-token-limit` 从 272 提到 288 或 300。若所有候选奖励近似相同，先检查 `reward_log.jsonl` 的 `reward_std`，再考虑把 `--num-generations` 提到 12，而不是提高学习率。

论文的“越短越好”在这里不是最终目标。结构化策略必须完整，因此 token clipping 的下限应由验证集的完整 JSON 长度分布决定；不能机械照搬论文的 500 token。

## World-model 消融

完整模型准备好后，`eval/0-generate-persuasion-data.py` 默认使用同一个固定 persuader 和
persuadee 模拟器，分别让 base、SFT、GRPO 作为 world model 生成三组同条件对话。world model
提示与 SFT/GRPO 共用 `psychological_strategy_plan_v2`；生成的策略只交给 persuader 参考。
评估脚本及标准/严格两套成功口径见 `eval/README.md`。
