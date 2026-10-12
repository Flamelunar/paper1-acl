# GRPO 内化训练方法说明

本文档解释 `grpo.py` 中的 GRPO 训练流程，重点说明：

- 长度减少是如何实现的；
- 结构奖励如何逐步衰减；
- 内化训练过程如何从 SFT 模型继续推进；
- 当前代码到底是“训练过程中逐步缩短”，还是“分多轮完整数据集训练”。

对应代码文件：

- `latent_agents/grpo.py`

对应论文思想：

- `Latent Agents: A Post-Training Procedure for Internalized Multi-Agent Debate`
- Section 2.3: Reinforcement Learning for Internalization

---

## 1. 总体结论

当前 `grpo.py` 采用的是 **分阶段 iterative length pruning**。

也就是说，代码不是在一个 epoch 或一次完整数据遍历内部逐 step 连续缩短长度，而是：

1. 先设定多个长度阶段；
2. 每个阶段使用一个固定的 `max_tokens`；
3. 每个阶段都用完整训练集跑 GRPO；
4. 一个阶段结束后保存模型；
5. 将该阶段的 adapter merge 回 base model；
6. 再进入下一阶段，使用更短的 `max_tokens` 继续训练。

默认配置下，长度阶段为：

```text
2048 -> 1280 -> 512
```

因此，默认训练流程是：

```text
SFT model
  ↓
GRPO iteration 1: max_tokens = 2048, full train set, 2 epochs
  ↓
merge/reload
  ↓
GRPO iteration 2: max_tokens = 1280, full train set, 2 epochs
  ↓
merge/reload
  ↓
GRPO iteration 3: max_tokens = 512, full train set, 2 epochs
  ↓
final model
```

所以问题中的两个选项里，当前代码对应的是：

> 训练三轮，每一轮都是完整的一整个数据集，然后每轮逐步减少长度。

---

## 2. GRPO 从哪里开始训练

`grpo.py` 并不是从 base model 直接开始 RL，而是先加载 SFT 之后的 LoRA adapter。

入口逻辑如下：

```python
base_model = AutoModelForCausalLM.from_pretrained(...)
model = PeftModel.from_pretrained(base_model, args.sft_model_path)
model = model.merge_and_unload()
```

含义是：

1. 先加载原始 base model；
2. 再加载 SFT 阶段得到的 adapter；
3. 将 SFT adapter merge 进 base model；
4. 得到一个已经学会显式 debate 结构的模型；
5. 再以这个模型作为 GRPO 内化训练的起点。

因此，GRPO 阶段的任务不是从零学 debate，而是在 SFT 已经学会显式格式的基础上，进一步压缩和内化推理过程。

---

## 3. 长度阶段如何生成

长度阶段由 `train_with_iterative_pruning()` 生成。

关键代码：

```python
def train_with_iterative_pruning(
    model,
    tokenizer,
    dataset,
    save_dir_base,
    model_config,
    initial_max_tokens=2048,
    final_max_tokens=512,
    num_iterations=3,
    base_model_id=None,
):
    token_limits = np.linspace(initial_max_tokens, final_max_tokens, num_iterations, dtype=int)
```

默认参数是：

```text
initial_max_tokens = 2048
final_max_tokens = 512
num_iterations = 3
```

因此：

```python
np.linspace(2048, 512, 3, dtype=int)
```

得到：

```text
[2048, 1280, 512]
```

每个值对应一轮 GRPO 训练。

---

## 4. 每一轮如何使用固定长度

外层循环如下：

```python
for iteration, max_tokens in enumerate(token_limits):
    reward_function_wrapper.tokenizer = tokenizer
    reward_function_wrapper.max_tokens = int(max_tokens)
```

每一轮开始时，代码会把当前阶段的 `max_tokens` 写入 `reward_function_wrapper`。

这意味着：

- 第 1 轮所有 reward 都使用 `max_tokens=2048`；
- 第 2 轮所有 reward 都使用 `max_tokens=1280`；
- 第 3 轮所有 reward 都使用 `max_tokens=512`。

在同一个 `GRPOTrainer.train()` 内部，`max_tokens` 不会继续变化。

因此，当前实现是 **阶段式缩短**，不是 **step-wise 连续退火**。

---

## 5. 每轮是否使用完整数据集

每一轮都会重新准备训练集：

```python
train_dataset = prepare_dataset(dataset['train'], tokenizer, int(max_tokens))
```

但 `prepare_dataset()` 实际上只是将样本转成 GRPO 所需格式：

```python
def prepare_dataset(dataset, tokenizer, max_tokens: int):
    def fmt(example):
        prompt = format_prompt(example['question'])
        toks = tokenizer(prompt, truncation=True, max_length=2048)
        return {
            'prompt': prompt,
            'input_ids': toks['input_ids'],
            'attention_mask': toks['attention_mask'],
            'gold_answer': example['gold_answer'],
        }
    return dataset.map(fmt, remove_columns=dataset.column_names, desc="Preparing dataset")
```

这里的 `max_tokens` 并没有用于筛选、截断或减少数据集。

因此，每一轮使用的仍然是同一个完整的 `dataset['train']`。

每轮 GRPO 配置中还有：

```python
num_train_epochs = 2
```

所以默认情况下：

```text
每个长度阶段完整训练集跑 2 个 epoch
总共 3 个长度阶段
总训练量约等于 6 个 epoch
```

---

## 6. 长度裁剪发生在哪里

长度裁剪不是发生在模型生成阶段，而是发生在 reward 计算阶段。

生成阶段的配置是：

```python
max_completion_length = 2048
```

也就是说，即使最后一轮 `max_tokens=512`，模型仍然可以生成最多 2048 token。

真正的裁剪发生在 `reward_function()` 里：

```python
if orig_len > max_tokens:
    completion = clip_completion(completion, max_tokens, tokenizer)
    n_clipped += 1
```

`clip_completion()` 的逻辑是：

```python
def clip_completion(completion: str, max_tokens: int, tokenizer) -> str:
    tokens = tokenizer.encode(completion, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return completion
    return tokenizer.decode(tokens[:max_tokens], skip_special_tokens=False)
```

也就是说：

- 模型可以生成长 completion；
- reward 函数只保留前 `max_tokens` 个 token；
- 后面的内容在 reward 计算中被丢弃；
- 如果正确答案出现在被裁掉的后半部分，就拿不到正确性奖励。

这就是 length clipping reward 的实现方式。

---

## 7. 正确性奖励如何推动内化

正确性奖励基于裁剪后的 completion 计算。

关键代码：

```python
pred = extract_boxed_answer(completion)
if pred == str(gold):
    cr = 1.0
else:
    cr = 0.0
```

注意，这里的 `completion` 已经可能被截断。

因此：

```text
如果模型把正确答案写在 max_tokens 之后
    → reward 函数看不到正确答案
    → correctness reward = 0

如果模型在 max_tokens 之前写出正确答案
    → reward 函数能看到正确答案
    → correctness reward = 1
```

随着 `max_tokens` 从 2048 降到 512，模型必须越来越早地给出正确答案。

这会形成一种优化压力：

- 早期可以显式展开完整 debate；
- 后期不能再依赖冗长 transcript；
- 模型需要把一部分多 agent 推理过程压缩到内部表示里；
- 最终更快生成正确答案。

这就是代码层面的 internalization。

---

## 8. 结构奖励如何逐步衰减

结构奖励由 `DEBATE_WEIGHTS` 定义：

```python
DEBATE_WEIGHTS = {
    "<|Round 1 - Initial Solutions|>": 0.3,
    "<|Round 2 - Revision|>": 0.3,
    "<|Agent 1 Solution|>": 0.3,
    "<|Agent 2 Solution|>": 0.3,
    "<|Agent 3 Solution|>": 0.3,
    "<|Agent 1 Revision|>": 0.3,
    "<|Agent 2 Revision|>": 0.3,
    "<|Agent 3 Revision|>": 0.3,
    "<|Consensus|>": 0.5,
    "<|endofdebate|>": 0.3,
}
```

结构奖励的衰减由 `_structure_reward_coeff()` 控制：

```python
def _structure_reward_coeff(max_tokens: int) -> float:
    initial, final = 2048, 500
    if max_tokens >= initial:
        return 1.0
    if max_tokens <= final:
        return 0.05
    progress = (max_tokens - final) / (initial - final)
    return 0.1 + 0.9 * progress
```

含义是：

- 当 `max_tokens` 很大时，结构奖励系数高；
- 当 `max_tokens` 变小时，结构奖励系数下降；
- 模型越到后期，越不需要完整显式输出所有 debate 标签。

结构奖励计算逻辑：

```python
sr = sum(
    w if tok in _ALWAYS_FULL else w * coeff
    for tok, w in DEBATE_WEIGHTS.items()
    if tok in completion
)
```

其中：

```python
_ALWAYS_FULL = {"<|Consensus|>", "<|endofdebate|>"}
```

这两个标签始终给完整奖励，不随 `coeff` 衰减。

这表示代码仍然鼓励模型保留：

- 最终共识；
- debate 结束标记。

但对中间 agent 和 round 标签的鼓励会逐步减弱。

---

## 9. 默认实现和论文描述的细微差别

论文描述中，RL 阶段大意是：

```text
长度限制从约 2000 token 逐步退火到约 500 token
结构奖励权重从 1.0 逐渐降低到 0.05
```

代码默认值是：

```text
initial_max_tokens = 2048
final_max_tokens = 512
num_iterations = 3
```

并且 `_structure_reward_coeff()` 内部使用：

```text
initial = 2048
final = 500
```

因此最后一轮 `max_tokens=512` 时，结构奖励系数并不是精确等于 `0.05`，而是略高于 `0.05`。

因为：

```text
512 > 500
```

所以会进入线性插值分支。

这是一个实现上的小差异，但总体思想仍然一致：

- token budget 逐步变小；
- 结构奖励逐步变弱；
- 正确答案必须越来越早出现。

---

## 10. 每一轮训练后的模型如何传递到下一轮

每一轮训练结束后，模型会保存到当前阶段目录：

```python
trainer.save_model(save_dir)
tokenizer.save_pretrained(save_dir)
```

如果还没到最后一轮，则重新加载 base model，并把当前阶段 adapter merge 进去：

```python
base = AutoModelForCausalLM.from_pretrained(...)
current_model = PeftModel.from_pretrained(base, save_dir).merge_and_unload()
```

然后这个 merged model 会成为下一轮的 `current_model`。

因此训练不是三次互不相关的训练，而是连续推进：

```text
iteration 1 的结果
  → merge
  → iteration 2 的起点
  → merge
  → iteration 3 的起点
```

这就是 iterative pruning 的连续性。

---

## 11. 两个容易混淆的 num_iterations

代码里有两个名字很像的 `num_iterations`。

### 11.1 外层 pruning iteration

这是函数参数：

```python
train_with_iterative_pruning(..., num_iterations=3)
```

它决定长度阶段数量。

默认情况下：

```text
2048 -> 1280 -> 512
```

这是本文讨论的“训练三轮逐步减少长度”。

### 11.2 GRPOConfig 内部 num_iterations

在 `GRPOConfig` 里还有：

```python
num_iterations=3
```

这是 TRL 的 GRPO 内部参数，不是长度减少阶段数。

不要把它和外层 iterative pruning 的 `num_iterations` 混淆。

---

## 12. 当前代码的训练流程总结

当前 `grpo.py` 的完整流程可以总结为：

```text
1. 加载 base model
2. 加载 SFT adapter
3. merge SFT adapter，得到 SFT model
4. 生成 token_limits: [2048, 1280, 512]
5. 对每个 max_tokens:
   5.1 设置 reward_function_wrapper.max_tokens
   5.2 用完整 dataset['train'] 构造 train_dataset
   5.3 创建 GRPOTrainer
   5.4 在该长度限制下训练 2 epochs
   5.5 保存当前阶段模型
   5.6 如果不是最后阶段，merge adapter 并进入下一阶段
6. 返回最终 current_model
```

对应直觉：

```text
先让模型保留完整 debate 结构
再逐步缩短 reward 能看到的有效前缀
同时逐步降低中间结构标签奖励
迫使模型把长 debate 推理压缩到内部
```

---

## 13. 回答关键问题

问题：

> 是一整个数据集里面逐渐控制长度，还是训练三轮，每一轮都是完整的一整个数据集，然后每轮逐步减少长度？

答案：

> 当前代码是第二种：训练三轮，每一轮都是完整的一整个数据集，每一轮使用固定的长度上限，轮与轮之间逐步减少长度。

更精确地说：

- 每一轮完整使用 `dataset['train']`；
- 每一轮 `max_tokens` 固定不变；
- 默认每一轮训练 `2` 个 epoch；
- 轮与轮之间通过 merge/reload 传递模型；
- 默认长度阶段为 `2048 -> 1280 -> 512`；
- length clipping 只影响 reward 计算，不直接限制生成长度。

---

## 14. 对后续迁移到 persuasion world model 的启发

如果把该逻辑迁移到劝说 world model，建议保持同样的两层设计：

1. 生成阶段允许模型输出完整三段内容；
2. reward 阶段只逐步缩短 `DELIBERATION` 段的可见 token budget。

也就是说，对 persuasion 任务更适合：

```text
WORLD_MODEL_JSON 和 PERSUASION_RESPONSE 必须保持完整
DELIBERATION 段逐步缩短
```

否则如果直接裁剪整个 completion，可能会导致：

- JSON 被截断；
- 最终劝说文本被截断；
- reward 无法判断结构化输出是否正确；
- 模型学到的是输出残缺，而不是内化推理。

因此，当前 arithmetic debate 代码的全 completion clipping 思路，在迁移到 persuasion world model 时需要稍作改造：

- 对 `DELIBERATION` 单独做 clipping；
- 对 `WORLD_MODEL_JSON` 做完整性 reward；
- 对 `PERSUASION_RESPONSE` 做策略一致性和安全 reward。

