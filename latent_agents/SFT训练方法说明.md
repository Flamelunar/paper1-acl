# SFT 训练方法说明

本文档解释 `sft.py` 中的监督微调流程，重点说明：

- `arithmetic_3_2.json` 中哪些字段被使用；
- 哪些内容作为模型输入；
- 哪些 token 被 mask；
- 哪些 token 参与交叉熵损失；
- SFT 阶段如何对应论文中的 debate structure learning。

对应代码文件：

- `latent_agents/sft.py`

对应数据文件：

- `latent_agents/data/arithmetic_3_2.json`

对应论文思想：

- `Latent Agents: A Post-Training Procedure for Internalized Multi-Agent Debate`
- Section 2.2: Debate Structure Learning

---

## 1. 总体结论

当前 `sft.py` 的监督微调目标是：

```text
输入: Problem: {question}
输出: 完整 debate_trace
```

也就是说，SFT 阶段不是训练模型直接输出最终答案，也不是只蒸馏 `gold_answer`。

它训练的是：

> 给定一个 arithmetic problem，让模型生成完整的 multi-agent debate transcript。

因此，SFT 阶段学习的是显式辩论结构，包括：

- round 标签；
- agent 标签；
- 每个 agent 的初始回答；
- 每个 agent 的 revision；
- 最终 consensus；
- debate 结束标记。

这和论文中的目标一致：

> SFT first teaches the model to replicate the debate structure.

---

## 2. 原始数据字段

`arithmetic_3_2.json` 中每条样本大致如下：

```json
{
  "question": "91+24*13+45-41*38",
  "debate_trace": "<|Round 1 - Initial Solutions|>\n\n<|Agent 1 Solution|>: ...\n\n<|Consensus|>\nAll agents reached a consensus of \\boxed{-1110}\n\n<|endofdebate|>",
  "gold_answer": "-1110"
}
```

三个字段的用途如下：

| 字段 | SFT 中的作用 | 是否参与交叉熵损失 |
|---|---|---|
| `question` | 作为 prompt 输入 | 否 |
| `debate_trace` | 作为模型要学习生成的目标文本 | 是 |
| `gold_answer` | SFT 中不使用 | 否 |

`gold_answer` 在 SFT 阶段不参与训练。它主要用于后续 GRPO 的 correctness reward，以及 evaluation 阶段判断答案是否正确。

---

## 3. 训练文本如何构造

训练文本在 `DebateDataset` 中构造。

关键代码：

```python
text = f"Problem: {question}\n\n{example['debate_trace']}"
```

因此，一条样本最终变成：

```text
Problem: 91+24*13+45-41*38

<|Round 1 - Initial Solutions|>

<|Agent 1 Solution|>: ...
<|Agent 2 Solution|>: ...
<|Agent 3 Solution|>: ...

<|Round 2 - Revision|>

<|Agent 1 Revision|>: ...
<|Agent 2 Revision|>: ...
<|Agent 3 Revision|>: ...

<|Consensus|>
All agents reached a consensus of \boxed{-1110}

<|endofdebate|>
```

其中：

- `Problem: 91+24*13+45-41*38\n\n` 是输入 prompt；
- 后面的完整 `debate_trace` 是训练目标。

---

## 4. 当前主路径使用完整 debate trace

`DebateDataset` 支持两种构造方式：

1. `use_full=True`
2. `use_full=False`

主函数中使用的是：

```python
train_dataset = DebateDataset(
    dataset['train'],
    tokenizer,
    max_length=model_config["max_length"],
    use_full=True
)
```

所以当前主训练路径是：

```text
一条原始 debate 样本 -> 一条完整 SFT 样本
```

即完整轨迹训练。

代码中虽然保留了 `use_full=False` 的 round-level 切分逻辑，但主函数没有使用。

因此，当前 SFT 对应论文中的：

> train the model on the entire debate trace

而不是：

- 只训练最终答案；
- 只训练最终 consensus；
- 分 round 局部训练。

---

## 5. input_ids 如何构造

在 `__getitem__()` 中，完整文本会被 tokenizer 编码：

```python
encodings = self.tokenizer(
    text,
    truncation=True,
    max_length=self.max_length,
    return_tensors="pt"
)

input_ids = encodings["input_ids"][0]
```

`input_ids` 包含：

```text
Problem: {question}\n\n{debate_trace}
```

也就是说，prompt 和目标输出都在同一个 causal LM 序列中。

---

## 6. labels 如何构造

labels 初始时直接复制 `input_ids`：

```python
labels = input_ids.clone()
```

如果不做任何 mask，那么 causal LM 会对整段文本计算 next-token loss。

但当前代码会把 prompt 部分 mask 掉。

---

## 7. prompt 部分如何 mask

代码先找到 prompt 结束位置：

```python
if text.startswith('Problem:'):
    prompt_end = text.find('\n\n')
    if prompt_end != -1:
        prompt_end += 2
    else:
        prompt_end = 0
else:
    prompt_end = 0
```

对于完整文本：

```text
Problem: 91+24*13+45-41*38

<|Round 1 - Initial Solutions|>
...
```

`text.find('\n\n')` 会定位到第一处空行，也就是 `Problem` prompt 和 `debate_trace` 之间的分隔处。

`prompt_end += 2` 表示把两个换行符也包含进 prompt。

因此 prompt 部分是：

```text
Problem: 91+24*13+45-41*38\n\n
```

接着重新 tokenize prompt：

```python
prompt_ids = self.tokenizer(
    text[:prompt_end],
    truncation=True,
    max_length=self.max_length,
    return_tensors="pt"
)["input_ids"][0]
```

然后 mask：

```python
labels[:len(prompt_ids)] = -100
```

在 PyTorch / Hugging Face causal LM 中，`labels=-100` 的位置不会参与交叉熵损失。

所以：

```text
Problem: {question}\n\n
```

这一段不会被训练预测。

---

## 8. 哪些 token 参与交叉熵损失

参与交叉熵损失的是 `debate_trace` 部分。

具体包括：

- `<|Round 1 - Initial Solutions|>`
- `<|Agent 1 Solution|>`
- Agent 1 的完整初始回答
- `<|Agent 2 Solution|>`
- Agent 2 的完整初始回答
- `<|Agent 3 Solution|>`
- Agent 3 的完整初始回答
- `<|Round 2 - Revision|>`
- `<|Agent 1 Revision|>`
- Agent 1 的 revision
- `<|Agent 2 Revision|>`
- Agent 2 的 revision
- `<|Agent 3 Revision|>`
- Agent 3 的 revision
- `<|Consensus|>`
- consensus 文本
- `<|endofdebate|>`

交叉熵目标可以理解为：

```text
在看到 Problem prompt 后，逐 token 预测完整 debate_trace。
```

---

## 9. 哪些 token 不参与交叉熵损失

不参与交叉熵损失的 token 有两类：

### 9.1 Prompt 部分

即：

```text
Problem: {question}\n\n
```

这些位置在 `labels` 中被设为 `-100`。

### 9.2 Padding 部分

batch collate 时，不同样本长度会被 padding 到同一长度。

padding 位置的 `labels` 也被设为 `-100`：

```python
labels = _pad_seq(
    [b["labels"] for b in batch],
    batch_first=True,
    padding_value=-100
)
```

因此 padding token 也不会参与交叉熵损失。

---

## 10. attention_mask 和 labels mask 的区别

代码中同时存在：

- `attention_mask`
- `labels = -100`

它们作用不同。

| 机制 | 取值 | 作用 |
|---|---|---|
| `attention_mask` | `1 / 0` | 控制模型是否 attend 到该位置，主要用于 padding |
| `labels` mask | `-100` | 控制该位置是否参与 loss |

在当前实现中：

- prompt 部分 `attention_mask=1`，模型可以看见；
- prompt 部分 `labels=-100`，但不计算 loss；
- debate_trace 部分 `attention_mask=1`，模型可以看见且计算 loss；
- padding 部分 `attention_mask=0`，`labels=-100`。

也就是说，模型可以利用 prompt 作为条件，但不会被要求重建 prompt。

---

## 11. Special tokens 如何参与训练

代码定义了 debate special tokens：

```python
DEBATE_SPECIAL_TOKENS = [
    '<|Round 1 - Initial Solutions|>',
    '<|Round 2 - Revision|>',
    '<|Agent 1 Solution|>',
    '<|Agent 2 Solution|>',
    '<|Agent 3 Solution|>',
    '<|Agent 1 Revision|>',
    '<|Agent 2 Revision|>',
    '<|Agent 3 Revision|>',
    '<|Consensus|>',
    '<|endofdebate|>',
]
```

训练前会加入 tokenizer：

```python
special_tokens = [
    AddedToken(tag, single_word=False, lstrip=False, rstrip=False, normalized=False)
    for tag in DEBATE_SPECIAL_TOKENS
]

num_added = tokenizer.add_special_tokens({
    'additional_special_tokens': special_tokens
})
```

然后 resize model embedding：

```python
model.resize_token_embeddings(len(tokenizer))
```

新增 token 的 embedding 会被初始化为已有 embedding 的均值：

```python
mean_embed = embed_weight[:original_vocab_size].mean(dim=0)
embed_weight[i] = mean_embed
```

LoRA 配置中还指定：

```python
modules_to_save=["embed_tokens", "lm_head"]
```

这表示：

- 新增 special token 的输入 embedding 会被训练；
- 输出头 `lm_head` 也会保存；
- 模型能学会生成这些结构标签。

这对 SFT 学习 debate structure 很关键。

---

## 12. LoRA 微调配置

SFT 使用 LoRA，而不是全参数微调。

关键配置：

```python
lora_config = LoraConfig(
    r=32,
    lora_alpha=32,
    target_modules=model_config["lora_target_modules"],
    lora_dropout=0,
    bias="none",
    task_type="CAUSAL_LM",
    modules_to_save=["embed_tokens", "lm_head"],
)
```

默认 target modules 包括：

```text
q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
```

因此训练更新的是：

- LoRA adapter 参数；
- 新增 special token 相关的 `embed_tokens`；
- `lm_head`。

---

## 13. 训练超参数

不同模型的 SFT 超参数在 `get_model_config()` 中定义。

### LLaMA-3.1 8B

```text
max_length = 2048
learning_rate = 5e-5
batch_size = 2
gradient_accumulation_steps = 8
num_train_epochs = 3
```

### Qwen2.5 7B

```text
max_length = 2048
learning_rate = 5e-5
batch_size = 2
gradient_accumulation_steps = 8
num_train_epochs = 3
```

### Mistral Nemo 12B

```text
max_length = 2048
learning_rate = 3e-5
batch_size = 1
gradient_accumulation_steps = 16
num_train_epochs = 6
```

训练使用：

- `bf16=True`
- `gradient_checkpointing=True`
- `optim="adamw_torch"`
- `lr_scheduler_type="cosine"`
- `warmup_ratio=0.1`

---

## 14. 当前 SFT 的训练目标公式化理解

令：

```text
x = "Problem: {question}\n\n"
y = debate_trace
```

完整 token 序列为：

```text
[x, y]
```

labels 为：

```text
[-100 for tokens in x] + [token ids for tokens in y]
```

causal LM loss 为：

```text
L = - sum log p(y_t | x, y_<t)
```

也就是说：

> 模型在条件 prompt `x` 下，通过 next-token prediction 学习生成完整 debate trace `y`。

---

## 15. 和论文方法的对应关系

论文中 SFT 的目标是：

> teach the model to mimic the conversational structure and format of a multi-agent debate.

当前代码实现正是：

- 输入一个 arithmetic problem；
- 监督模型输出完整 multi-agent debate trace；
- 使用结构标签明确 agent 和 round；
- 通过交叉熵训练所有 debate trace token。

因此，SFT 阶段承担的是：

```text
显式 debate 结构学习
```

而不是：

```text
答案正确性优化
```

答案正确性更多由后续 GRPO 通过 `gold_answer` 和 length clipping reward 来强化。

---

## 16. 对迁移到 persuasion world model 的启发

如果迁移到 persuasion world model，SFT 数据可以类比设计为：

```text
输入:
Scenario: ...
Dialogue History: ...
Candidate Strategies: ...

输出:
<|Deliberation|>
...
<|WorldModel|>
{...}
<|Persuasion|>
...
<|End|>
```

mask 逻辑应保持一致：

- 输入 prompt 部分设为 `labels=-100`；
- 输出的 deliberation、world model JSON、persuasion response 参与交叉熵；
- padding 位置设为 `labels=-100`。

如果要完整借鉴当前 SFT 逻辑，那么 persuasion 版 SFT 的核心就是：

```text
输入现实场景和对话历史
监督模型生成完整显式多角色劝说审议轨迹 + 结构化预测 + 最终回复
```

后续 RL 再逐步缩短 deliberation，让模型把审议过程内化。

