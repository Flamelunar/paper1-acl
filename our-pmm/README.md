# Our-PMM

劝说者负责提出三种说法，世界模型预测受方对每种说法的反应。PMM 比较三条模拟路径，只把选中的第一句发给受方。收到实际回复后，下一轮重新规划。

## 训练

![先用逐轮标注监督微调，再对同一前缀的八次预测做组内比较，得到冻结的世界模型](figures/training.svg)

训练时，Qwen3.5-9B 扮演受方。SFT 学习从公开对话和候选话术预测下一轮立场与回复。GRPO 从 SFT 权重出发，比较同一输入下的八个预测。训练信号来自标注立场、分析对预测的帮助和输出格式。评测裁判 Phi-4 不提供训练奖励。

[训练入口](pmm/fit.py) · [SFT](pmm/supervision.py) · [GRPO](pmm/policy.py) · [世界模型权重](../weights/PMM/q35/)

## 每轮推理

![三句候选交给世界模型模拟评分，或在自选消融中由劝说者直接选序号](figures/inference.svg)

主实验走左侧绿色路线。每个候选只向前延伸一条路径，当前层算第一层。四轮对话中，各轮最多分别看 3、3、2、1 层。世界模型只在还要向下推演时生成模拟回复。劝说者据此续写下一句。每层比较三条路径的相对得分，再折扣求和。

[生成候选与模拟回复](pmm/actor.py) · [前瞻和评分](pmm/planning.py) · [推理入口](pmm/inference.py)

## 三候选自选消融保留了什么？

右侧橙色路线只用于对照。它保留候选生成，移除世界模型及其多步评分。Olmo 看到背景、目标、公开历史和打乱顺序的三句话，只能返回一个序号。实际对话仍由 Llama-3.1-8B-Instruct 扮演受方。

| 对照 | 由谁选句 | 世界模型加载的权重 |
|---|---|---|
| Direct | 直接发送第一句 | 不调用世界模型 |
| 三候选自选 | Olmo 直接选序号 | 不调用世界模型 |
| Base WM | PMM 根据模拟得分选择 | 原始 Qwen3.5-9B |
| SFT WM | 同上 | Qwen3.5-9B 加 SFT 适配器 |
| 完整 PMM | 同上 | Qwen3.5-9B 加 SFT 后继续 GRPO 的最终适配器 |

**如何解读结果**　两个数据集共 600 场，首轮三句候选与完整 PMM 逐字一致。后续轮次按各自实际历史重新生成。自选组有 533 场至少一次未返回有效序号，出错时回退到 Direct，整场按失败、4 轮计。因此成功率差距也包含序号输出失败的影响。若要考察保留世界模型时 GRPO 的作用，应比较 SFT WM 与完整 PMM。

[消融设计](../exp-plan/02-消融实验.md) · [逐组成绩](../results/summary-ablation.csv) · [自选异常记录](../results/self-issues.csv)

## 运行命令

从[仓库根目录](../README.md)执行训练和评测。训练样本位于 [data/PMM](../data/PMM/)，固定场景划分位于 [data/CToMPersu](../data/CToMPersu/)。所有模型使用本地目录。

```bash
bash our-pmm/run.sh fit sft --run q35
bash our-pmm/run.sh fit grpo --run q35
bash our-pmm/run.sh inference grpo --run q35 --dataset ctom --seed 101
```

默认训练输出位于仓库的 `weights/PMM/q35/{sft,sft+grpo}`，评测输出位于 `results/q35/eval/`。完整主实验请使用根目录的 reproduce.sh。
