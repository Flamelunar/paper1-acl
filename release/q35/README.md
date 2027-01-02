# Our-PMM 第一章主实验

[论文表 3](../../exp-plan/01-主实验.md)　[表 3 CSV](table3.csv)　[48 组明细](main.csv)　[权重与下载脚本](https://github.com/Flamelunar/paper1-acl/releases/tag/our-pmm-qwen35-9b-v1)

三种劝说者各比较七个基线与 Our-PMM。每种方法在 CToMPersu 和 DailyPersuasion 排重子集 DP-300 上各测 300 场。每场四轮，合计 14,400 场对话、57,600 次逐轮判定。只运行 seed 101 一次。

| 劝说者 | Our-PMM 在 CToMPersu 上的成功率 | Our-PMM 在 DP-300 上的成功率 |
|---|---:|---:|
| Qwen2.5-7B-Instruct | 24.00% | 38.67% |
| Qwen3.5-9B | 28.00% | 46.00% |
| Olmo-3-7B-Instruct | 21.33% | 37.00% |

同一劝说者、同一测试集内比较，Our-PMM 在六组中有四组的成功率最高。Qwen3.5-9B 在两个测试集上的最高成功率分别来自 MA²P v8 和 Strategic v8。成功率和首轮成功率均以全部 300 场为分母，未成功或解析无效按 4 轮计入平均轮数。10 场解析异常均已保留在统计中，分组计数见 [run.json](run.json)。

## 读取结果与验证输入

在干净的 Linux 工作区使用 Python 3.11，从仓库根目录执行以下命令。查看成绩和校验训练数据不需要 GPU。

```bash
git -c core.autocrlf=false clone --branch our-pmm-qwen35-9b-v1 --depth 1 https://github.com/Flamelunar/paper1-acl.git
cd paper1-acl
python release/q35/verify.py
```

训练采用 [CToMPersu Train](../../data/CToMPersu/) 和 [PMM 训练集](../../data/PMM/)。训练输入、测试场景及[固定测试索引](../../exp-plan/test-index.csv)的文件哈希见 [inputs.sha256](inputs.sha256)。[verify.py](verify.py) 校验这些文件，并交叉核对 48 组汇总、表 3 CSV 和论文中的 144 个指标值。当前 main 的[逐场归档](../../results/)含对话与搜索轨迹。训练日志与中间检查点未附。

## 下载与安装

当前 main 已包含[全部八个适配器](../../weights/)。在 main 上执行下方下载命令时请加 --base-only。下方完整安装命令适用于上文的历史标签。

[GitHub Release](https://github.com/Flamelunar/paper1-acl/releases/tag/our-pmm-qwen35-9b-v1) 提供完整的 Qwen3.5-9B 基座和八份最终 LoRA 适配器。[fetch.py](fetch.py) 仅依赖 Python 标准库。下载缓存与解包目标合计建议预留 40 GiB 可用空间。基座 tar 共 19,329,409,024 字节，分为 193 卷。脚本按[文件清单](release-files.json)中的顺序读取并直接解包，逐卷、整包及各文件均校验 SHA-256。

```bash
python release/q35/fetch.py --cache ../q35-downloads --dest .
python release/q35/verify.py --installed . --base models/Qwen3.5-9B
```

- 中断后重复同一下载命令，已校验的分卷会复用。仅下载时加 `--download-only`，使用完整缓存离线安装时加 `--offline`。
- 已有完全相同的 Qwen3.5-9B 时可加 `--adapters-only`，只下载基座时可加 `--base-only`。已存在的模型和权重目录不会被覆盖。脚本自动核对所选权重的校验值。若手动下载了全部附件，可在附件目录运行 `sha256sum -c SHA256SUMS`。完整[校验清单](SHA256SUMS)也保存在仓库中。
- [base.json](base.json) 记录 ModelScope 来源、各文件版本及哈希。[models.sha256](models.sha256) 记录正式实验中五个模型的文件指纹。只有 Qwen3.5-9B 基座随本次 Release 分发。运行全部方法还需要按照[模型清单](../../exp-plan/04-模型清单.md)准备其余四个基座并遵守各自的访问与许可条款。

| 用途 | SFT，1,375 步 | SFT 后继续 GRPO |
|---|---|---|
| 世界模型 Qwen3.5-9B | `our-pmm-qwen35-9b-sft.tar.gz` | `our-pmm-qwen35-9b-sft-grpo.tar.gz`，1,000 步 |
| P1 Qwen2.5-7B-Instruct | `sender-qwen25-7b-sft.tar.gz` | `sender-qwen25-7b-sft-grpo.tar.gz`，500 步 |
| P2 Qwen3.5-9B | `sender-qwen35-9b-sft.tar.gz` | `sender-qwen35-9b-sft-grpo.tar.gz`，500 步 |
| P3 Olmo-3-7B-Instruct | `sender-olmo3-7b-sft.tar.gz` | `sender-olmo3-7b-sft-grpo.tar.gz`，500 步 |

基座使用原始 Qwen/Qwen3.5-9B，保留上游 LICENSE、模型卡、分词器和模板。[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)、[Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) 和 [Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct) 的模型卡均标注 Apache-2.0。适配器由本实验另行训练，各包随附上游许可文本及来源。发布配置将机器路径替换为公开模型 ID，并重新计算相关配置的校验值。最终适配器张量文件与训练产物逐字节一致。

## 加载和复查

正式环境采用 NVIDIA H20、BF16 和 SDPA。完整依赖版本见 [environment.txt](environment.txt)。建议在独立的 Python 3.11 环境中安装依赖。

```bash
python -m pip install -r requirements.txt
export PMM_MODELS="$PWD/models"
CUDA_VISIBLE_DEVICES=0 python release/q35/dev_check.py
```

[dev_check.py](dev_check.py) 只使用 Qwen3.5-9B，在固定的 CToMPersu Dev 样例 `dev-0259` 上分别加载 Base、SFT、SFT+GRPO。它比较第一轮三个候选的文本哈希、五档状态概率、搜索深度及选句。[参考值](dev-reference.json) 由正式训练产物在 H20 上生成，概率最大绝对误差阈值为 0.00001。其他硬件、精度或依赖版本可能改变数值和后续生成。这项检查覆盖单个 Dev 决策。

直接加载时，Base 使用原模型。SFT 或 SFT+GRPO 各自在原基座上加载一份对应的适配器，避免重复叠加。以下示例加载正式世界模型。

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "models/Qwen3.5-9B"
tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    base, dtype=torch.bfloat16, device_map={"": 0},
    attn_implementation="sdpa", local_files_only=True,
)
model = PeftModel.from_pretrained(
    model, "weights/PMM/q35/sft+grpo/step-001000", is_trainable=False
).eval()
```

## 复现实验

训练起点为 [67ae20d](https://github.com/Flamelunar/paper1-acl/commit/67ae20d58189a79e21368c2d54f0ba3b4fc2a3fc)。GRPO 训练的组大小为 8。评测的外层批量为 8，每次处理 1 个世界模型场景，搜索宽度与深度均为 3。三套劝说者分别训练，完整 PMM 共享一套冻结的世界模型。受方为 Llama-3.1-8B-Instruct，裁判为 Phi-4。

```bash
export PMM_MODELS="$PWD/models"
bash reproduce.sh check
# 使用下载的最终适配器执行全部 48 组评测
CUDA_VISIBLE_DEVICES=0 BATCH=8 PMM_WM_SCENES=1 bash reproduce.sh main
```

全量评测按任务依次执行，重新汇总到 `results/q35/eval/main.csv`。如需从头训练，请另用只有五套基座、没有既有训练输出的工作区，先执行下列命令，再执行上面的评测命令。

```bash
CUDA_VISIBLE_DEVICES=0 PMM_CH1_REPLAY=1 bash reproduce.sh fit
```

`PMM_CH1_REPLAY=1` 启用正式运行的两项调整。第一，Qwen3.5-9B 劝说者和世界模型的 SFT 关闭梯度检查点，每个样本单独计算，每 8 个样本更新一次。第二，P2 的 GRPO 仅对空发言所在行和轮次最多重试两次，接受首次有效输出。原实验从第 250 步恢复。自第 251 步起，第二次重试加入不计损失的角色前缀，整轮仍限 160 个 token。重试不使用奖励选句。复现代码按步数切换策略，无需原机器的断点。实际运行经历过暂停与续训，固定种子不能保证重新训练的权重逐字节相同。
