# Our-PMM · CToMPersu

本项目包含 Our-PMM 世界模型、七个对照方法、训练和评测数据，以及统一的多轮对话和离线评分代码。查看 [实验设置与历史结果](RESULTS.md)。仓库不含基座模型、训练权重、优化器状态或对话运行缓存。

## 在新机器上准备

使用 Linux、Python 3.11、CUDA 和单张 NVIDIA GPU。原实验使用 RTX 3090 24 GiB。先安装与驱动匹配的 PyTorch 2.6.0，再安装其余依赖。以下命令以原环境的 CUDA 11.8 构建为例。

```bash
git clone https://github.com/Flamelunar/paper1-acl.git
cd paper1-acl
conda create -n pmm python=3.11 -y
conda activate pmm
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
bash reproduce.sh check
```

检查命令在 CPU 上校验分卷、解包数据、重建 19,244 条基线监督样本，验证 500 个 GRPO 场景、七个方法导入及 Our-PMM 训练输入。不需要先下载模型。首次检查后，原始语料位于 `CToMPersu/`，结构化样本位于 `our-pmm/data/`。保留 data 下所有分卷，无需 Git LFS。

## 模型与运行

请准备有权使用的 Hugging Face 格式模型，包含权重、配置和 tokenizer。默认目录为 `models/Qwen2.5-7B-Instruct` 和 `models/Llama-3.1-8B-Instruct`。也可在启动前设置下列环境变量，使用绝对路径。受方和裁判共用 Llama 基座，世界模型和劝说者共用 Qwen 基座。

```bash
export PMM_PERSUADER=/path/to/Qwen2.5-7B-Instruct
export PMM_PERSUADEE=/path/to/Llama-3.1-8B-Instruct
bash reproduce.sh all
```

上面的命令会启动实际训练和评测。依次训练基线 6 和 7，评测七个基线，训练 Our-PMM 的 SFT 与 GRPO，最后分别评测这两阶段。默认按 Eval 原顺序取 200 条。要用全量测试集，请改用 `COUNT=525 bash reproduce.sh all`。两种规模分别写入独立的评测目录。CSPE 只有前 200 条配套探针，统一排除历史无效记录 ctom-0131。全量评测时 CSPE 仍只覆盖该子集，详见各次 cspe_summary.json 的 n。

## 单独运行

下列命令均从仓库根目录执行，先执行上面的环境与数据检查。训练与评测分开时，请使用同一实验名。不要同时启动多个占用同一张卡的任务。

```bash
# 仅训练和评测 Our-PMM
bash our-pmm/run.sh fit sft --run main
bash our-pmm/run.sh fit grpo --run main
bash our-pmm/run.sh inference grpo --run main --count 200
bash our-pmm/run.sh compare --folder runs/experiments/main/replay/grpo_200

# 仅运行一个免训练基线
python baselines/benchmark.py direct --count 200
bash our-pmm/run.sh compare --folder ../results/direct_200

# 基线 7 需要基线 6 的完整权重
python baselines/Baseline6_SFT/train.py
python baselines/Baseline7_SFT_GRPO/train.py --group-size 4
python baselines/benchmark.py sft --count 200
python baselines/benchmark.py grpo --count 200
```

| 评测参数 | 方法 | 训练输入 |
|---|---|---|
| direct | Direct | 无 |
| cot | CoT | 无 |
| tomap | ToMAP-Prompt | 无 |
| strategic | Strategic v8 | 无 |
| ma2p | MA²P v8 | 随附策略库与提示模板，无参数训练 |
| sft | SFT LoRA | 5,290 个完整场景，19,244 条劝说者发言 |
| grpo | SFT + GRPO | 基线 SFT 后用 500 个场景，每个采样 4 条完整轨迹 |
| Our-PMM | 受方世界模型 + 三分支树搜索 | SFT 3,000 场景、11,000 条，GRPO 500 场景、1,000 条，每组 8 个预测 |

## 结果与复现范围

- 基线权重在 `weights/`，对话和评分在 `results/<方法>_<条数>/`。Our-PMM 的权重与评测在 `our-pmm/runs/experiments/main/`。compare 的相对路径以 our-pmm 为起点。
- 查看 summary.json 和 evaluations.json。若解析失败，优先读取 valid_summary.json 及其排除列表。CSPE 另存 cspe_summary.json。程序不会将本次结果写入历史表。
- 历史表的 Direct、CoT 从 525 条中取前 200 条，其余方法直接评测 200 条。要匹配原批次边界，请为 Direct、CoT 单独使用 525 并按 evaluations.json 前 200 条计算。生成具有随机性，固定种子也可能产生不同候选。
- 论文主方法为 v5 SFT + GRPO，复用原 v4 SFT 配方，使用 v2 抽样数据和 v5 状态奖励。仓库提供从头训练的主方法。历史的压缩与 Rank 消融仅列于结果表。原结果为合成对话评测，未在新机器上重新测量。
