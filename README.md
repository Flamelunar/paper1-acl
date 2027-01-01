# Our-PMM · Qwen3.5-9B

世界模型在每轮对话中比较候选劝说话术。用 CToMPersu Train 训练，冻结后在 CToMPersu、DailyPersuasion 上测试。仓库含训练代码、七种基线、测试场景和实验计划。**第一章主实验已完成**。在三个劝说者、八种方法和两个数据集上共完成 14,400 场对话和 57,600 次逐轮判定。固定 seed 101。[表 3](exp-plan/01-主实验.md) 和 [CSV](release/q35/table3.csv) 给出全部成绩。[下载与复现](release/q35/README.md) 包含基座、八个最终适配器和正式运行参数。[历史结果](RESULTS.md) 仅对应旧配置，不能作为本版成绩。

[主实验](exp-plan/01-主实验.md) · [消融](exp-plan/02-消融实验.md) · [分析](exp-plan/03-分析实验.md) · [模型清单](exp-plan/04-模型清单.md) · [数据来源](data/README.md)

## 数据统计

| 数据集 | 用途 | 场景数 | 总轮次（Turns） |
|:---|:---|---:|---:|
| CToMPersu | SFT | 3,000 | 11,000 |
| CToMPersu | GRPO | 500 | 1,817 |
| CToMPersu | 测试 | 300 | 1,200 |
| DailyPersuasion | 跨数据集测试 | 300 | 1,200 |

一轮包含劝说者的一次发言和受方的一次回复。

- **训练**按所选场景的原始完整轮次统计。SFT 与 GRPO 场景互不重叠。PMM 从每个 GRPO 场景选 2 轮，共 1,000 个训练前缀。
- **测试**按每个劝说者、每种方法、每次运行统计。两个[测试集](exp-plan/test-index.csv)各覆盖 35 个领域，每场从空历史开始，固定 4 轮，每个数据集共 **300 × 4 = 1,200 轮**。

### CToMPersu 原始对话长度分布

| 划分 | 3 轮场景 | 4 轮场景 | 场景数 | 原始总轮次 |
|:---|---:|---:|---:|---:|
| Train · SFT | 1,000 | 2,000 | 3,000 | 11,000 |
| Train · GRPO | 183 | 317 | 500 | 1,817 |
| **Train · 合计** | **1,183** | **2,317** | **3,500** | **12,817** |
| Test | 123 | 177 | 300 | 1,077 |

原始总轮次 = 3 × 三轮场景数 + 4 × 四轮场景数。测试集的原始对话共 1,077 轮，正式评测按每场 4 轮重新生成，共 1,200 轮。仅计完整问答对，GRPO 中一条对话末尾的无角色文本不单独计轮。

### DailyPersuasion 原始对话长度分布

[跨数据集测试集](data/DailyPersuasion/test.jsonl)包含 **300 个场景**，每个场景对应 6 段原始对话。按[场景索引](exp-plan/test-index.csv)回查原始数据，统计如下。

| 对话长度 | 涉及场景数 | 对话数 | 对话占比 | 原始总轮次 |
|:---|---:|---:|---:|---:|
| 3 轮 | 3 | 3 | 0.17% | 9 |
| 4 轮 | 206 | 447 | 24.83% | 1,788 |
| 5 轮 | 296 | 963 | 53.50% | 4,815 |
| 6 轮 | 176 | 336 | 18.67% | 2,016 |
| 7 轮 | 40 | 45 | 2.50% | 315 |
| 8 轮 | 6 | 6 | 0.33% | 48 |
| **Test · 合计** | **300** | **1,800** | **100%** | **8,991** |

同一场景可包含不同长度的对话，因此各行场景数有重叠，合计按场景去重。正式评测每场只生成 1 段 4 轮对话，共 **300 × 4 = 1,200 轮**。

## 目录

| 目录 | 内容 |
|---|---|
| [data/CToMPersu](data/CToMPersu/) | 300 条测试场景、基线 SFT 原始 3,000 场索引及 GRPO 500 场 |
| [data/PMM](data/PMM/) | 世界模型训练集，SFT 11,000 条，GRPO 1,000 条 |
| [data/DailyPersuasion](data/DailyPersuasion/) 和 [data/INSPIRED](data/INSPIRED/) | 仅测试 DailyPersuasion 300 场，INSPIRED 仅存档 |
| baselines/、our-pmm/、evaluation/ | 七个基线、世界模型、统一评估 |
| models/ | 基础模型目录，可通过 PMM_MODELS 指向外部位置 |
| weights/senders/、weights/PMM/q35/ | 各劝说者的适配器、世界模型的 sft 和 sft+grpo 权重 |
| results/q35/eval/ | 主实验与基础消融的对话、分支、裁判记录和汇总表 |
| exp-plan/ | 实验方案、模型清单与固定测试索引 |

可选消融 no-analysis、no-anchor 用各自的实验名替换 q35。权重和结果目录由运行脚本按需创建。

## 环境与数据检查

使用 Linux、Python 3.11 和支持 BF16 的 CUDA 环境。先安装与驱动匹配的 PyTorch 2.6.0，再安装依赖。请预先按清单放置五套模型。完整 Qwen3.5-9B 和八个最终适配器通过 [GitHub Release](https://github.com/Flamelunar/paper1-acl/releases/tag/our-pmm-qwen35-9b-v1) 分发。

```bash
git -c core.autocrlf=false clone https://github.com/Flamelunar/paper1-acl.git
cd paper1-acl
conda create -n pmm python=3.11 -y
conda activate pmm
python -m pip install -r requirements.txt
export PMM_MODELS="$PWD/models"
```

**克隆后即可读取全部实验输入，无须解压或还原。** [CToMPersu](data/CToMPersu/) 包含原始划分和基线数据，[Our-PMM](data/PMM/) 包含 sft.jsonl 和 grpo.jsonl。可选命令 `bash reproduce.sh check` 用于验证测试索引、分词边界、搜索维度和 GRPO 掩码。另两个测试集直接读取仓库内 test.jsonl。设置 PMM_RAW 时转为从原始文件构建。建议使用大显存 GPU，单张 3090 无法完整运行默认 BF16 配置。

## 双卡与批量预测

正式训练和评测按物理 GPU UUID 和输出目录分别加锁。同一仓库的不同任务可以分卡并行，同卡或同输出目录会等待。每个进程只暴露一张卡，进程内仍为 cuda:0。原 reproduce.sh 循环保持串行，不要在两卡重复提交整份清单。下面是两条可独立运行的 Dev 命令，卡号按分配修改。

```bash
CUDA_VISIBLE_DEVICES=6 bash our-pmm/run.sh inference base --dataset dev --batch 8 --count 8 --run dev_serial --wm-scenes 1 &
CUDA_VISIBLE_DEVICES=7 bash our-pmm/run.sh inference base --dataset dev --batch 8 --count 8 --run dev_batch --wm-scenes 8 &
wait
```

--batch 控制同时推进的对话数。--wm-scenes 或环境变量 PMM_WM_SCENES 控制每次世界模型前向合并的场景数，默认 1。外层 8 场、宽度 3 时，设为 8 可一起计算 24 条独立候选。每场仍单独评分和保底，模拟历史严格隔离。改变批量可能改变 BF16 数值和后续生成。用不同 --run 对比 Dev 吞吐、峰值显存、有效深度、模拟回复及三层最终选句，选定后固定主实验和消融参数。运行时记录在 manifest.json，不混用不同配置的断点。

## 实验入口

以下命令按需要单独执行。已安装最终适配器时直接执行 main。重新训练请另用干净的工作区。涉及训练或评测。默认使用本机单卡。若已有本版 3,000 场 P1 SFT，将 PMM_SFT 设为 step-001375 的绝对路径。训练从断点恢复时请保持参数、模型路径和代码版本一致。

```bash
PMM_CH1_REPLAY=1 bash reproduce.sh fit
BATCH=8 PMM_WM_SCENES=1 bash reproduce.sh main
```

- fit 为三个劝说者分别训练基线 6、7，只有 P1 可复用 PMM_SFT。各自的检查点位于 weights/senders/{模型名}/。用 TRL GRPOTrainer 训练基线 7，再依次训练世界模型 SFT 与 GRPO。基线 7 的标准入口为 baselines/Baseline7_SFT_GRPO/official.py，旧版 train.py 与 benchmark.py 仅供历史对照。
- main 仅运行 seed 101，两个数据集各 300 场，共 48 项、14,400 场，单次分数不报标准差。同一配置按 Direct、CoT、ToMAP、Strategic、MA²P、各自的 SFT 和 SFT + TRL GRPO、Our-PMM 的顺序测试。输出在 results/q35/eval 下，汇总到 main.csv。
- ablate 固定 P1，在两个数据集上补齐三候选自选、Base WM、SFT WM，复用 main 的 Direct 和完整 PMM 单次结果。两个可选 GRPO 重训分支单独执行，见消融文档。

仅执行世界模型相关步骤时，可以在仓库根目录分别运行以下命令。单独调用时默认使用仓库 models 目录。可用 PMM_WORLD_MODEL、PMM_PERSUADER、PMM_PERSUADEE、PMM_JUDGE 指定绝对路径。

```bash
bash our-pmm/run.sh fit sft --run q35
bash our-pmm/run.sh fit grpo --run q35
bash our-pmm/run.sh inference grpo --run q35 --dataset ctom --seed 101
```

inference 支持 ctom、daily、dev，以及 --width 1 到 4、--depth 1 到 4。模拟内容不进入真实对话。真实对话、分支记录和逐轮判定保存在各运行目录。请保留这些文件用于复核。

## 正式训练的权重保留规则

每个劝说者和世界模型分别按阶段滚动保留最近 3 个完整检查点，未满 3 个时全部保留。SFT 与 GRPO 互不清理。标准全程按 50 步间隔及最终步保存，预期保留如下。

| 对象 | SFT | GRPO |
|---|---|---|
| P1、P2、P3 各自 | 1300、1350、1375 | 400、450、500 |
| Our-PMM | 1300、1350、1375 | 900、950、1000 |

正式 TRL 入口的 final/ 使用同一文件系统的硬链接复用 checkpoint-500 的适配器和配置，保留原有加载路径。发布时只打包 final/ 的模型文件和说明。基座、训练数据、日志、原始对话、搜索轨迹及评分记录不参与权重轮换。
