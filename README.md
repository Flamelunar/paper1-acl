# paper1-www

从 `ljj-1-paper` 整理的代码与最终训练权重快照（2026-10-12）。

## 当前版本

- **最新代码**：`AAAI_daily_pmm192_20261010/`，DailyPersuasion 回复预测世界模型与 192 场景评估。
- **最新 PMM**：`pmm_epoch3_zero`（512→256→0）和 `pmm_epoch3_128`（512→256→128）；两套均完成 3 epoch、3,000 steps、24,000 completions。
- **对应 baselines**：SFT、GRPO-only、SFT+GRPO，保留原 1-epoch PMM 作为已有评估的版本依赖。
- **其他独立实现与权重**：`AAAIpersuasion-codedata/` 的 CToMPersu、三种 backbone 的 strategy v4、`latent_agents/` 和 `persuasion_old/`；额外包含已完成的 LatentRATT、dialogue-SFT、ISR-SFT、SimDPO adapters，以及共同 Persuadee adapter。

最新两套 PMM 已训练完成；当前主表记录的是此前 `pmm` checkpoint 的评估，不能作为新权重的成绩。部分 baseline 评估在快照时仍运行。DeepSeek LatentRATT 缺少完成的 RL adapter，不列为完成模型。

## 下载权重和数据

权重实际存放在本仓库的 [Release](https://github.com/Flamelunar/paper1-www/releases/tag/weights-20261012)。每套 final adapter 独立打包；代码目录保留配置、训练记录和依赖说明。基础模型和重复 merged 模型不重复上传，需按完整 LoRA 链合并。校验及来源见 `metadata/weights.json`。

```bash
gh auth login
git clone https://github.com/Flamelunar/paper1-www.git
cd paper1-www
python3 tools/download_assets.py
```

下载工具需要 Python ≥3.12 和 GitHub CLI，核对压缩包 SHA-256、每个恢复文件的 SHA-256，并恢复原相对路径。仓库为私有，需要登录有访问权限的账号。

LatentRATT 的自定义 `attention.pt` 与 final adapter 一并发布；选择任一 LatentRATT adapter 时下载工具同时恢复对应的 attention 权重。不能只加载普通 LoRA 来替代完整方法。

只下载最新两套 PMM 及其共同依赖和 baselines：

```bash
python3 tools/download_assets.py --only daily-warm-start daily-sft daily-grpo_only daily-sft_grpo daily-pmm_epoch3_zero daily-pmm_epoch3_128 shared-persuadee
```

Daily 数据直接保留在 `AAAI_daily_pmm192_20261010/data/`。旧协议数据以 `legacy-datasets.tar.gz` 发布，默认全量下载时自动恢复。`--only` 不会自动补齐未指定的依赖。

## 恢复最新 Daily 权重

基础模型为官方 `Qwen2.5-7B-Instruct`，训练权重使用 BF16。完整链为：

```text
Qwen2.5-7B-Instruct → paper2 warm-start adapter → Daily SFT adapter
                                                        ├→ SFT+GRPO adapter
                                                        ├→ PMM 1-epoch adapter
                                                        ├→ PMM epoch3_zero adapter
                                                        └→ PMM epoch3_128 adapter
Qwen2.5-7B-Instruct → GRPO-only adapter
```

安装训练环境依赖参考 `AAAIpersuasion-codedata/pyproject.toml` 和 `metadata/runtime_versions.json`；原实验的硬件和路径仍保留在历史配置中。合并模型需要足够内存/GPU 和磁盘空间。

```bash
python3 tools/rebuild_daily.py --base-model /your/models/Qwen2.5-7B-Instruct --mode pmm_epoch3_zero --dry-run
python3 tools/rebuild_daily.py --base-model /your/models/Qwen2.5-7B-Instruct --mode pmm_epoch3_zero
```

先重建 `pmm_epoch3_zero` 会同时生成 warm-start 和 SFT。其他分支可直接使用原 `merge_adapter.py`，以已重建的 SFT 为 base：

```bash
cd AAAI_daily_pmm192_20261010
python3 merge_adapter.py --base-model models/sft --adapter training/pmm_epoch3_128 --output models/pmm_epoch3_128 --no-strategy-tokens
```

GRPO-only 的 base 为 untouched 官方 backbone。共同 Persuadee 的 base 见 `weights/shared_persuadee/adapter_config.json`；该模型需按其原始架构和训练代码加载，不能替换成 Daily 世界模型。

本地推理配置可生成而不改动原记录：

```bash
python3 tools/make_local_config.py --model-root /your/models --persuadee /your/merged-persuadee --pmm pmm_epoch3_zero
cd AAAI_daily_pmm192_20261010
python3 daily_generate.py --config experiment.local.json --actor qwen25 --method pmm
python3 daily_judge.py --config experiment.local.json --actor qwen25 --method pmm
```

原调度器及数据准备脚本包含服务器路径和 paper2 数据源；新机器做重新训练时需按实际路径调整。已准备的 Daily 数据可直接用于推理和训练，不必依赖整个 paper2 目录。

## 清理范围

上传副本已移除旧代码备份、历史重试目录、训练中间 checkpoints、optimizer 状态、build/cache 和重复 merged 模型。保留独立方法、初始化依赖、最终 adapter 和必要训练证据。远端原目录仍被正在运行的评估引用，本次未永久删除远端文件。具体清单见 `metadata/cleanup.json`。

历史文档、论文和审稿材料属于原项目记录，不应当作最新实验状态。没有为未完成训练或评估补造结果。

## 验证

最新 Daily 协议与 Judge 的 9 项测试通过，Python 语法编译通过。旧 `AAAIpersuasion-codedata` 源码的 60 项检查中，53 项通过，4 项失败、3 项报错；涉及导入、表格配置、协议预期和调度器断言，详情保留在 `metadata/legacy_tests.log`。本次整理没有改写这些科学实验代码，也没有重新训练模型。Release 包逐文件校验，上传后核对 GitHub 的 asset SHA-256。
