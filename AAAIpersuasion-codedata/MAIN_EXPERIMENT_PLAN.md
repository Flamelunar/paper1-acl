# 主实验运行方案

本方案比较同一交互协议下的五个 World Model baseline 和 PMM。固定 Persuader 为
`/app/hzj/models/Qwen3.5-9B`，固定 Persuadee 为
`/app/hzj/liujianjian/Qwen3.5-9B-persuadee/merged`，固定最多 3 轮真实对话，固定
`data/eval/CToMPersu_top5_balanced_500.json` 的 500 个 scenario、prompt、temperature、
top-p 和各角色最大生成长度。每个 backbone 使用 rollout seed `0,1,2`，所以每个
method/backbone cell 有 1,500 个完整 episode。正式本地裁判是 Qwen3-14B；GPT6-Luna
配置在 `deferred_judges` 中，但当前没有 API 地址和密钥，因此不会调用或估算其结果。

| Method | World Model | SFT | GRPO | Mental-state planning | Progressive compression |
| --- | --- | :-: | :-: | :-: | :-: |
| Zero-shot | untouched instruction checkpoint | no | no | prompt only | no |
| SFT | `structured_merged` | yes | no | learned transition/strategy normalization | no |
| MA2P | untouched instruction checkpoint | no | no | explicit perception + state + strategy | no |
| GRPO-only | `grpo_only_merged` | no | one standard step | learned | no |
| SFT + GRPO | `sft_grpo_merged` | yes | one standard step | learned | no |
| PMM (Ours) | existing `compact_merged` | existing PMM training | existing PMM training | learned | yes, 512 -> 256 -> 0 |

Every real turn produces exactly one final strategy for the fixed Persuader. Only the chosen
utterance is sent to the fixed Persuadee. MA2P keeps its explicit perception/state prompts;
it does not load an adapter. GRPO-only initializes from the original backbone, while
SFT+GRPO initializes from that backbone's structured SFT checkpoint. Both controls use a
fixed 512-token completion budget, 8 generations, one optimization step, and the generic
`transition_json_format_only` reward. They do not call PMM semantic, goal, prediction,
length, or compression rewards. Existing PMM and baseline weights under `runs/main_v1` are
preserved.

The three backbones are:

```text
qwen25  = /app/hzj/models/Qwen2.5-7B-Instruct
llama31 = /app/hzj/models/Meta-Llama-3.1-8B-Instruct
gemma2  = /app/hzj/models/gemma-2-9b
```

The plan is emitted without executing jobs:

```bash
cd /app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata
/app/hzj/anaconda3/envs/ljj/bin/python -m unittest discover -s tests -v
/app/hzj/anaconda3/envs/ljj/bin/python run_main_experiment.py --phase preflight
```

Training is supervised by `scripts/train_supervisor.py` and reserved for physical GPU 4.
The completed revision has 3 structured SFT jobs, 3 GRPO-only jobs, and 3 SFT+GRPO jobs.
The main controller is `scripts/main_supervisor.py`; it freezes model manifests, runs a
small validation smoke check, generates all 54 generation cells, runs the Qwen3-14B replay
judge for each cell, and finally aggregates the result. A generation record stores only the
real dialogue as evaluation evidence; simulated World Model branches never enter the
environment or offline judge.

The requested compact table is written under
`/app/hzj/liujianjian/ljj-1-paper/AAAI_main_results_qwen3_14b/tables/`:

```text
main_metric_table.md/.tex/.png/.pdf/.svg
main_tables.json
metrics.json
aggregate_results.csv
```

The table has Qwen3-14B columns for strict success, generated-vs-reference persuasive win
credit, and average success round; the same three GPT6-Luna columns stay `--` until an
endpoint and key are supplied. The final column is the fixed Persuader's mean input plus
output token count per complete dialogue. Aggregation refuses to fill missing episodes and
never forces PMM to be the best method.

For GPT6-Luna after credentials are available, enable only the deferred judge in a fresh
plan, keep the generation JSONL unchanged, run `judge_dialogues.py` on every completed cell,
then rerun `aggregate_experiments.py`. Do not mix judges or regenerate dialogues.
