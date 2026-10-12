# Controlled persuasion World Model comparison

This repository implements the revised six-method experiment: Zero-shot, SFT, MA2P,
GRPO-only, SFT + GRPO, and PMM (Ours). Every method uses the same fixed Qwen3.5-9B
Persuader, merged Qwen3.5-9B-persuadee, three-turn interaction protocol, decoding settings,
500 held-out scenarios, and offline Qwen3-14B judge. Each real turn produces one World Model
strategy which the fixed Persuader realizes; only that utterance is sent to the fixed
Persuadee.

The World Model backbones are Qwen2.5-7B-Instruct, Meta-Llama-3.1-8B-Instruct, and
Gemma-2-9B. `zero_shot` and `ma2p` load untouched backbones. `sft` loads the structured
SFT checkpoint. `grpo_only` starts from the untouched backbone, while `sft_grpo` starts from
structured SFT; both run one fixed-budget GRPO step with eight generations and the generic
transition-JSON format reward. Only `ours` uses the existing PMM progressive-compression
checkpoint. All weights under `runs/main_v1` are retained.

The 500 scenarios are in `data/eval/CToMPersu_top5_balanced_500.json`. Revision training
files and source hashes are in `data/revision/`. The optional GPT6-Luna judge is configured
through `JUDGE_API_BASE_URL` and `JUDGE_API_KEY`; it remains deferred until credentials are
provided, and its table cells are left as `--` rather than estimated.

Plan and validate without starting jobs:

```bash
/app/hzj/anaconda3/envs/ljj/bin/python -m unittest discover -s tests -v
/app/hzj/anaconda3/envs/ljj/bin/python run_main_experiment.py --phase preflight
```

The active remote run is supervised by `scripts/main_supervisor.py`. It writes generation,
judge, and table artifacts under `/app/hzj/liujianjian/ljj-1-paper/AAAI_main_results_qwen3_14b/`.
The compact table is `tables/main_metric_table.md` (also emitted as LaTeX, PNG, PDF, and
SVG), with strict success, generated-vs-reference persuasive win credit, average success
round, and Persuader tokens per complete dialogue. Missing results are never imputed and no
method is forced to win.
