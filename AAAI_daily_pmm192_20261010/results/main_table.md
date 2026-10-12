DailyPersuasion fresh192 — Qwen2.5 world model

| Persuader | World model variant | Generated /192 | Evaluated /192 | Valid | Success ↑ % | Win@1 ↑ % | Win-Full ↑ % | Successful turns ↓ | Mean turns (fail=5) ↓ | Persuader tokens ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen25 | sft | 192 | 192 | 174 | 18.39 | 59.48 | 10.06 | 4.12 | 4.84 | 864.86 |
| qwen25 | grpo_only | 192 | 192 | 125 | 13.60 | 58.40 | 13.20 | 3.82 | 4.84 | 907.61 |
| qwen25 | sft_grpo | 0 | 0 | 0 | — | — | — | — | — | — |
| qwen25 | pmm | 192 | 192 | 188 | 18.62 | 59.57 | 9.84 | 3.97 | 4.81 | 867.83 |
| llama31 | sft | 192 | 192 | 180 | 11.67 | 43.33 | 6.81 | 3.86 | 4.87 | 907.89 |
| llama31 | grpo_only | 192 | 192 | 113 | 23.01 | 44.03 | 17.70 | 3.85 | 4.73 | 930.88 |
| llama31 | sft_grpo | 0 | 0 | 0 | — | — | — | — | — | — |
| llama31 | pmm | 192 | 192 | 192 | 11.46 | 37.37 | 7.29 | 3.86 | 4.87 | 912.22 |
| deepseek14 | sft | 192 | 192 | 151 | 13.91 | 80.63 | 22.85 | 4.24 | 4.89 | 1294.89 |
| deepseek14 | grpo_only | 192 | 96 | 54 | — | — | — | — | — | — |
| deepseek14 | sft_grpo | 0 | 0 | 0 | — | — | — | — | — | — |
| deepseek14 | pmm | 192 | 192 | 157 | 14.01 | 80.25 | 30.25 | 3.68 | 4.82 | 1286.87 |

Only fully processed192 cells receive scores. Parse failures excluded, valid denominators reported. Same B=3,K=1,D=1 planning for all variants.
SFT and SFT-initialized RL reuse the same paper2 Qwen warm start plus Daily reply adaptation; GRPO-only starts from untouched base.
Ordinary controls use JSON-format reward+KL only; PMM uses truthful observed-reply consistency and progressive analysis compression.
GPT-6-Luna is not evaluated in this run.
