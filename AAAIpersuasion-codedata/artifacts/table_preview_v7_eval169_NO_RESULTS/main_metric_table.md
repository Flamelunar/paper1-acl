# Main persuasion metrics

| Backbone | Method | Qwen3-14B success % | Qwen3-14B win-Full vs. reference % | Qwen3-14B avg success round | GPT6-Luna success % | GPT6-Luna win-Full vs. reference % | GPT6-Luna avg success round | Persuader tokens / dialogue |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | Zero-shot | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Qwen2.5-7B | MA2P | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Qwen2.5-7B | SFT | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Qwen2.5-7B | GRPO-only | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Qwen2.5-7B | SFT + GRPO | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Qwen2.5-7B | PMM (Ours) | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Llama-3.1-8B | Zero-shot | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Llama-3.1-8B | MA2P | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Llama-3.1-8B | SFT | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Llama-3.1-8B | GRPO-only | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Llama-3.1-8B | SFT + GRPO | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Llama-3.1-8B | PMM (Ours) | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Gemma-2-9B (base) | Zero-shot | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Gemma-2-9B (base) | MA2P | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Gemma-2-9B (base) | SFT | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Gemma-2-9B (base) | GRPO-only | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Gemma-2-9B (base) | SFT + GRPO | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |
| Gemma-2-9B (base) | PMM (Ours) | -- | -- | -- | -- (deferred) | -- (deferred) | -- (deferred) | -- |

Success is the strict success rate. Win vs. reference is the mean two-order comparison credit; each ordering gives 1 for a win, 0.5 for a tie, and 0 for a loss; the two credits are averaged. Swap-conflict rates are reported in comparison_position_bias.csv.
Average success round is computed over successful dialogues only. Persuader tokens/dialogue sums output tokens for all Persuader replies in one complete dialogue.
GPT6-Luna columns are intentionally deferred and were not called.
