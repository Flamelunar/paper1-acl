# Main comparison protocol

All methods use the same Qwen3.5-9B Persuader, merged Qwen3.5-9B Persuadee, three-turn interaction limit, prompts, decoding settings, 500 held-out scenarios, and Qwen3-14B judge. The active run evaluates repeat 0 once per configuration.

| Method | World-model initialization | Training | Planning |
|---|---|---|---|
| zero_shot | untouched backbone | none | one strategy, then fixed Persuader |
| sft | structured SFT checkpoint | structured SFT only | one strategy, then fixed Persuader |
| ma2p | untouched backbone | none | released MA2P perception + mental-state planning |
| grpo_only | untouched backbone | one standard GRPO epoch | one strategy, then fixed Persuader |
| sft_grpo | structured SFT checkpoint | one standard GRPO epoch | one strategy, then fixed Persuader |
| ours (PMM) | existing compact checkpoint | existing PMM training | one strategy, then fixed Persuader |

train_standard_grpo.py combines a valid structured-strategy JSON bonus with
token-level F1 between the generated and reference strategy plus a stage-match
bonus. This is a generic task-matching reward shared by both GRPO controls; it
does not use PMM-specific rewards or progressive compression. The completion
budget remains fixed at 512 tokens throughout training. Only the existing PMM
checkpoint retains progressive compression.
Both GRPO controls use temperature 1.0 and top-p 0.92 during training, with
eight generations and the same fixed 512-token budget.
All trained weights under `runs/main_v1` are preserved; generated result
directories are disposable.

## Audited test protocol (v3)

The task goal remains a shared public input to every World Model and the fixed
Persuader. A zero-shot World Model means an untouched instruction checkpoint;
it does not mean withholding the assigned persuasion goal. Held-out `dialog`
answers, `golden` fields and private persona information never enter generation
prompts. Every final request prompt is recorded in the request ledger.

MA2P is a simplified inference adaptation: the untouched World Model infers
preventive/generative state and selects a meta-strategy from the same static
catalog, then emits ONE concrete strategy. Only that strategy is sent to the
common Persuader prompt. Original KB success-count statistics lack split
provenance and are therefore not used for selection or treated as factual
sources. There is no test-time KB updating, adapter loading or default strategy
on parse failure.

All six methods use the same factual-source audit before delivery. The fixed
Qwen3-14B online judge checks the selected strategy and proposed utterance;
source quotations and absent numeric sources are checked in Python. Only the
background and observed Persuadee statements are admissible sources (the latter
support personal preferences/concerns, not external statistics). No retrieval
is configured. Unsupported outputs trigger at most the configured retry limit
of replanning; persistent errors remain recorded failures, never default
strategies or success evidence. This adds a shared verification module and
shared verification cost to all six methods. Model-based factual classification
can still make errors; this gate does not guarantee factual correctness.

Plain or JSON utterances are cut at the first new role/chat boundary before
being delivered, stored in live history or judged. Wrong-role or empty current
utterances, malformed JSON, empty/None fields and partial-JSON recovery fail
validation and are explicitly logged. Bounded parsing retries have no favorable
fallback.

Success is judged separately against every original criterion, using exact
latest-Persuadee evidence, with no unresolved material conditions. A test drive
cannot satisfy buying, and consideration cannot satisfy enrolling. If the goal
itself is consideration, that exact goal is preserved. A later withdrawal
invalidates an earlier acceptance in offline final success.

Relative persuasive quality uses anonymous A/B and B/A comparisons. Each order
contributes 1 for a generated win, 0.5 for a tie, and 0 for a loss; average the two
credits. This fixes the earlier all-ties-as-zero bug. Report both any swap
conflict and strict winner reversal, plus unambiguous wins, separately from
strict final-goal success. The main table keeps its requested six judge metrics
and final Persuader reply-token column. Supplementary outputs are
`comparison_position_bias.csv` and `method_compute_costs.csv`; the latter counts
all calls, tokens, latency and retries by role, including rejected outputs and
MA2P's additional planning call. The reply-token column counts delivered
Persuader completions only.

Formal runs require the same source SHA-256, exact 500 IDs and empty initial
histories. Cached rows must match method/backbone/seed/protocol; offline replay
checks identity and generation fingerprints. The v3 prompt/code/schema locks
prevent mixing old and repaired outputs. All training weights and training
artifacts are retained; these changes alter generation/evaluation only.
