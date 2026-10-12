# Current main-experiment baseline audit

Scope: `AAAIpersuasion-codedata` and the active 3-backbone × 6-method experiment,
using `data/eval/CToMPersu_top5_balanced_500.json`. This audit does not modify the
separate `ljj-2-paper` experiment or any training weights.

| Concern | Finding in the current code | Repair |
|---|---|---|
| Zero-shot leakage | Public task goal intentionally present; held-out reference not read by prompt builders. Future corpus dialogue was already excluded from live history. | Remove offline answers/arbitrary row fields before generation, retain full final prompts, test all six methods with reference/private canaries. Keep the exact public goal. |
| Weak success | Existing prompt already demanded exact-goal success, but schema had only a boolean and an evidence quote, and offline success used any earlier acceptance. | Criterion-by-criterion evidence and unresolved conditions; latest-utterance evidence; explicit trial-vs-purchase examples; offline final stance governs success after withdrawal. |
| Role contamination | Plain normalization missed inline boundaries and JSON values checked only two role names. | Shared English/Chinese/chat-token truncation for both roles and both formats; log accepted text and truncation; reject polluted records during offline replay. |
| Invented facts | Common prompt prohibited fabrication, but MA2P planning templates lacked constraints and there was no evidence check. | Shared factual audit of strategy + utterance for all six methods, quoted-source validation, numeric guard, bounded logged replanning, no delivery of rejected output. |
| Silent MA2P parsing | Permissive partial-object recovery, empty perception strings, malformed released JSON examples and multiple strategies. | Complete strict JSON, unique keys, exact types/fields/nonempty values, one final strategy, explicit perception every turn. Raw backbone chooses a meta-strategy from the common static catalog; unprovenanced KB outcome counts are unused. |
| A/B bias | Already used two orders, but disclosed provenance using G/R labels, omitted conflict reporting and scored two ties as zero. | Anonymous identical candidate labels, correct per-order tie credit and symmetric average, report order conflict/reversal and unambiguous wins. |
| Source consistency | Generation checked 500/count/hash, but cache and replay identities were less strict and optional initial histories could be accepted. | Exact source/ID/protocol checks, empty formal histories, no mixed cache/replay rows. |
| Call budgets | Request ledger already recorded calls/tokens by role; main aggregation exposed only Persuader reply tokens. | Supplementary per-role compute-cost table including structural and factual retries, rejected completions, latency and missing-usage markers. |

These repairs apply symmetrically to PMM and all baselines. They do not promise
any method's rank. Factual classification and success interpretation remain
judge-dependent; regression tests verify pipeline contracts rather than actual
LLM judgment accuracy. Real 500-dialogue results and evaluator metrics must still
be produced by the formal experiment.

The CPU-only source audit can be repeated with:

```bash
python scripts/audit_baseline_source.py --source data/eval/CToMPersu_top5_balanced_500.json --output /path/to/protocol_audit
```

`tests/test_baseline_audit.py` exercises actual request prompts for all six
methods, mixed-role replies, unsupported facts, malformed MA2P JSON, every A/B
winner combination, final withdrawal, cache mismatch, call costs, and a complete
mock generation → resume → offline replay. It does not load model weights or
produce experimental results.

## Validation

The complete remote test suite passed: **67 tests**, including 18 new baseline
regression tests. The runtime environment is
`/app/hzj/anaconda3/envs/ljj/bin/python` (Python 3.11.15). No full model inference
or experimental training was started by these checks.

The real source audit confirmed **500 unique scenarios**, **500 available
reference answers**, **zero preloaded histories**, and **zero complete-reference
substring overlaps in the initial WM prompts** (checked for references at least
40 characters long). Four empty reference utterance slots are logged and omitted
without dropping any scenario. This substring check is a limited source audit;
the canary regression tests additionally inspect every actual generation-role
request for all six methods.

Source SHA-256:
`d53e69dee20a762e34cdd5a40007f52fcc4eb544d87474dfc75271ede53df1db`.
Ordered scenario-ID SHA-256:
`811c768833a1951ccde2a1c801d5efbc0c6e8e044d0d8e03e55aaa4d6a99aadf`.

Remote audit artifacts:
`/app/hzj/liujianjian/ljj-1-paper/AAAI_main_results_strategy_v2/protocol_audit_v3/`.
