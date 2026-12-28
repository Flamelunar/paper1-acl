# Experiment data

Read [CToMPersu](CToMPersu/) and [Our-PMM training data](PMM/) directly after cloning. Both transfer sets are also ready to use. Each transfer JSONL row contains a fixed case ID and the public scenario fields. See [test-index.csv](../exp-plan/test-index.csv) for source positions and cluster keys. Use only the Train split of CToMPersu for fitting.

| Directory | Evaluation data | Source and changes |
|---|---|---|
| CToMPersu | 300 scenarios | [Frozen selection](CToMPersu/test.jsonl) from 525 Eval rows. [Sender SFT indices](CToMPersu/sft3000.json) point to the original training dialogues. |
| DailyPersuasion | 300 scenarios | [Jin et al., ACL 2024](https://aclanthology.org/2024.acl-long.92/) · [source](https://github.com/PersuGPT/PersuGPT.github.io/tree/af0373c51c977ac7b3b767e6d7d52e506f1cf2f3). Derived DP-300 subset after overlap filtering. Flattened domains, omitted original conversations, strategies and outcomes. See the included license. |
| INSPIRED | 99 test cases, 82 video IDs | [Hayati et al., EMNLP 2020](https://aclanthology.org/2020.emnlp-main.654/) · [source](https://github.com/sweetpeach/Inspired/tree/782d7c1845d11f75d2542809c7f2a51b63ef0304/data). Movie-trailer adaptation from the test mapping and movie cards. No human utterances, survey data or original outcomes. |

These are the complete evaluation inputs for this experiment. Original upstream train/dev corpora are not needed. The provenance and optional raw-data reconstruction procedure are in [the protocol](../exp-plan/01-主实验.md). Use the datasets under their respective source terms.
