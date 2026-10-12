
### Reviewer 1
Official Reviewby Program Committee mTTt29 Aug 2026, 18:23 (modified: 25 Sept 2026, 05:59)Program Chairs, Area Chairs, Senior Program Committee, Program Committee mTTt, Authors, Program Committee SubmittedRevisions
Paper Summary:
The paper proposes PMM, a post-training framework for producing compact persuasion strategies from inferred persuadee states and anticipated reactions. It first learns structured analysis and strategy outputs through SFT, then uses GRPO while progressively reducing the analysis budget to zero. At inference, PMM outputs one strategy for a separate persuader model. Experiments on CToMPersu report improved simulated persuasion success across four backbones and substantially fewer world-model output tokens.

Strengths:
The paper addresses an important problem: adapting persuasion strategies to an evolving and partially observed user state.

Separating strategy planning from surface response generation gives the framework a clear and modular design.

PMM improves over all four corresponding untuned backbones, suggesting that the post-training pipeline has a real empirical effect.

The ablations and reaction-prediction analysis provide more evidence than end-to-end success alone.

Weaknesses:
The experiments do not isolate proactive mental modeling from strategy distillation. The GRPO reward mainly measures similarity to a GPT-generated reference and goal alignment; it does not evaluate candidate strategies through predicted or realized reactions. A strategy-only control using the same teacher data is therefore essential.

The efficiency comparison is not matched. PMM is forced to remove analysis, while comparison models may produce long reasoning traces, and only world-model output tokens are counted. A concise equal-budget baseline and end-to-end latency or compute would make the efficiency claim more convincing.

The evaluation relies on one Qwen persuader, one GPT-4o-mini persuadee, and one GPT-5-mini judge. No repeated rollouts, paired confidence intervals, or evaluator-sensitivity results are reported, so small differences such as 73% versus 72% are difficult to interpret.

Several reported details are inconsistent. Table 1 gives success rates of 54/64/71 for Zero-shot/LLaMA/PMM, whereas the five equally sized domain subsets in Appendix C average to 63/70/73. The main paper and supplement also appear to disagree on the reward calculation and output fields, which makes reproduction difficult.

Justification of Recommendation:
The paper presents a useful compression idea and consistent improvements over untuned backbones. However, the current evidence supports compact teacher-strategy imitation more directly than proactive mental modeling. The synthetic evaluation, unmatched efficiency comparison, and inconsistent protocol descriptions further weaken the conclusions. These issues affect the central claims rather than only presentation, so I do not find the paper ready for acceptance.

Specific Points of Feedback for Rebuttal:
Does any realized or simulated persuadee reaction enter the GRPO reward?

Was a strategy-only model trained on the same teacher labels without mental-state analysis?

Why do Table 1 and Appendix C report incompatible aggregate success rates?

Are repeated-rollout uncertainty estimates or human–judge agreement results available?

Rating: 3: Clear rejection
Confidence: 4: The reviewer is confident but not absolutely certain that the evaluation is correct

### Reviewer 2
Paper Summary:
This paper proposes PMM (Proactive Mental Modeling), whose core idea is to train a specialized world model to proactively model the persuadee’s mental state, anticipate possible reactions, and formulate the next-turn persuasion strategy in persuasive dialogues. By combining SFT, GRPO, and progressive analysis compression, PMM internalizes the complex planning process that originally required explicit reasoning, thereby maintaining or even improving persuasion effectiveness while substantially reducing the world model’s output tokens during inference.

Strengths:
Unifying “mental-state modeling–reaction prediction–strategy selection” in persuasive dialogue under the World Model framework provides a natural problem formulation with certain research value.

PMM is not simply an additional prompt, but combines trajectory data construction, SFT, GRPO, and progressive reasoning compression to form a relatively complete post-training pipeline.

Weaknesses:
The paper refers to PMM as a persuasion-specific world model, but in practice, the model mainly learns the mapping from the current dialogue to the persuadee’s mental state/anticipated reaction and then to a strategy, without explicitly modeling environmental state transitions. Therefore, the authors should further justify why this model should be considered a world model rather than simply a trained strategy planner or mental-state-aware policy.

The StrategyPlans for the 3,150 training dialogues are generated by GPT-5.6-terra, including the persuadee’s belief, desire, concern, anticipated reaction, and strategy. Therefore, a key question is whether PMM actually learns genuine mental-state modeling capabilities or merely learns the analysis and strategy patterns generated by GPT-5.6-terra. This issue is not sufficiently discussed in the paper.

The authors themselves point out that the persuadee’s true mental state is latent. Therefore, the belief, desire, and anticipated reaction in the training data are essentially model-inferred rather than ground-truth mental states. This introduces a potential circularity in the claim that PMM improves mental-state modeling: the model-generated mental states are used as supervision, and then metrics related to these same states are used to demonstrate improvements in the model’s mental-state modeling capability.

Justification of Recommendation:
see weaknesses

Specific Points of Feedback for Rebuttal:
see weaknesses

Rating: 6: Marginally above acceptance threshold
Confidence: 3: The reviewer is fairly confident that the evaluation is correct

上面是两份审稿意见，一个3分一个6分，AAAI第一阶段被reject了