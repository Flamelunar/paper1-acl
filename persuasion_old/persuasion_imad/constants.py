from __future__ import annotations

STRATEGY_TAG = "<|StrategyPlan|>"
END_TAG = "<|endofstrategy|>"
SPECIAL_TAGS = (STRATEGY_TAG, END_TAG)
SCHEMA_VERSION = "psychological_strategy_plan_v2"

TOP_LEVEL_KEYS = ("stage", "analysis", "strategy")
ANALYSIS_KEYS = (
    "barrier_type",
    "inferred_belief",
    "underlying_desire",
    "core_concern",
    "current_need",
    "readiness",
    "strategy_focus",
)
STRATEGY_KEYS = (
    "objective",
    "approach",
    "key_point",
    "next_step",
    "success_signal",
    "avoid",
)

PLAN_SCHEMA = (
    '{"stage":"...","analysis":{"barrier_type":"...","inferred_belief":"...",'
    '"underlying_desire":"...","core_concern":"...","current_need":"...",'
    '"readiness":"...","strategy_focus":"..."},"strategy":{"objective":"...",'
    '"approach":"...","key_point":"...","next_step":"...","success_signal":"...","avoid":"..."}}'
)

OUTPUT_INSTRUCTION = f"""Your job is to infer the persuadee's latent state and output a compact strategy plan only.
Do not write the next persuasive reply.
Wrap the output between {STRATEGY_TAG} and {END_TAG}.
Use valid JSON with this schema:
{PLAN_SCHEMA}
Set `stage` to exactly one of: `attention`, `comprehension`, or `acceptance`.
`opening` and `response` describe the turn type and must never be used as the stage value.
In analysis, infer the persuadee's current belief, underlying desire, core concern, and immediate psychological need from the latest dialogue state.
Do not copy long dialogue turns verbatim; summarize only the decision-relevant signal. Keep every value concise, specific, and grounded in the context.
In strategy, recommend actionable next-turn guidance for a separate persuader model."""

LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
