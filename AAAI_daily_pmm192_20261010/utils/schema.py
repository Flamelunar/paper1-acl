"""The paper-facing StrategyPlan schema and strict serialization helpers."""

from __future__ import annotations

import json
from typing import Any

STRATEGY_TAG = "<|StrategyPlan|>"
END_TAG = "<|endofstrategy|>"
SPECIAL_TAGS = (STRATEGY_TAG, END_TAG)
ANALYSIS_KEYS = ("belief", "desire", "anticipated_reaction")
STRATEGY_KEYS = ("key direction", "recommended_action")


def required_keys(analysis_budget: int) -> tuple[str, ...]:
    return ("stage", "analysis", "strategy") if analysis_budget > 0 else ("stage", "strategy")


def validate_plan(plan: Any, *, analysis_budget: int) -> bool:
    """Validate the exact schema required at one compression cycle."""
    if not isinstance(plan, dict) or any(key not in plan for key in required_keys(analysis_budget)):
        return False
    if not isinstance(plan.get("stage"), (str, int)) or not str(plan["stage"]).strip():
        return False
    strategy = plan.get("strategy")
    if not isinstance(strategy, dict) or any(not str(strategy.get(key, "")).strip() for key in STRATEGY_KEYS):
        return False
    if analysis_budget == 0:
        return "analysis" not in plan
    analysis = plan.get("analysis")
    return isinstance(analysis, dict) and all(str(analysis.get(key, "")).strip() for key in ANALYSIS_KEYS)


def parse_tagged_plan(text: str, *, analysis_budget: int) -> dict[str, Any] | None:
    """Parse exactly one ordered pair of tags and a cycle-valid JSON object."""
    if text.count(STRATEGY_TAG) != 1 or text.count(END_TAG) != 1:
        return None
    if text.index(STRATEGY_TAG) > text.index(END_TAG):
        return None
    body = text.split(STRATEGY_TAG, 1)[1].split(END_TAG, 1)[0].strip()
    try:
        plan = json.loads(body)
    except json.JSONDecodeError:
        return None
    return plan if validate_plan(plan, analysis_budget=analysis_budget) else None


def serialize_plan(plan: dict[str, Any]) -> str:
    return f"{STRATEGY_TAG}\n{json.dumps(plan, ensure_ascii=False, separators=(',', ':'))}\n{END_TAG}"
