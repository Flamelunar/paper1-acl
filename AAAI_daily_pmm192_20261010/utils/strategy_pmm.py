"""PMM rewards for the structured-strategy World-Model interface."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

from evaluation.metrics import extract_json
from utils.rewards import Cycle, cycle_for_step, pmm_reward

ANALYSIS_KEYS = ("belief", "desire", "concern")
STRATEGY_KEYS = ("key direction", "recommended_action")


@dataclass(frozen=True)
class StrategyReward:
    total: float
    format: float
    length: float
    pmm: float
    analysis_tokens: int
    cycle: int


def parse_strategy_plan(raw: str, analysis_budget: int) -> dict[str, Any] | None:
    value = extract_json(str(raw))
    required = {"analysis", "stage", "strategy"} if analysis_budget else {"stage", "strategy"}
    if value is None or set(value) != required:
        return None
    stage = value["stage"]
    if type(stage) is not int or not 1 <= stage <= 3:
        return None
    strategy = value["strategy"]
    if (not isinstance(strategy, dict) or set(strategy) != set(STRATEGY_KEYS)
            or not all(isinstance(strategy[key], str) and strategy[key].strip() for key in STRATEGY_KEYS)):
        return None
    plan = {"stage": stage,
            "strategy": {key: strategy[key].strip() for key in STRATEGY_KEYS}}
    if analysis_budget:
        analysis = value["analysis"]
        if (not isinstance(analysis, dict) or set(analysis) != set(ANALYSIS_KEYS)
                or not all(isinstance(analysis[key], str) and analysis[key].strip() for key in ANALYSIS_KEYS)):
            return None
        plan["analysis"] = {key: analysis[key].strip() for key in ANALYSIS_KEYS}
    return plan


def _pmm_schema(plan: dict[str, Any]) -> dict[str, Any]:
    converted = {"stage": plan["stage"], "strategy": plan["strategy"]}
    if "analysis" in plan:
        converted["analysis"] = {
            "belief": plan["analysis"]["belief"],
            "desire": plan["analysis"]["desire"],
            "anticipated_reaction": plan["analysis"]["concern"],
        }
    return converted


def _reference_plan(value: Any) -> dict[str, Any] | None:
    raw = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return parse_strategy_plan(raw, 512)


def _analysis_token_count(plan: dict[str, Any], tokenizer: Any | None) -> int:
    if "analysis" not in plan:
        return 0
    text = json.dumps(plan["analysis"], ensure_ascii=False, separators=(",", ":"))
    return len(tokenizer.encode(text, add_special_tokens=False)) if tokenizer is not None else len(text.split())


def score_strategy_completion(text: str, item: dict[str, Any], *, cycle: Cycle,
                              tokenizer: Any | None = None) -> StrategyReward:
    plan = parse_strategy_plan(text, cycle.analysis_budget)
    reference = _reference_plan(item.get("reference_completion"))
    fmt = float(plan is not None)
    analysis_tokens = _analysis_token_count(plan, tokenizer) if plan else 0
    if plan is None:
        length, pmm = 0.0, 0.0
    else:
        length = float(analysis_tokens == 0) if cycle.analysis_budget == 0 else float(
            0 < analysis_tokens <= cycle.analysis_budget)
        pmm = (pmm_reward(_pmm_schema(plan), _pmm_schema(reference),
                          str(item.get("goal_text") or item.get("goal") or ""),
                          analysis_budget=cycle.analysis_budget)
               if reference is not None else 0.0)
    total = cycle.format_weight * fmt + length + pmm
    return StrategyReward(total, fmt, length, pmm, analysis_tokens, cycle.index)


def mean_strategy_rewards(rows: list[StrategyReward]) -> dict[str, float]:
    if not rows:
        return {}
    values = [asdict(row) for row in rows]
    return {key: sum(float(row[key]) for row in values) / len(values)
            for key in values[0]}


__all__ = ["Cycle", "cycle_for_step", "StrategyReward", "parse_strategy_plan",
           "score_strategy_completion", "mean_strategy_rewards"]
