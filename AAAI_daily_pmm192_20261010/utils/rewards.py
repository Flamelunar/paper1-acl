"""Paper-faithful PMM rewards (Eq. 3--9), implemented without a judge API."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

from .schema import ANALYSIS_KEYS, END_TAG, STRATEGY_KEYS, STRATEGY_TAG, parse_tagged_plan, validate_plan

WORD_RE = re.compile(r"[\w]+(?:[-'][\w]+)?", re.UNICODE)
STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on", "or", "that", "the", "their", "to", "with"}


@dataclass(frozen=True)
class Cycle:
    index: int
    analysis_budget: int
    format_weight: float


def cycle_for_step(step: int, max_steps: int) -> Cycle:
    """Three equal progressive-compression cycles: 512 -> 256 -> 0."""
    if max_steps < 3:
        raise ValueError("max_steps must be at least 3")
    boundary_1, boundary_2 = max_steps // 3, 2 * max_steps // 3
    if step < boundary_1:
        return Cycle(1, 512, 1.0)
    if step < boundary_2:
        return Cycle(2, 256, 0.5)
    return Cycle(3, 0, 0.1)


def words(value: Any) -> list[str]:
    return [token.lower() for token in WORD_RE.findall(str(value or "")) if token.lower() not in STOPWORDS]


def token_f1(prediction: Any, reference: Any) -> float:
    pred, ref = Counter(words(prediction)), Counter(words(reference))
    if not pred or not ref:
        return 0.0
    overlap = sum((pred & ref).values())
    p, r = overlap / sum(pred.values()), overlap / sum(ref.values())
    return 2 * p * r / (p + r) if p + r else 0.0


def sequence_similarity(prediction: Any, reference: Any) -> float:
    pred, ref = " ".join(words(prediction)), " ".join(words(reference))
    return SequenceMatcher(None, pred, ref, autojunk=False).ratio() if pred and ref else 0.0


def field_similarity(prediction: Any, reference: Any, lambda_f1: float = 0.75) -> float:
    """Eq. 6: lexical F1 plus deterministic sequence similarity."""
    return lambda_f1 * token_f1(prediction, reference) + (1 - lambda_f1) * sequence_similarity(prediction, reference)


def _decoded(text: str, analysis_budget: int) -> dict[str, Any] | None:
    return parse_tagged_plan(text, analysis_budget=analysis_budget)


def format_reward(text: str, *, analysis_budget: int) -> float:
    """Eq. 4 full credit or fixed-denominator partial structural credit."""
    exact = _decoded(text, analysis_budget)
    if exact is not None:
        return 1.0

    start_once = text.count(STRATEGY_TAG) == 1
    end_once = text.count(END_TAG) == 1
    ordered = bool(start_once and end_once and text.index(STRATEGY_TAG) < text.index(END_TAG))
    plan: Any = None
    try:
        body = text.split(STRATEGY_TAG, 1)[1].split(END_TAG, 1)[0].strip() if ordered else ""
        plan = json.loads(body)
    except (IndexError, json.JSONDecodeError):
        plan = None

    is_object = isinstance(plan, dict)
    stage = plan.get("stage") if is_object else None
    strategy = plan.get("strategy") if is_object else None
    checks = [
        start_once,
        end_once,
        ordered,
        is_object,
        isinstance(stage, (str, int)) and bool(str(stage).strip()),
        isinstance(strategy, dict),
        isinstance(strategy, dict) and bool(str(strategy.get("key direction", "")).strip()),
        isinstance(strategy, dict) and bool(str(strategy.get("recommended_action", "")).strip()),
    ]
    if analysis_budget == 0:
        checks.append(is_object and "analysis" not in plan)
    else:
        analysis = plan.get("analysis") if is_object else None
        checks.extend([
            isinstance(analysis, dict),
            isinstance(analysis, dict) and bool(str(analysis.get("belief", "")).strip()),
            isinstance(analysis, dict) and bool(str(analysis.get("desire", "")).strip()),
            isinstance(analysis, dict) and bool(str(analysis.get("anticipated_reaction", "")).strip()),
        ])
    return 0.9 * sum(checks) / len(checks)


def analysis_length(plan: dict[str, Any], tokenizer: Any | None = None) -> int:
    analysis = plan.get("analysis")
    if not isinstance(analysis, dict):
        return 0
    text = json.dumps(analysis, ensure_ascii=False, separators=(",", ":"))
    return len(tokenizer.encode(text, add_special_tokens=False)) if tokenizer is not None else len(words(text))


def length_reward(text: str, *, analysis_budget: int, tokenizer: Any | None = None) -> float:
    """Eq. 5: constrain only parsed analysis, never the strategy length."""
    plan = _decoded(text, analysis_budget)
    if plan is None:
        return 0.0
    length = analysis_length(plan, tokenizer)
    return float(length == 0) if analysis_budget == 0 else float(0 < length <= analysis_budget)


def _component(plan: dict[str, Any], reference: dict[str, Any], keys: tuple[str, ...], section: str) -> float:
    values = [field_similarity(plan.get(section, {}).get(key, ""), reference.get(section, {}).get(key, "")) for key in keys]
    return sum(values) / len(values)


def pmm_reward(plan: dict[str, Any], reference: dict[str, Any], goal: str, *, analysis_budget: int) -> float:
    """Eq. 7--9 with equal field/component weights, all in [0, 1]."""
    strategy_score = _component(plan, reference, STRATEGY_KEYS, "strategy")
    goal_score = field_similarity(" ".join(str(plan["strategy"].get(k, "")) for k in STRATEGY_KEYS), goal)
    # Constraint compliance uses all required fields for the active cycle.
    constraints = float(validate_plan(plan, analysis_budget=analysis_budget))
    if analysis_budget == 0:
        return (strategy_score + goal_score + constraints) / 3
    analysis_score = _component(plan, reference, ANALYSIS_KEYS, "analysis")
    return (analysis_score + strategy_score + goal_score + constraints) / 4


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    format: float
    length: float
    pmm: float
    analysis_tokens: int
    cycle: int


def score_completion(text: str, item: dict[str, Any], *, cycle: Cycle, tokenizer: Any | None = None, pmm_weight: float = 1.0) -> RewardBreakdown:
    """Eq. 3, with w_len=1 and fixed w_pmm across all cycles."""
    fmt = format_reward(text, analysis_budget=cycle.analysis_budget)
    length = length_reward(text, analysis_budget=cycle.analysis_budget, tokenizer=tokenizer)
    plan = _decoded(text, cycle.analysis_budget)
    reference = item.get("reference_plan")
    if isinstance(reference, str):
        reference = json.loads(reference)
    pmm = pmm_reward(plan, reference, str(item.get("goal_text") or item.get("goal") or ""), analysis_budget=cycle.analysis_budget) if isinstance(plan, dict) and isinstance(reference, dict) else 0.0
    return RewardBreakdown(cycle.format_weight * fmt + length + pmm_weight * pmm, fmt, length, pmm,
                           analysis_length(plan, tokenizer) if plan else 0, cycle.index)


def mean_breakdown(rows: list[RewardBreakdown]) -> dict[str, float]:
    if not rows:
        return {}
    data = [asdict(row) for row in rows]
    return {key: sum(float(row[key]) for row in data) / len(data) for key in data[0]}
