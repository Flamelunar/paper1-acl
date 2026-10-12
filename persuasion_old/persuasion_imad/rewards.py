from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

from .constants import ANALYSIS_KEYS, END_TAG, STRATEGY_KEYS, STRATEGY_TAG
from .data import parse_tagged_plan

WORD_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)?")
CONTENT_FIELDS = (
    ("analysis", "inferred_belief", 0.10),
    ("analysis", "underlying_desire", 0.09),
    ("analysis", "core_concern", 0.14),
    ("analysis", "current_need", 0.11),
    ("analysis", "strategy_focus", 0.10),
    ("strategy", "objective", 0.07),
    ("strategy", "approach", 0.06),
    ("strategy", "key_point", 0.10),
    ("strategy", "next_step", 0.12),
    ("strategy", "success_signal", 0.07),
    ("strategy", "avoid", 0.04),
)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is", "it", "of", "on",
    "or", "that", "the", "their", "them", "they", "this", "to", "with", "without", "would", "should",
}


def normalize_words(value: Any) -> list[str]:
    return [word for word in WORD_RE.findall(str(value or "").lower()) if word not in STOPWORDS]


def token_f1(prediction: Any, reference: Any) -> float:
    pred = Counter(normalize_words(prediction))
    ref = Counter(normalize_words(reference))
    if not pred or not ref:
        return 0.0
    overlap = sum((pred & ref).values())
    precision = overlap / sum(pred.values())
    recall = overlap / sum(ref.values())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def text_similarity(prediction: Any, reference: Any) -> float:
    pred_text = " ".join(normalize_words(prediction))
    ref_text = " ".join(normalize_words(reference))
    if not pred_text or not ref_text:
        return 0.0
    # Character similarity gives paraphrases some credit while token F1 prevents generic fluent plans from scoring well.
    char_ratio = SequenceMatcher(None, pred_text, ref_text, autojunk=False).ratio()
    return 0.75 * token_f1(prediction, reference) + 0.25 * char_ratio


def semantic_plan_score(plan: dict[str, Any], reference: dict[str, Any]) -> float:
    total = 0.0
    for section, key, weight in CONTENT_FIELDS:
        total += weight * text_similarity(plan.get(section, {}).get(key), reference.get(section, {}).get(key))
    return total


def categorical_score(plan: dict[str, Any], reference: dict[str, Any]) -> float:
    pairs = (
        (plan.get("stage"), reference.get("stage")),
        (plan.get("analysis", {}).get("barrier_type"), reference.get("analysis", {}).get("barrier_type")),
        (plan.get("analysis", {}).get("readiness"), reference.get("analysis", {}).get("readiness")),
    )
    return sum(str(pred).strip().lower() == str(gold).strip().lower() for pred, gold in pairs) / len(pairs)


def keyword_recall(prediction: str, source: str, limit: int | None = 12) -> float:
    source_words = Counter(normalize_words(source))
    # Short goal statements normally contain no repeated content words.  Do not
    # treat their first N words as "keywords": all non-stopwords are part of
    # the requested outcome unless a caller explicitly asks for a cap.
    keywords = [word for word, _ in source_words.most_common(limit)] if limit is not None else list(source_words)
    if not keywords:
        return 0.0
    pred_words = set(normalize_words(prediction))
    return sum(word in pred_words for word in keywords) / len(keywords)


def grounding_score(plan: dict[str, Any], item: dict[str, Any]) -> float:
    analysis = plan.get("analysis", {})
    strategy = plan.get("strategy", {})
    goal = keyword_recall(
        f"{strategy.get('objective', '')} {strategy.get('key_point', '')} {strategy.get('next_step', '')}",
        str(item.get("goal_text", "")),
        limit=None,
    )
    state_source = f"{item.get('latest_persuadee_signal', '')} {item.get('resistance_text', '')}"
    state = keyword_recall(
        f"{analysis.get('inferred_belief', '')} {analysis.get('core_concern', '')} {analysis.get('current_need', '')}",
        state_source,
        14,
    )
    desire = keyword_recall(str(analysis.get("underlying_desire", "")), str(item.get("target_text", "")), 10)
    action_source = f"{item.get('target_text', '')} {item.get('resistance_text', '')}"
    action = keyword_recall(
        f"{strategy.get('key_point', '')} {strategy.get('next_step', '')}", action_source, 12
    )
    return 0.20 * goal + 0.35 * state + 0.15 * desire + 0.30 * action


def schema_score(plan: dict[str, Any]) -> float:
    analysis = plan.get("analysis", {})
    strategy = plan.get("strategy", {})
    present = sum(bool(analysis.get(key)) for key in ANALYSIS_KEYS) + sum(bool(strategy.get(key)) for key in STRATEGY_KEYS)
    return present / (len(ANALYSIS_KEYS) + len(STRATEGY_KEYS))


def extract_plan_relaxed(text: str) -> tuple[dict[str, Any] | None, float]:
    """Recover a plan even when TRL removes special tokens during decoding.

    The strict tagged representation is still given full format credit.  A
    JSON object embedded in otherwise noisy output remains usable for content
    rewards, preventing format errors from collapsing every group advantage
    to zero.
    """
    strict = parse_tagged_plan(text)
    if strict is not None:
        return strict, 1.0

    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if not isinstance(candidate, dict):
            continue
        analysis = candidate.get("analysis")
        strategy = candidate.get("strategy")
        top_level = sum(key in candidate for key in ("stage", "analysis", "strategy")) / 3.0
        section_credit = 0.5 * float(isinstance(analysis, dict)) + 0.5 * float(isinstance(strategy, dict))
        completeness = schema_score(candidate) if isinstance(analysis, dict) and isinstance(strategy, dict) else 0.0
        tag_credit = 0.1 * float(STRATEGY_TAG in text) + 0.1 * float(END_TAG in text)
        format_score = 0.30 + 0.20 * top_level + 0.15 * section_credit + 0.15 * completeness + tag_credit
        # A JSON object alone is not a usable plan: downstream reward
        # components require both nested sections to be mappings.  Treat a
        # malformed section (for example, ``\"strategy\": \"...\"``) as an
        # invalid generation so GRPO can penalize it instead of crashing the
        # entire training run.
        if not isinstance(analysis, dict) or not isinstance(strategy, dict):
            return None, min(1.0, format_score)
        return candidate, min(1.0, format_score)

    tag_credit = 0.1 * float(STRATEGY_TAG in text) + 0.1 * float(END_TAG in text)
    return None, tag_credit


def repetition_penalty(plan: dict[str, Any]) -> float:
    values = []
    for section in (plan.get("analysis", {}), plan.get("strategy", {})):
        values.extend(" ".join(normalize_words(value)) for value in section.values())
    values = [value for value in values if value]
    duplicate_ratio = 1.0 - len(set(values)) / len(values) if values else 0.0
    return min(0.15, duplicate_ratio * 0.30)


def token_length(text: str, tokenizer) -> int:
    """Measure the full generation; token_limit is a target, not a parser cutoff."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    return len(ids)


def shortness_score(length: int, token_limit: int) -> float:
    if length <= 0:
        return 0.0
    limit = max(1, token_limit)
    if length <= limit:
        # A smooth preference avoids making the absolute shortest output an
        # overwhelming optimum.
        return 1.0 - 0.35 * (length / limit)
    overflow = (length - limit) / max(1.0, 0.5 * limit)
    return max(0.0, 0.65 * (1.0 - overflow))


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    valid: float
    format: float
    schema: float
    categorical: float
    semantic: float
    grounding: float
    clipped_correct: float
    length_score: float
    length: int
    token_limit: int
    structure_weight: float
    length_weight: float
    penalty: float


def score_completion(
    completion: str,
    item: dict[str, Any],
    *,
    tokenizer=None,
    token_limit: int = 320,
    structure_weight: float = 0.20,
    length_weight: float = 0.08,
    correctness_threshold: float = 0.58,
) -> RewardBreakdown:
    if tokenizer is None:
        length = len(completion.split())
    else:
        length = token_length(completion, tokenizer)
    plan, format_score = extract_plan_relaxed(completion)
    if plan is None:
        return RewardBreakdown(
            total=structure_weight * format_score - 0.20,
            valid=0.0,
            format=format_score,
            schema=0.0,
            categorical=0.0,
            semantic=0.0,
            grounding=0.0,
            clipped_correct=0.0,
            length_score=0.0,
            length=length,
            token_limit=token_limit,
            structure_weight=structure_weight,
            length_weight=length_weight,
            penalty=0.20,
        )

    reference = item.get("reference_plan")
    if isinstance(reference, str):
        reference = json.loads(reference)
    if not isinstance(reference, dict):
        raise ValueError("GRPO row is missing reference_plan")
    schema = schema_score(plan)
    categorical = categorical_score(plan, reference)
    semantic = semantic_plan_score(plan, reference)
    grounding = grounding_score(plan, item)
    correctness = 0.65 * semantic + 0.20 * categorical + 0.15 * grounding
    clipped_correct = float(correctness >= correctness_threshold)
    # Penalize only repetition beyond the reference instead of contradicting teacher wording.
    penalty = max(0.0, repetition_penalty(plan) - repetition_penalty(reference))
    if "persuader:" in completion.lower() or "persuadee:" in completion.lower():
        penalty += 0.10
    # Compression grows across phases, but is gated by continuous content
    # quality so that an empty/irrelevant short JSON cannot win.
    quality_gate = max(0.0, min(1.0, (correctness - 0.15) / max(0.01, correctness_threshold - 0.15)))
    length_score = shortness_score(length, token_limit)
    length_bonus = quality_gate * length_score
    if length > token_limit:
        penalty += length_weight * 0.15 * min(1.0, (length - token_limit) / max(1, token_limit))
    total = (
        structure_weight * format_score
        + 0.22 * categorical
        + 0.52 * semantic
        + 0.16 * grounding
        + 0.10 * clipped_correct
        + length_weight * length_bonus
        - penalty
    )
    total = max(-1.0, min(1.0, total))
    return RewardBreakdown(
        total=total,
        valid=1.0,
        format=format_score,
        schema=schema,
        categorical=categorical,
        semantic=semantic,
        grounding=grounding,
        clipped_correct=clipped_correct,
        length_score=length_score,
        length=length,
        token_limit=token_limit,
        structure_weight=structure_weight,
        length_weight=length_weight,
        penalty=penalty,
    )


def mean_breakdown(rows: list[RewardBreakdown]) -> dict[str, float]:
    if not rows:
        return {}
    values = [asdict(row) for row in rows]
    return {key: sum(float(row[key]) for row in values) / len(values) for key in values[0]}


def reward_std(rewards: list[float]) -> float:
    if not rewards:
        return 0.0
    mean = sum(rewards) / len(rewards)
    return math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / len(rewards))
