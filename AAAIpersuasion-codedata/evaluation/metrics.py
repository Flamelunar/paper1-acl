"""Parsing and deterministic metric helpers used by the local judge pipeline."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any


def extract_json(text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"(?is)<think>.*?</think>", "", str(text or "")).strip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def bounded_int(value: Any) -> int | None:
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    return value if 1 <= value <= 10 else None


def tokens(text: str) -> list[str]:
    return re.findall(r"[\w']+|[\u4e00-\u9fff]", str(text).lower())


def token_f1(prediction: str, reference: str) -> float:
    left, right = Counter(tokens(prediction)), Counter(tokens(reference))
    if not left or not right:
        return 0.0
    overlap = sum((left & right).values())
    precision, recall = overlap / sum(left.values()), overlap / sum(right.values())
    return round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0


def token_cosine(left_text: str, right_text: str) -> float:
    left, right = Counter(tokens(left_text)), Counter(tokens(right_text))
    if not left or not right:
        return 0.0
    numerator = sum(left[key] * right.get(key, 0) for key in left)
    denominator = math.sqrt(sum(value * value for value in left.values()) * sum(value * value for value in right.values()))
    return round(numerator / denominator, 4) if denominator else 0.0


def parse_strategy(raw: str) -> dict[str, Any] | None:
    value = extract_json(raw)
    stage = value.get("stage") if value else None
    if not value or not isinstance(value.get("strategy"), dict) or stage is None or not str(stage).strip():
        return None
    strategy = value["strategy"]
    key_direction = strategy.get("key direction", strategy.get("key_direction"))
    recommended_action = strategy.get("recommended_action", strategy.get("recommended action"))
    if not str(key_direction or "").strip() or not str(recommended_action or "").strip():
        return None
    return {"stage": stage, "strategy": {"key direction": str(key_direction).strip(), "recommended_action": str(recommended_action).strip()}}


def parse_analysis(raw: str) -> dict[str, Any] | None:
    value = extract_json(raw)
    if not value or not isinstance(value.get("analysis"), dict):
        return None
    analysis = value["analysis"]
    required = ("belief", "desire", "anticipated_reaction")
    if not all(str(analysis.get(key, "")).strip() for key in required):
        return None
    return {"analysis": {key: str(analysis[key]).strip() for key in required}}


def parse_utterance(raw: str, key: str) -> str | None:
    value = extract_json(raw)
    text = value.get(key) if value else None
    return str(text).strip() if isinstance(text, str) and text.strip() else None
