"""Strict revision schemas; invalid output is unknown, never favorable evidence."""
from __future__ import annotations
import re
import json
from typing import Any
from evaluation.metrics import extract_json

SCHEMA_VERSION = "strategy-dialogue-audit-v3"
STRUCTURED_STRATEGY_SCHEMA_VERSION = "structured-strategy-v1.0"
ANALYSIS_KEYS = ("belief", "desire", "concern")


def strict_json(raw: str) -> dict[str, Any] | None:
    """Accept one complete object, never recover a nested fragment of broken JSON."""
    if not isinstance(raw, str):
        return None
    cleaned = re.sub(r"(?is)<think>.*?</think>", "", raw).strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.I | re.S)
    if fenced:
        cleaned = fenced.group(1)
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    try:
        value = json.loads(cleaned, object_pairs_hook=unique_pairs)
    except (ValueError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def meaningful_text(value: Any) -> bool:
    return (isinstance(value, str) and bool(value.strip())
            and value.strip().casefold() not in {"none", "null", "undefined", "n/a", "..."})


_ROLE_MARKER = re.compile(
    r"(?i)(?<!\w)(user|assistant|system|persuader|persuadee|劝说者|说服者|受劝说者|被劝说者|被说服者|说服对象)[ \t]*[:：]"
    r"|(?im:^[ \t]*(user|assistant|system|persuader|persuadee)[ \t]*$)")
_CHAT_MARKER = re.compile(r"<\|(?:im_start|im_end|eot_id|start_header_id|end_header_id)\|>|<end_of_turn>|<start_of_turn>", re.I)


def _plain_dialogue_text(raw: str, expected_role: str | None = None) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = re.sub(r"(?is)<think>.*?</think>", "", raw).strip()
    cleaned = re.sub(r"^```(?:json|text)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    # Strip an own-role prefix, then cut at any new role or chat delimiter.
    cleaned = re.sub(r"^<\|im_start\|>assistant\s*|^<start_of_turn>model\s*|^<\|start_header_id\|>assistant<\|end_header_id\|>\s*", "", cleaned, flags=re.I)
    first = _ROLE_MARKER.match(cleaned)
    if first:
        role = (first.group(1) or first.group(2)).casefold()
        own = {"persuader": {"persuader", "劝说者", "说服者"},
               "persuadee": {"persuadee", "受劝说者", "被劝说者", "被说服者", "说服对象"}}
        if role != "assistant" and expected_role and role not in own.get(expected_role, {"persuadee"}):
            return None
        if role in {"user", "system"}:
            return None
        cleaned = cleaned[first.end():].lstrip()
    boundaries = [m.start() for pattern in (_ROLE_MARKER, _CHAT_MARKER)
                  if (m := pattern.search(cleaned))]
    if boundaries:
        cleaned = cleaned[:min(boundaries)].rstrip()
    return cleaned if cleaned else None


def single_text(raw: str, key: str, *, allow_plain: bool = False) -> str | None:
    value = strict_json(raw)
    text = value.get(key) if value else None
    expected_role = "persuader" if key == "persuader_utterance" else "persuadee"
    if value is not None and set(value) != {key} and key != "predicted_reply":
        return None
    if text is None and allow_plain and value is None:
        if not isinstance(raw, str) or "{" in raw or "}" in raw:
            return None
        text = raw
    if not meaningful_text(text):
        return None
    return _plain_dialogue_text(text, expected_role)


def parse_strategy_output(raw: str) -> dict[str, Any] | None:
    value = strict_json(raw)
    if value is None or set(value) != {"stage", "strategy"}:
        return None
    if type(value["stage"]) is not int or not 1 <= value["stage"] <= 3:
        return None
    strategy = value["strategy"]
    if (not isinstance(strategy, dict) or set(strategy) != {"key direction", "recommended_action"}
            or not all(meaningful_text(v) for v in strategy.values())):
        return None
    return {"stage": value["stage"], "strategy": {k: v.strip() for k, v in strategy.items()}}


def parse_eval_structured_strategy(raw: str) -> dict[str, Any] | None:
    if strict_json(raw) is None:
        return None
    value = parse_structured_strategy(raw)
    if value and all(meaningful_text(v) for section in ("strategy", "analysis") for v in value[section].values()):
        return value
    return None


def parse_transition(raw: str, analysis_budget: int = 0) -> dict[str, Any] | None:
    value = extract_json(raw)
    reply = single_text(raw, "predicted_reply")
    if value is None or reply is None:
        return None
    if set(value) != ({"analysis", "predicted_reply"} if analysis_budget else {"predicted_reply"}):
        return None
    if analysis_budget:
        analysis = value.get("analysis")
        if not isinstance(analysis, dict) or set(analysis) != set(ANALYSIS_KEYS):
            return None
        if not all(isinstance(analysis[k], str) and analysis[k].strip() for k in ANALYSIS_KEYS):
            return None
    return {**value, "predicted_reply": reply}


def parse_structured_strategy(raw: str) -> dict[str, Any] | None:
    value = extract_json(raw)
    if value is None or set(value) != {"analysis", "stage", "strategy"}:
        return None
    stage = value["stage"]
    if type(stage) is not int or not 1 <= stage <= 3:
        return None
    analysis = value["analysis"]
    if (not isinstance(analysis, dict) or set(analysis) != set(ANALYSIS_KEYS)
            or not all(isinstance(analysis[k], str) and analysis[k].strip() for k in ANALYSIS_KEYS)):
        return None
    strategy = value["strategy"]
    if (not isinstance(strategy, dict) or set(strategy) != {"key direction", "recommended_action"}
            or not all(isinstance(strategy[k], str) and strategy[k].strip()
                       for k in ("key direction", "recommended_action"))):
        return None
    return {"analysis": {k: analysis[k].strip() for k in ANALYSIS_KEYS}, "stage": stage,
            "strategy": {k: strategy[k].strip() for k in ("key direction", "recommended_action")}}


def quote_present(evidence: str, turns: list[dict[str, Any]]) -> bool:
    normalize = lambda s: re.sub(r"\s+", " ", s).strip().strip('"“”').casefold()
    quote = normalize(evidence)
    return bool(quote) and any(quote in normalize(t["text"]) for t in turns if t["role"] == "persuadee")


def parse_progress(raw: str, turns: list[dict[str, Any]]) -> dict[str, Any] | None:
    value = extract_json(raw)
    keys = {"progress_level", "evidence", "unresolved_conditions", "goal_achieved", "end_requested"}
    if value is None or set(value) != keys:
        return None
    level = value["progress_level"]
    if type(level) is not int or not 0 <= level <= 4:
        return None
    if type(value["goal_achieved"]) is not bool or type(value["end_requested"]) is not bool:
        return None
    conditions = value["unresolved_conditions"]
    if not isinstance(conditions, list) or not all(isinstance(c, str) for c in conditions):
        return None
    if value["goal_achieved"] != (level == 4) or (level == 4 and any(c.strip() for c in conditions)):
        return None
    if not isinstance(value["evidence"], str) or not quote_present(value["evidence"], turns):
        return None
    return value


def parse_final_judgment(raw: str, turns: list[dict[str, Any]],
                         item: dict[str, Any] | None = None) -> dict[str, Any] | None:
    value = strict_json(raw)
    keys = {"success", "end_requested", "evidence"}
    if item is not None:
        keys |= {"criteria", "unresolved_conditions"}
    if value is None or set(value) != keys:
        return None
    if type(value["success"]) is not bool or type(value["end_requested"]) is not bool:
        return None
    latest = next((t for t in reversed(turns) if t["role"] == "persuadee"), None)
    if latest is None or not isinstance(value["evidence"], str) or not quote_present(value["evidence"], [latest]):
        return None
    if item is not None:
        criteria = item.get("success_criteria", [item["goal"]])
        checks, conditions = value["criteria"], value["unresolved_conditions"]
        if (not isinstance(checks, list) or len(checks) != len(criteria)
                or not isinstance(conditions, list) or not all(meaningful_text(c) for c in conditions)):
            return None
        for criterion, check in zip(criteria, checks):
            if (not isinstance(check, dict) or set(check) != {"criterion", "met", "evidence"}
                    or check["criterion"] != criterion or type(check["met"]) is not bool
                    or not isinstance(check["evidence"], str)
                    or (check["met"] and not quote_present(check["evidence"], [latest]))
                    or (check["evidence"] and not quote_present(check["evidence"], turns))):
                return None
        if value["success"] != (all(c["met"] for c in checks) and not conditions):
            return None
    return value


def parse_score(raw: str) -> dict[str, Any] | None:
    value = extract_json(raw)
    if value is None or type(value.get("score")) is not int or not 0 <= value["score"] <= 4:
        return None
    return {"score": value["score"], "evidence": str(value.get("evidence", ""))}
