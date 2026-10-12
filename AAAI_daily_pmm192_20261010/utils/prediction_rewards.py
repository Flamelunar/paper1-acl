"""Compression rewards for truthful reply prediction, never goal optimism."""
from __future__ import annotations
import json
from typing import Any, Callable
from evaluation.metrics import token_f1
from evaluation.revision_schema import parse_transition


def prediction_reward(text: str, row: dict[str, Any], analysis_budget: int,
                      tokenizer: Any, semantic_similarity: Callable[[str, str], float] | None = None,
                      format_weight: float = 1.0) -> dict[str, float]:
    parsed = parse_transition(text, analysis_budget)
    if parsed is None:
        return {"format": 0.0, "analysis_length": 0.0, "reply_token_f1": 0.0,
                "reply_semantic": 0.0, "prediction": 0.0, "total": 0.0}
    if analysis_budget:
        length = len(tokenizer.encode(json.dumps(parsed["analysis"], ensure_ascii=False), add_special_tokens=False))
        valid_length = 0 < length <= analysis_budget
    else:
        valid_length = "analysis" not in parsed
    reference = row["observed_reply"]
    f1 = token_f1(parsed["predicted_reply"], reference)
    semantic = 0.0
    if semantic_similarity:
        semantic = max(0.0, min(1.0, (1 + semantic_similarity(parsed["predicted_reply"], reference)) / 2))
        prediction = (f1 + semantic) / 2
    else:
        prediction = f1
    return {"format": 1.0, "analysis_length": float(valid_length), "reply_token_f1": f1,
            "reply_semantic": semantic, "prediction": prediction,
            "total": format_weight + float(valid_length) + prediction}
