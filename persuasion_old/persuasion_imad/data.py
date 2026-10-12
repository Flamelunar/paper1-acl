from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .constants import ANALYSIS_KEYS, END_TAG, OUTPUT_INSTRUCTION, STRATEGY_KEYS, STRATEGY_TAG, TOP_LEVEL_KEYS

NEED_BY_BARRIER = {
    "time_effort": "a feasible low-effort path that fits current constraints",
    "proof_credibility": "credible evidence or independent verification before trusting the claim",
    "risk_commitment": "a reversible commitment with safeguards and a clear exit",
    "cost_budget": "a concrete affordable option with bounded financial exposure",
    "privacy_safety": "specific safeguards, control, and reassurance about possible harm",
    "goal_alignment": "a clear connection between the proposal and the persuadee's own goal",
    "support_coordination": "practical support and coordination that make the next step feasible",
    "skill_confidence": "simple guidance and confidence that the first step is manageable",
    "habit_consistency": "an easy routine and a forgiving recovery plan after lapses",
    "generic": "a direct response to the unresolved concern before further commitment",
}
CONCERN_CUES = re.compile(
    r"\b(?:but|however|worr|concern|hesitat|unsure|need|risk|cost|difficult|afraid|fear|before|unless|if)\w*\b",
    re.IGNORECASE,
)


def scenario_key(row: dict[str, Any]) -> str:
    context = row.get("prompt_context") or {}
    stable_text = context.get("task_text") or row.get("goal_text") or row["prompt"]
    return hashlib.sha1(stable_text.strip().encode("utf-8")).hexdigest()[:16]


def validate_plan(plan: Any) -> None:
    if not isinstance(plan, dict) or any(key not in plan for key in TOP_LEVEL_KEYS):
        raise ValueError("plan must contain stage, analysis, and strategy")
    for section, keys in (("analysis", ANALYSIS_KEYS), ("strategy", STRATEGY_KEYS)):
        values = plan.get(section)
        if not isinstance(values, dict) or any(not values.get(key) for key in keys):
            raise ValueError(f"plan.{section} must contain non-empty fields: {keys}")


def parse_tagged_plan(text: str) -> dict[str, Any] | None:
    if text.count(STRATEGY_TAG) != 1 or text.count(END_TAG) != 1:
        return None
    if text.index(STRATEGY_TAG) > text.index(END_TAG):
        return None
    body = text.split(STRATEGY_TAG, 1)[1].split(END_TAG, 1)[0].strip()
    try:
        plan = json.loads(body)
        validate_plan(plan)
    except (json.JSONDecodeError, ValueError):
        return None
    return plan


def context_value(row: dict[str, Any], key: str) -> str:
    return str(row.get(key) or (row.get("prompt_context") or {}).get(key) or "").strip()


def latest_persuadee_turn(row: dict[str, Any]) -> str:
    turns = re.findall(r"^persuadee:\s*(.+)$", str(row.get("prompt") or ""), re.IGNORECASE | re.MULTILINE)
    return turns[-1].strip() if turns else context_value(row, "latest_persuadee_signal")


def state_component(text: str, key: str) -> str:
    match = re.search(rf"(?:^|;)\s*{re.escape(key)}\s*:\s*(.*?)(?=;\s*\w+\s*:|$)", text, re.IGNORECASE)
    if not match:
        return ""
    value = match.group(1).strip().rstrip(".")
    value = re.sub(r"^persuadee\s+(?:believes|wants)\s+(?:that\s+|to\s+)?", "", value, flags=re.IGNORECASE)
    return value if value.lower() not in {"none", "none."} else ""


def concise_concern(signal: str, fallback: str, max_words: int = 26) -> str:
    sentences = [part.strip(" ,.;:-") for part in re.split(r"(?<=[.!?])\s+", signal) if part.strip()]
    candidates = [sentence for sentence in sentences if CONCERN_CUES.search(sentence)]
    # The first concern-bearing sentence usually states the unresolved issue;
    # later sentences often describe a conditional commitment rather than the concern itself.
    concern = (candidates[0] if candidates else (sentences[-1] if sentences else fallback)).strip()
    contrast_parts = re.split(r"\b(?:but|however|although)\b,?\s*", concern, flags=re.IGNORECASE)
    if len(contrast_parts) > 1 and contrast_parts[-1].strip():
        concern = contrast_parts[-1].strip()
    concern = re.sub(r"^(?:but|however|although|still),?\s*", "", concern, flags=re.IGNORECASE)
    words = concern.split()
    if len(words) > max_words:
        concern = " ".join(words[:max_words]).rstrip(" ,.;:-")
    return concern or fallback


def build_psychological_plan(source_plan: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """Upgrade legacy annotations into the paper-facing latent-state schema."""
    old_analysis = source_plan.get("analysis") or {}
    strategy = source_plan.get("strategy") or {}
    target_text = context_value(row, "target_text")
    resistance_text = context_value(row, "resistance_text")
    latest_signal = latest_persuadee_turn(row)
    barrier_type = str(row.get("barrier_type") or old_analysis.get("barrier_type") or "generic")
    belief = state_component(resistance_text, "belief") or state_component(target_text, "belief")
    desire = state_component(target_text, "desire") or state_component(resistance_text, "desire")
    legacy_barrier = str(old_analysis.get("core_barrier") or "").strip()
    concern = concise_concern(latest_signal or legacy_barrier, belief or "an unresolved concern")
    analysis = {
        "barrier_type": barrier_type,
        "inferred_belief": belief or concern,
        "underlying_desire": desire or "make progress without sacrificing important concerns",
        "core_concern": concern,
        "current_need": NEED_BY_BARRIER.get(barrier_type, NEED_BY_BARRIER["generic"]),
        "readiness": str(row.get("readiness") or old_analysis.get("readiness") or "evaluating_with_concerns"),
        "strategy_focus": str(old_analysis.get("strategy_focus") or strategy.get("objective") or "address the core concern"),
    }
    plan = {"stage": row.get("stage") or source_plan.get("stage"), "analysis": analysis, "strategy": strategy}
    validate_plan(plan)
    return plan


def rewrite_prompt(prompt: str) -> str:
    marker = "\nYour job is to infer"
    prefix = prompt.split(marker, 1)[0].rstrip() if marker in prompt else prompt.rstrip()
    return f"{prefix}\n\n{OUTPUT_INSTRUCTION}\n"


def grouped_split(
    rows: list[dict[str, Any]],
    *,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 2026,
) -> dict[str, list[dict[str, Any]]]:
    """Split entire scenarios together to prevent six-source task leakage."""
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be non-negative and sum to less than 1")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[scenario_key(row)].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    val_n = round(len(keys) * val_ratio)
    test_n = round(len(keys) * test_ratio)
    split_keys = {
        "test": set(keys[:test_n]),
        "validation": set(keys[test_n : test_n + val_n]),
        "train": set(keys[test_n + val_n :]),
    }
    return {
        name: [row for key in keys if key in selected for row in groups[key]]
        for name, selected in split_keys.items()
    }


def compact_sft_row(row: dict[str, Any]) -> dict[str, Any]:
    source_plan = row.get("target_plan")
    if not isinstance(source_plan, dict) or STRATEGY_TAG not in row.get("completion", ""):
        raise ValueError(f"invalid source completion: {row.get('item_id')}")
    plan = build_psychological_plan(source_plan, row)
    # Whitespace is not part of the task. Teaching canonical compact JSON makes
    # the later length curriculum compress reasoning content instead of indentation.
    completion = f"{STRATEGY_TAG}\n{json.dumps(plan, ensure_ascii=False, separators=(',', ':'))}\n{END_TAG}"
    return {
        "item_id": row["item_id"],
        "scenario_id": scenario_key(row),
        "prompt": rewrite_prompt(row["prompt"]),
        "completion": completion,
        "stage": row["stage"],
        "barrier_type": row["barrier_type"],
        "readiness": row["readiness"],
    }


def compact_grpo_row(row: dict[str, Any]) -> dict[str, Any]:
    source_plan = row.get("reference_plan")
    if not isinstance(source_plan, dict):
        raise ValueError(f"invalid reference plan: {row.get('item_id')}")
    reference = build_psychological_plan(source_plan, row)
    return {
        "item_id": row["item_id"],
        "scenario_id": scenario_key(row),
        "prompt": rewrite_prompt(row["prompt"]),
        "reference_plan": reference,
        "goal_text": row.get("goal_text", ""),
        "target_text": row.get("target_text", ""),
        "resistance_text": row.get("resistance_text", ""),
        "latest_persuadee_signal": row.get("latest_persuadee_signal", ""),
        "stage": row["stage"],
        "barrier_type": row["barrier_type"],
        "readiness": row["readiness"],
    }


def render_prompt(tokenizer, prompt: str) -> str:
    if tokenizer.chat_template:
        messages = []
        system_prompt = getattr(tokenizer, "persuasion_system_prompt", None)
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt.rstrip()})
        template_kwargs = getattr(tokenizer, "persuasion_chat_template_kwargs", {})
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
    return prompt.rstrip() + "\n"


def truncate_ids(ids: list[int], budget: int, head_tokens: int = 192) -> list[int]:
    if len(ids) <= budget:
        return ids
    head = min(head_tokens, budget // 3)
    return ids[:head] + ids[-(budget - head) :]


class CompletionOnlyDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        prompt_ids = self.tokenizer.encode(render_prompt(self.tokenizer, row["prompt"]), add_special_tokens=False)
        completion_ids = self.tokenizer.encode(row["completion"], add_special_tokens=False)
        eos_id = self.tokenizer.eos_token_id
        if eos_id is not None and (not completion_ids or completion_ids[-1] != eos_id):
            completion_ids.append(eos_id)
        if len(completion_ids) >= self.max_length:
            raise ValueError(f"completion exceeds max_length for {row.get('item_id')}")
        prompt_ids = truncate_ids(prompt_ids, self.max_length - len(completion_ids))
        input_ids = torch.tensor(prompt_ids + completion_ids, dtype=torch.long)
        labels = torch.tensor([-100] * len(prompt_ids) + completion_ids, dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}


@dataclass
class CompletionCollator:
    pad_token_id: int
    pad_to_multiple_of: int = 8

    def __call__(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        result = {
            "input_ids": pad_sequence([x["input_ids"] for x in batch], batch_first=True, padding_value=self.pad_token_id),
            "attention_mask": pad_sequence([x["attention_mask"] for x in batch], batch_first=True, padding_value=0),
            "labels": pad_sequence([x["labels"] for x in batch], batch_first=True, padding_value=-100),
        }
        length = result["input_ids"].shape[1]
        target = ((length + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of
        if target > length:
            for key, value in (("input_ids", self.pad_token_id), ("attention_mask", 0), ("labels", -100)):
                result[key] = torch.nn.functional.pad(result[key], (0, target - length), value=value)
        return result


def split_summary(splits: dict[str, Iterable[dict[str, Any]]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for name, rows_iter in splits.items():
        rows = list(rows_iter)
        summary[name] = {
            "rows": len(rows),
            "scenarios": len({scenario_key(row) for row in rows}),
            "stages": dict(Counter(row["stage"] for row in rows)),
        }
    return summary
