"""Data loading and completion-only batching shared by the training scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from .chat import render_chat


def read_rows(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    rows = json.loads(raw) if path.suffix == ".json" else [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} must contain a JSON list or JSONL objects")
    return rows


def render_prompt(tokenizer: Any, prompt: str) -> str:
    return render_chat(tokenizer, prompt)


def truncate_prompt(ids: list[int], budget: int) -> list[int]:
    if budget <= 0:
        return []
    if len(ids) <= budget:
        return ids
    head = min(192, budget // 3)
    return ids[:head] + ids[-(budget - head):]


class CompletionOnlyDataset(Dataset):
    """Masks every prompt token, implementing Eq. 2's completion-only loss."""

    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_length: int,
                 *, strict_prompt: bool = False) -> None:
        self.rows, self.tokenizer, self.max_length = rows, tokenizer, max_length
        self.strict_prompt = strict_prompt

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("completion"), str):
            raise ValueError("SFT rows require string prompt and completion")
        prompt_ids = self.tokenizer.encode(render_prompt(self.tokenizer, row["prompt"]), add_special_tokens=False)
        completion_ids = self.tokenizer.encode(row["completion"], add_special_tokens=False)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if eos_id is not None and (not completion_ids or completion_ids[-1] != eos_id):
            completion_ids.append(eos_id)
        if len(completion_ids) >= self.max_length:
            raise ValueError(f"completion exceeds max_length for row {index}")
        if self.strict_prompt and len(prompt_ids) + len(completion_ids) > self.max_length:
            raise ValueError(f"prompt+completion exceeds max_length for row {index}; refusing silent history truncation")
        prompt_ids = truncate_prompt(prompt_ids, self.max_length - len(completion_ids))
        input_ids = torch.tensor(prompt_ids + completion_ids, dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids),
                "labels": torch.tensor([-100] * len(prompt_ids) + completion_ids, dtype=torch.long)}


class CompletionCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8) -> None:
        self.pad_token_id, self.pad_to_multiple_of = pad_token_id, pad_to_multiple_of

    def __call__(self, batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        result = {
            "input_ids": pad_sequence([item["input_ids"] for item in batch], batch_first=True, padding_value=self.pad_token_id),
            "attention_mask": pad_sequence([item["attention_mask"] for item in batch], batch_first=True, padding_value=0),
            "labels": pad_sequence([item["labels"] for item in batch], batch_first=True, padding_value=-100),
        }
        width = result["input_ids"].shape[1]
        padded = ((width + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of
        if padded > width:
            for key, value in (("input_ids", self.pad_token_id), ("attention_mask", 0), ("labels", -100)):
                result[key] = torch.nn.functional.pad(result[key], (0, padded - width), value=value)
        return result
