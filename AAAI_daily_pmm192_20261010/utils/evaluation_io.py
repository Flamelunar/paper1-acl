"""Small dependency-free helpers shared by the evaluation pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable


def read_json_or_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a list, or a common wrapper (items/results/data), from JSON/JSONL."""
    source = Path(path)
    if source.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
    payload = json.loads(source.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("items", "results", "data"):
            if isinstance(payload.get(key), list):
                return payload[key]
        return [payload]
    raise TypeError(f"{source}: expected a JSON object or list")


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def completed_ids(path: str | Path) -> set[str]:
    target = Path(path)
    if not target.is_file():
        return set()
    ids: set[str] = set()
    for line in target.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if value.get("status") == "completed":
                ids.add(str(value["id"]))
    return ids


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None
