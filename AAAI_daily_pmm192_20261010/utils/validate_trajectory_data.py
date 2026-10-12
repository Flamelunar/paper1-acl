#!/usr/bin/env python3
"""Strict validator for PMM trajectory data and its temporal information boundary."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from build_trajectory_data import (
    ANALYSIS_KEYS,
    END_TAG,
    SCHEMA_VERSION,
    SPLITS,
    START_TAG,
    STRATEGY_KEYS,
    _decision_prefix_lengths,
    _parse_task,
    _scenario_id,
    _source_sha256,
    serialise_plan,
    select_source_dialogues,
    validate_plan,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _parse_completion(completion: str) -> dict[str, Any]:
    _assert(completion.count(START_TAG) == 1 and completion.count(END_TAG) == 1, "completion must have one pair of boundary markers")
    _assert(completion.index(START_TAG) < completion.index(END_TAG), "boundary markers are reversed")
    body = completion.split(START_TAG, 1)[1].split(END_TAG, 1)[0].strip()
    plan = json.loads(body)
    validate_plan(plan)
    values = list(plan["analysis"].values()) + list(plan["strategy"].values())
    _assert(plan["analysis"]["belief"].casefold().strip() != plan["analysis"]["desire"].casefold().strip(), "belief and desire must differ")
    _assert(not any("wants to right now" in value.casefold() for value in values), "completion contains an objectless desire")
    _assert(
        not any(re.search(r"\bwants\s+to\s+(?:a|an|the|more|immediate|right)\b", value, flags=re.I) for value in values),
        "completion contains an objectless desire",
    )
    dangling = {"a", "an", "the", "to", "for", "with", "over", "about", "of", "and", "or", "but", "by", "in", "on"}
    _assert(
        all(value.rstrip(" .,!?:;").split()[-1].casefold() not in dangling for value in values),
        "completion ends in a dangling target token",
    )
    return plan


def _check_prompt_boundary(prompt: str, raw_history: list[str], prefix_length: int) -> None:
    prefix = raw_history[:prefix_length]
    _assert("Preceding dialogue history:" in prompt, "prompt is missing its history section")
    for turn in prefix:
        _assert(turn in prompt, "prompt is missing an allowed preceding turn")
    # Full future turns must never be injected into prompt text.  This check is
    # exact-line based, so common background words do not produce false alarms.
    for turn in raw_history[prefix_length:]:
        _assert(turn not in prompt, "prompt contains a future dialogue turn")
    banned_labels = ("target_plan", "success_stage", "native_success", "observable initial stance", "generative:", "preventive:")
    _assert(not any(token in prompt.lower() for token in banned_labels), "prompt contains forbidden metadata or hidden-state fields")
    _assert(not re.search(r"\bcompletion\s*[:=]", prompt, flags=re.I), "prompt contains a completion metadata field")


def validate(source: Path, evaluation_source: Path, output_dir: Path) -> dict[str, Any]:
    raw_rows = json.loads(source.read_text(encoding="utf-8"))
    evaluation_rows = json.loads(evaluation_source.read_text(encoding="utf-8"))
    _assert(isinstance(raw_rows, list) and len(raw_rows) == 6257, "source must be the 6,257-row CToMPersu collection")
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    _assert(manifest.get("schema_version") == SCHEMA_VERSION, "unexpected schema version")
    _assert(manifest.get("source", {}).get("sha256") == _source_sha256(source), "source SHA256 does not match manifest")
    _assert(
        manifest.get("evaluation_exclusion", {}).get("sha256") == _source_sha256(evaluation_source),
        "evaluation-source SHA256 does not match manifest",
    )
    seed = manifest.get("source", {}).get("selection_seed")
    _assert(isinstance(seed, int), "manifest is missing selection seed")
    selected_rows = select_source_dialogues(raw_rows, evaluation_rows, seed)
    raw_by_id = {f"ctompersu_{row['source_index']:05d}": row for row in selected_rows}
    _assert(len(raw_by_id) == 3150, "selection must yield 3,150 unique source dialogues")
    evaluation_indices = {row["cross_domain_source_index"] for row in evaluation_rows}
    _assert(not evaluation_indices & {row["source_index"] for row in selected_rows}, "training source overlaps evaluation source indices")
    sft_rows: dict[str, list[dict[str, Any]]] = {}
    grpo_rows: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        sft_rows[split] = read_jsonl(output_dir / f"sft_{split}.jsonl")
        grpo_rows[split] = read_jsonl(output_dir / f"grpo_{split}.jsonl")
        _assert(len(sft_rows[split]) == len(grpo_rows[split]), f"{split}: SFT/GRPO length differs")
    all_sft = [row for split in SPLITS for row in sft_rows[split]]
    all_grpo = [row for split in SPLITS for row in grpo_rows[split]]
    _assert(len(all_sft) == 9450 and len(all_grpo) == 9450, "must contain exactly 9,450 SFT and GRPO examples")
    _assert(len({row["id"] for row in all_sft}) == 9450, "SFT ids must be unique")
    _assert({row["id"] for row in all_sft} == {row["id"] for row in all_grpo}, "SFT/GRPO id sets differ")
    groups_by_split = {split: {row["group_id"] for row in rows} for split, rows in sft_rows.items()}
    for left in SPLITS:
        for right in SPLITS:
            if left < right:
                _assert(not groups_by_split[left] & groups_by_split[right], "scenario group leaks across splits")
    _assert(sum(map(len, groups_by_split.values())) <= 3150, "invalid scenario group count")
    source_counts = Counter(row["source_dialogue_id"] for row in all_sft)
    _assert(len(source_counts) == 3150 and set(source_counts.values()) == {3}, "every source dialogue must yield exactly three records")
    grpo_by_id = {row["id"]: row for row in all_grpo}
    for row in all_sft:
        _assert(set(row) == {"id", "group_id", "source_dialogue_id", "stage", "prompt", "completion"}, "invalid SFT row keys")
        _assert(row["source_dialogue_id"] in raw_by_id, "unknown source dialogue id")
        _assert(row["stage"] in (1, 2, 3), "invalid stage")
        plan = _parse_completion(row["completion"])
        _assert(plan["stage"] == row["stage"], "completion stage disagrees with row")
        raw = raw_by_id[row["source_dialogue_id"]]
        raw_history = [str(turn) for turn in raw["dialog"][:6]]
        prefix_length = _decision_prefix_lengths(raw_history)[row["stage"] - 1]
        _check_prompt_boundary(row["prompt"], raw_history, prefix_length)
        _assert(row["group_id"] == _scenario_id(raw["scenario"]), "incorrect scenario group")
        grpo = grpo_by_id[row["id"]]
        _assert(set(grpo) == {"id", "group_id", "source_dialogue_id", "stage", "prompt", "reference_plan", "goal_text"}, "invalid GRPO row keys")
        _assert(grpo["prompt"] == row["prompt"], "SFT/GRPO prompt mismatch")
        _assert(grpo["goal_text"] == _parse_task(raw["scenario"])["goal"], "GRPO goal mismatch")
        validate_plan(grpo["reference_plan"])
        _assert(serialise_plan(grpo["reference_plan"]) == row["completion"], "SFT completion and GRPO reference differ")
    return {
        "status": "ok",
        "examples": len(all_sft),
        "scenario_groups": sum(map(len, groups_by_split.values())),
        "split_examples": {split: len(rows) for split, rows in sft_rows.items()},
        "split_groups": {split: len(groups) for split, groups in groups_by_split.items()},
        "stage_counts": dict(sorted(Counter(row["stage"] for row in all_sft).items())),
        "schema": {"analysis": list(ANALYSIS_KEYS), "strategy": list(STRATEGY_KEYS)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="raw/CToMPersu.json")
    parser.add_argument("--evaluation-source", type=Path, required=True, help="disjoint 500-dialogue evaluation json")
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(validate(args.source, args.evaluation_source, args.data_dir), ensure_ascii=False, indent=2))
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"VALIDATION FAILED: {error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
