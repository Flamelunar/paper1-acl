#!/usr/bin/env python3
"""Reuse processed scenario splits and recover exact recorded action/reply pairs.

No model, GPU, API or synthetic reaction is used. The raw corpus is needed
because legacy decision-point prompts do not retain the third-round outcome.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation.revision_prompts import strategy_prompt, structured_strategy_prompt, transition_prompt
from evaluation.revision_schema import SCHEMA_VERSION, parse_transition
from utils.artifacts import sha256_file, hash_object, write_json
from utils.evaluation_io import read_json_or_jsonl
from utils.schema import parse_tagged_plan
from utils.build_trajectory_data import _scenario_id, _parse_task, _make_plan


def raw_turns(dialogue: Any) -> list[dict[str, str]]:
    if not isinstance(dialogue, list) or len(dialogue) < 6:
        raise ValueError("Raw source needs three complete recorded rounds")
    turns = []
    for i, line in enumerate(dialogue[:6]):
        role = "persuader" if i % 2 == 0 else "persuadee"
        if not isinstance(line, str) or not line.lower().startswith(role + ":"):
            raise ValueError(f"Invalid recorded turn {i}")
        text = line.split(":", 1)[1].strip()
        if not text:
            raise ValueError("Empty recorded utterance")
        turns.append({"role": role, "text": text})
    return turns


def public_item(scenario: dict[str, Any], identifier: str) -> dict[str, Any]:
    task = _parse_task(scenario)
    return {"id": identifier, "background": task["background"], "goal": task["goal"],
            "persuader": task["persuader"], "persuadee": task["persuadee"],
            "success_criteria": [task["goal"]], "domain": task["domain"]}


def prepare(raw_path: Path, processed: Path, eval_path: Path, output: Path,
            *, write: bool = True) -> dict[str, Any]:
    raw = read_json_or_jsonl(raw_path)
    evaluation = read_json_or_jsonl(eval_path)
    excluded_indices = {int(r["cross_domain_source_index"]) for r in evaluation if "cross_domain_source_index" in r}
    excluded_groups = {_scenario_id(r.get("scenario", r)) for r in evaluation}
    manifest_path = processed / "manifest.json"
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_raw_hash = old_manifest.get("source", {}).get("sha256")
    raw_hash = sha256_file(raw_path)
    if expected_raw_hash and raw_hash != expected_raw_hash:
        raise ValueError("Raw corpus SHA-256 differs from the processed split provenance")
    manifest: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "raw_sha256": raw_hash,
        "processed_manifest_sha256": sha256_file(manifest_path), "eval_sha256": sha256_file(eval_path),
        "construction": "Exact recorded actions and next replies; preserve all legacy scenario-level splits",
        "analysis_provenance": "Existing deterministic prefix-only inferred belief/desire plus concern=belief proxy; no hidden state or future reply used",
        "observed_reply_provenance": "Recorded simulated interaction in CToMPersu; not human mental-state truth",
        "coverage_note": "All selected recorded reactions retained, including refusal/hesitation. Original selected dialogues may still have success-selection bias; no new branch collection claimed.",
        "excluded_eval_scenarios": len(excluded_groups), "splits": {}, "files": {}}
    groups_by_split = {}
    all_rows = {}
    for split in ("train", "validation", "test"):
        sft_path = processed / f"sft_{split}.jsonl"
        rows = read_json_or_jsonl(sft_path)
        groups_by_split[split] = set()
        variants = {name: [] for name in ("strategy", "structured_strategy", "transition", "structured", "grpo")}
        seen = set()
        for row in rows:
            match = re.fullmatch(r"ctompersu_(\d+)::decision_([123])", str(row.get("id", "")))
            if not match:
                raise ValueError(f"Unrecognized original decision id: {row.get('id')}")
            idx, stage = int(match[1]), int(match[2])
            if row["id"] in seen:
                raise ValueError("Duplicate training decision id")
            seen.add(row["id"])
            if not 0 <= idx < len(raw):
                raise ValueError("Raw source index out of range")
            source = raw[idx]
            scenario = source["scenario"]
            group = _scenario_id(scenario)
            if group != row["group_id"]:
                raise ValueError(f"Scenario fingerprint mismatch: {row['id']}")
            if idx in excluded_indices or group in excluded_groups:
                raise ValueError(f"Evaluation overlap: {row['id']}")
            groups_by_split[split].add(group)
            item = public_item(scenario, str(row["source_dialogue_id"]))
            turns = raw_turns(source["dialog"])
            history = turns[:2 * (stage - 1)]
            action, reply = turns[2 * (stage - 1)]["text"], turns[2 * (stage - 1) + 1]["text"]
            plan = parse_tagged_plan(row["completion"], analysis_budget=512)
            if plan is None:
                raise ValueError(f"Invalid original teacher plan: {row['id']}")
            # Verify the source prefix agrees with the old observable prompt.
            legacy_lines = [f"{t['role']}: {t['text']}" for t in history]
            if any(line not in row["prompt"] for line in legacy_lines):
                raise ValueError(f"Old/raw history mismatch: {row['id']}")
            base = {"id": row["id"], "group_id": group, "source_dialogue_id": row["source_dialogue_id"],
                    "source_index": idx, "stage": stage, "state": item, "history": history,
                    "action": action, "observed_reply": reply}
            # Analysis is made from the same OLD prefix labels only. Never
            # copy anticipated_reaction into the observed-reply target.
            analysis = {"belief": plan["analysis"]["belief"], "desire": plan["analysis"]["desire"],
                        "concern": plan["analysis"]["belief"]}
            target = {"predicted_reply": reply}
            structured = {"analysis": analysis, **target}
            variants["transition"].append({**base, "task": "transition", "prompt": transition_prompt(item, history, action, 0),
                                           "completion": json.dumps(target, ensure_ascii=False)})
            variants["structured"].append({**base, "task": "structured_wm", "prompt": transition_prompt(item, history, action, 512),
                                           "completion": json.dumps(structured, ensure_ascii=False)})
            variants["grpo"].append({**base, "task": "transition_grpo", "reference_analysis": analysis,
                                      "prompt": transition_prompt(item, history, action, 512)})
            # Strategy control shares the teacher labels; no analysis fields.
            strategy_target = {"stage": stage, "strategy": plan["strategy"]}
            variants["strategy"].append({"id": row["id"], "group_id": group, "source_dialogue_id": row["source_dialogue_id"],
                "source_index": idx, "stage": stage, "task": "strategy", "prompt": strategy_prompt(item, history, stage),
                "completion": json.dumps(strategy_target, ensure_ascii=False)})
            structured_strategy = {"analysis": analysis, **strategy_target}
            variants["structured_strategy"].append({**base, "task": "structured_strategy",
                "prompt": structured_strategy_prompt(item, history, stage),
                "completion": json.dumps(structured_strategy, ensure_ascii=False)})
        if len(rows) != len(seen):
            raise ValueError("Lost rows during adaptation")
        all_rows[split] = variants
        manifest["splits"][split] = {"examples": len(rows), "scenario_groups": len(groups_by_split[split]),
                                    "stages": dict(Counter(r["stage"] for r in rows)), "input_sha256": sha256_file(sft_path)}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if groups_by_split[a] & groups_by_split[b]:
            raise ValueError(f"Scenario split leakage between {a} and {b}")
    if write:
        output.mkdir(parents=True, exist_ok=True)
        for split, variants in all_rows.items():
            for variant, rows in variants.items():
                path = output / f"{variant}_{split}.jsonl"
                text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
                if path.exists() and path.read_text(encoding="utf-8") != text:
                    raise FileExistsError(f"Refusing to overwrite a different dataset: {path}")
                path.write_text(text, encoding="utf-8")
                manifest["files"][path.name] = {"sha256": sha256_file(path), "examples": len(rows)}
        manifest["manifest_hash"] = hash_object(manifest)
        write_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-source", type=Path, required=True)
    p.add_argument("--processed-dir", type=Path, default=ROOT / "data/processed")
    p.add_argument("--eval-source", type=Path, default=ROOT / "data/eval/CToMPersu_top5_balanced_500.json")
    p.add_argument("--output-dir", type=Path, default=ROOT / "data/revision")
    p.add_argument("--audit-only", action="store_true")
    a = p.parse_args()
    m = prepare(a.raw_source, a.processed_dir, a.eval_source, a.output_dir, write=not a.audit_only)
    print(json.dumps({k: m[k] for k in ("schema_version", "splits", "excluded_eval_scenarios")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
