#!/usr/bin/env python3
"""Build PMM Mental–Reaction–Strategy trajectories without future leakage.

The builder selects 3,150 source dialogues from CToMPersu after excluding the
paper's disjoint 500-dialogue evaluation set.  It uses exactly each selected
dialogue's first three persuader–persuadee rounds and makes plans before
persuader turns 1, 2, and 3.  No old plan annotation is read or reused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

START_TAG = "<|StrategyPlan|>"
END_TAG = "<|endofstrategy|>"
SCHEMA_VERSION = "pmm-mental-reaction-strategy-v1"
ANALYSIS_KEYS = ("belief", "desire", "anticipated_reaction")
STRATEGY_KEYS = ("key direction", "recommended_action")
SPLITS = ("train", "validation", "test")


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _truncate(text: str, words: int = 30) -> str:
    text = _normalise(text).strip(" ,;:-")
    clipped = text.split()[:words]
    dangling = {"a", "an", "the", "to", "for", "with", "over", "about", "of", "and", "or", "but", "by", "in", "on"}
    while clipped and clipped[-1].strip(".,;:!?").lower() in dangling:
        clipped.pop()
    return " ".join(clipped).rstrip(" ,.;:-") or "No specific concern is stated"


def _label_value(text: str, label: str) -> str:
    match = re.search(rf"(?mi)^{re.escape(label)}:\s*(.+?)\s*$", text)
    return _normalise(match.group(1)) if match else ""


def _parse_task(scenario: dict[str, Any]) -> dict[str, str]:
    """Read static scenario information; no dialogue outcome enters this task."""
    background = _normalise(scenario.get("background"))
    persuader = _normalise(scenario.get("persuader"))
    persuadee = _normalise(scenario.get("persuadee"))
    goal = _normalise(scenario.get("goal"))
    domain = ", ".join(str(value) for value in scenario.get("domain", []))
    if not background or not goal or not isinstance(scenario, dict):
        raise ValueError("scenario is missing background or goal")
    return {
        "background": background,
        "persuader": persuader or "Persuader",
        "persuadee": persuadee or "Persuadee",
        "goal": goal,
        "domain": domain,
        # Preventive/generative fields are simulation-private states in the
        # source corpus.  They are deliberately neither prompt features nor
        # annotation evidence.
        "initial_stance": "No persuadee reply has been observed yet.",
    }


def _scenario_id(scenario: dict[str, Any]) -> str:
    stable = "\x1f".join(
        _normalise(scenario.get(key)) for key in ("background", "persuader", "persuadee", "goal")
    )
    return hashlib.sha256(stable.encode("utf-8")).hexdigest()[:20]


def _history_pairs(history: list[str]) -> int:
    if len(history) % 2:
        raise ValueError("dialogue history must contain complete persuader–persuadee pairs")
    for index, turn in enumerate(history):
        expected = "persuader:" if index % 2 == 0 else "persuadee:"
        if not str(turn).lower().startswith(expected):
            raise ValueError(f"history turn {index} must start with {expected}")
    return len(history) // 2


def _decision_prefix_lengths(history: list[str]) -> list[int]:
    """The fixed three-round source gives contexts before turns 1/2/3."""
    if _history_pairs(history) < 3:
        raise ValueError("a selected source dialogue must contain at least three complete rounds")
    return [0, 2, 4]


def _latest_persuadee(history: list[str]) -> str:
    if not history:
        return ""
    last = history[-1]
    if not last.lower().startswith("persuadee:"):
        raise ValueError("decision context must end after a persuadee turn")
    return _normalise(last.split(":", 1)[1])


CONCERN_CUES = re.compile(
    r"\b(worr(?:y|ied)|concern(?:ed)?|risk|risky|cost|expensive|time|busy|hard|difficult|"
    r"unsure|uncertain|skeptic|doubt|trust|guarantee|proof|evidence|afraid|fear|hesitant|"
    r"overwhelm|complex|pressure|control|loss|harm|fail)\b",
    re.IGNORECASE,
)
DESIRE_CUES = re.compile(r"\b(want|need|prefer|hope|value|care about|looking for|wish)\b", re.IGNORECASE)


def _sentence_with(text: str, pattern: re.Pattern[str], fallback: str) -> str:
    sentences = [s.strip(" ,;:-") for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    for sentence in sentences:
        if pattern.search(sentence):
            return _truncate(sentence)
    return _truncate(sentences[-1] if sentences else fallback)


def _initial_belief_or_desire(initial_stance: str, key: str, fallback: str) -> str:
    match = re.search(rf"\b{key}:\s*([^;]+)", initial_stance, re.IGNORECASE)
    value = _normalise(match.group(1)) if match else fallback
    value = re.sub(r"^persuadee\s+(?:believes|wants)\s+(?:that\s+|to\s+)?", "", value, flags=re.I)
    return _truncate(value)


def _background_signal(background: str) -> str:
    """Prefer an explicit visible resistance cue over incidental background facts."""
    sentences = [sentence.strip(" ,;:-") for sentence in re.split(r"(?<=[.!?])\s+", background) if sentence.strip()]
    cue = re.compile(
        r"\b(not fond|skeptic(?:al)?|prefer(?:s|red|ring)?|hesitant|worr(?:y|ied)|concern(?:ed)?|"
        r"procrastinat(?:e|ing)|doubt|uncertain|unsure|reluctant|afraid|fear|risk(?:y)?|resistan(?:t|ce))\b",
        re.I,
    )
    for sentence in sentences:
        if cue.search(sentence):
            return _truncate(sentence, 26)
    return _truncate(sentences[-1] if sentences else background, 26)


def _concern(latest_reply: str, initial_stance: str) -> str:
    if latest_reply:
        return _sentence_with(latest_reply, CONCERN_CUES, latest_reply)
    return _initial_belief_or_desire(initial_stance, "belief", "The current proposal has not yet earned confidence")


def _belief(latest_reply: str, initial_stance: str) -> str:
    if latest_reply:
        return _truncate(f"The persuadee sees a remaining issue: {_sentence_with(latest_reply, CONCERN_CUES, latest_reply)}", 34)
    return _initial_belief_or_desire(initial_stance, "belief", "The proposal remains unproven")


def _strategy_mode(concern: str) -> tuple[str, str]:
    lower = concern.lower()
    if re.search(r"cost|expensive|money|budget|price|afford", lower):
        return "cost", "Reduce cost exposure before emphasizing benefits"
    if re.search(r"right now|immediate|urgent", lower):
        return "urgency", "Address the immediate need before long-term benefits"
    if re.search(r"time|busy|schedule|effort", lower):
        return "time", "Make the next step brief and manageable"
    if re.search(r"overwhelm|complex|hard|difficult|skill|ability|capable|manage", lower):
        return "ability", "Break the task into a manageable first step"
    if re.search(r"trust|proof|evidence|guarantee|doubt|skeptic|unsure|uncertain", lower):
        return "evidence", "Address uncertainty with checkable reasoning"
    if re.search(r"pressure|control|forced|choice|prefer|freedom", lower):
        return "autonomy", "Protect autonomy while exploring the goal"
    if re.search(r"partner|family|team|discuss|consult|agree", lower):
        return "social", "Include the relevant person in the next step"
    if re.search(r"risk|loss|safe|harm|danger|fail|worr|concern|uneasy|afraid|fear", lower):
        return "risk", "Reduce downside before emphasizing benefits"
    return "priority", "Connect the goal to the current priority"


def _target_phrase(goal: str) -> str:
    goal = _normalise(goal)
    action_match = re.match(r"^(?:persuade|convince)\s+.+?\s+(?:to|that)\s+(.+)$", goal, flags=re.I)
    topic_match = re.match(r"^(?:persuade|convince)\s+.+?\s+(?:about|of|on)\s+(.+)$", goal, flags=re.I)
    if action_match:
        goal = action_match.group(1)
    elif topic_match:
        goal = f"the case for {topic_match.group(1)}"
    words = _normalise(goal).split()[:12]
    dangling = {"a", "an", "the", "to", "for", "with", "over", "about", "of", "and", "or", "but", "by", "in", "on"}
    while words and words[-1].strip(".,;:!?").lower() in dangling:
        words.pop()
    return " ".join(words).rstrip(" ,;:-") or "the proposed option"


def _decision_phrase(target: str) -> str:
    """Turn a goal action into a grammatical nominal phrase for plan text."""
    if target.lower().startswith("the case for "):
        return target
    will_match = re.match(r"(.+?)\s+will\b", target, flags=re.I)
    if will_match:
        target = will_match.group(1).strip()
    if re.search(r"\b(?:will|is|are|can|should|would)\b", target, flags=re.I):
        return f"the claim that {target}"
    first, separator, rest = target.partition(" ")
    if not first:
        return target
    lower = first.lower()
    irregular = {
        "be": "being", "buy": "buying", "die": "dying", "have": "having", "lie": "lying",
        "make": "making", "move": "moving", "take": "taking", "try": "trying", "use": "using",
        "write": "writing",
    }
    if lower.endswith("ing"):
        verb = first
    elif lower in irregular:
        verb = irregular[lower]
    elif lower.endswith("e"):
        verb = first[:-1] + "ing"
    else:
        verb = first + "ing"
    return f"{verb}{separator}{rest}".strip()


def _explicit_desire(reply: str) -> str:
    match = re.search(
        r"\b(?:i|we|they)\s+(?:really\s+)?(want|need|prefer|hope|wish|value)\s+([^.!?;]+)",
        reply,
        flags=re.I,
    )
    if not match:
        return ""
    verb, raw_phrase = match.groups()
    has_to = bool(re.match(r"^to\s+", raw_phrase, flags=re.I))
    phrase = _truncate(re.sub(r"^to\s+", "", raw_phrase, flags=re.I), 17)
    if phrase == "No specific concern is stated":
        return ""
    substantive = [
        word.strip(".,;:!?").lower() for word in phrase.split()
        if word.strip(".,;:!?").lower() not in {"a", "an", "the", "to", "really", "just", "very", "right", "now"}
    ]
    if len(substantive) < 3:
        return ""
    verb = verb.lower()
    if verb == "prefer":
        return _truncate(f"Prefers {phrase}", 22)
    if verb == "value":
        return _truncate(f"Values {phrase}", 22)
    if verb == "need":
        return _truncate(f"Needs {'to ' if has_to else ''}{phrase}", 22)
    if verb in {"hope", "wish"}:
        return _truncate(f"Hopes {'to ' if has_to else 'for '}{phrase}", 22)
    return _truncate(f"Wants {'to ' if has_to else ''}{phrase}", 22)


def _desire_from_context(latest_reply: str, concern_kind: str, target: str) -> str:
    explicit = _explicit_desire(latest_reply)
    if explicit:
        return explicit
    decision = _decision_phrase(target)
    templates = {
        "cost": f"Keep costs controlled before {decision}",
        "urgency": f"Meet the immediate need before {decision}",
        "risk": f"Control downside before {decision}",
        "time": f"Avoid an excessive time burden before {decision}",
        "ability": f"Keep the first step manageable before {decision}",
        "evidence": f"See credible evidence before {decision}",
        "autonomy": f"Retain choice about {decision}",
        "social": f"Include relevant people before {decision}",
        "priority": f"Make an informed, comfortable choice about {decision}",
    }
    return _truncate(templates[concern_kind], 28)


def _anticipated_reaction(kind: str, target: str) -> str:
    decision = _decision_phrase(target)
    templates = {
        "cost": f"May be open to {decision} if costs stay limited.",
        "urgency": f"May engage if a next step toward {decision} offers immediate practical relief.",
        "risk": f"May be open to {decision} if a reversible option reduces downside.",
        "time": f"May engage if {decision} fits a short, practical schedule.",
        "ability": f"May engage if a first step toward {decision} feels manageable.",
        "evidence": f"May engage if given a specific, checkable reason for {decision}.",
        "autonomy": f"May engage if they retain choice about {decision}.",
        "social": f"May engage after discussing {decision} with relevant people.",
        "priority": f"May engage if {decision} supports their current priority.",
    }
    return _truncate(templates[kind], 28)


def _recommended_action(kind: str, target: str) -> str:
    decision = _decision_phrase(target)
    templates = {
        "cost": f"Offer a low-cost, reversible way to examine {decision}; ask what cost limit would make it workable.",
        "urgency": f"Offer one immediate, practical step toward {decision}; ask what relief is needed first.",
        "risk": f"Offer a small, reversible way to examine {decision}; ask what safeguard would make the risk acceptable.",
        "time": f"Offer a time-boxed way to explore {decision}; ask what time limit would make it workable.",
        "ability": f"Suggest one manageable first step toward {decision}; ask what support would make it feasible.",
        "evidence": f"Give one checkable reason for {decision}; ask what evidence would resolve their uncertainty.",
        "autonomy": f"Offer voluntary options for {decision}; let the persuadee choose, adapt, or decline.",
        "social": f"Propose a brief consultation about {decision}; ask whose input would make them comfortable.",
        "priority": f"Connect {decision} to their current priority; invite one specific, low-pressure next step.",
    }
    return _truncate(templates[kind], 35)


def _make_plan(stage: int, task: dict[str, str], history: list[str]) -> dict[str, Any]:
    """A deterministic, context-grounded annotation authored from this prefix only.

    No legacy plan/label, actual next reply, later turn, or final outcome is
    accessed by this function.
    """
    latest = _latest_persuadee(history)
    if latest:
        belief = _belief(latest, task["initial_stance"])
        concern = _concern(latest, task["initial_stance"])
    else:
        visible_signal = _background_signal(task["background"])
        belief = _truncate(f"The background suggests: {visible_signal}", 34)
        concern = visible_signal
    kind, direction = _strategy_mode(concern)
    target = _target_phrase(task["goal"])
    desire = _desire_from_context(latest, kind, target)
    reaction = _anticipated_reaction(kind, target)
    plan = {
        "stage": stage,
        "analysis": {
            "belief": belief,
            "desire": desire,
            "anticipated_reaction": reaction,
        },
        "strategy": {
            "key direction": direction,
            "recommended_action": _recommended_action(kind, target),
        },
    }
    validate_plan(plan)
    return plan


def validate_plan(plan: Any) -> None:
    if not isinstance(plan, dict) or set(plan) != {"stage", "analysis", "strategy"}:
        raise ValueError("plan must contain exactly stage, analysis, strategy")
    if not isinstance(plan["stage"], int) or plan["stage"] not in (1, 2, 3):
        raise ValueError("stage must be an integer in [1, 3]")
    if not isinstance(plan["analysis"], dict) or tuple(plan["analysis"]) != ANALYSIS_KEYS:
        raise ValueError(f"analysis must contain exactly {ANALYSIS_KEYS}")
    if not isinstance(plan["strategy"], dict) or tuple(plan["strategy"]) != STRATEGY_KEYS:
        raise ValueError(f"strategy must contain exactly {STRATEGY_KEYS}")
    values = {**plan["analysis"], **plan["strategy"]}
    word_limits = {
        "belief": 34,
        "desire": 28,
        "anticipated_reaction": 28,
        "key direction": 18,
        "recommended_action": 35,
    }
    forbidden = (
        "initial context indicates",
        "stated initial priority",
        "current concern that",
        "invite an invitation",
        "no specific concern is stated",
        "wants to right now",
    )
    for key, value in values.items():
        if not isinstance(value, str) or not _normalise(value):
            raise ValueError("all plan values must be non-empty strings")
        if len(_normalise(value).split()) > word_limits[key]:
            raise ValueError(f"{key} exceeds its {word_limits[key]}-word limit")
        if any(phrase in value.lower() for phrase in forbidden):
            raise ValueError(f"{key} contains a prohibited low-quality phrase")
        if re.search(r"\bwants\s+to\s+(?:a|an|the|more|immediate|right)\b", value, flags=re.I):
            raise ValueError(f"{key} contains an objectless desire")
        if value.rstrip(" .,!?:;").split()[-1].lower() in {"a", "an", "the", "to", "for", "with", "over", "about", "of", "and", "or", "but", "by", "in", "on"}:
            raise ValueError(f"{key} ends in a dangling target token")
    belief = re.sub(r"[^a-z0-9]+", "", plan["analysis"]["belief"].lower())
    desire = re.sub(r"[^a-z0-9]+", "", plan["analysis"]["desire"].lower())
    if belief == desire:
        raise ValueError("belief and desire must be distinct")


def serialise_plan(plan: dict[str, Any]) -> str:
    validate_plan(plan)
    return f"{START_TAG}\n{json.dumps(plan, ensure_ascii=False, indent=2)}\n{END_TAG}"


def _format_history(history: list[str]) -> str:
    return "\n".join(history) if history else "(No dialogue has occurred yet.)"


def _make_prompt(task: dict[str, str], history: list[str]) -> str:
    return (
        "You are a world model planning the persuader's next turn.\n"
        "Use only the observable context below. Do not assume a future reply, outcome, or hidden state. "
        "Do not write dialogue; produce a concise plan.\n\n"
        f"Background: {task['background']}\n"
        f"Persuader: {task['persuader']}\n"
        f"Persuadee: {task['persuadee']}\n"
        f"Goal: {task['goal']}\n"
        f"Domain: {task['domain']}\n\n"
        "Preceding dialogue history:\n"
        f"{_format_history(history)}\n\n"
        "Return only valid JSON between <|StrategyPlan|> and <|endofstrategy|> with this exact schema: "
        '{"stage": 1, "analysis": {"belief": "...", "desire": "...", '
        '"anticipated_reaction": "..."}, "strategy": {"key direction": "...", '
        '"recommended_action": "..."}}\n'
    )


def _record_id(item_id: str, stage: int) -> str:
    return f"{item_id}::decision_{stage}"


def _valid_dialogue(row: dict[str, Any]) -> bool:
    dialog = row.get("dialog")
    if not isinstance(row.get("scenario"), dict) or not isinstance(dialog, list) or len(dialog) < 6:
        return False
    try:
        _history_pairs([str(turn) for turn in dialog[:6]])
        _parse_task(row["scenario"])
    except ValueError:
        return False
    return True


def select_source_dialogues(source_rows: list[dict[str, Any]], evaluation_rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Fixed-seed, evaluation-disjoint 3,150-dialogue sample from CToMPersu."""
    evaluation_indices = {row.get("cross_domain_source_index") for row in evaluation_rows}
    if len(evaluation_rows) != 500 or len(evaluation_indices) != 500 or not all(isinstance(index, int) for index in evaluation_indices):
        raise ValueError("evaluation set must expose 500 unique cross_domain_source_index values")
    candidates = [
        (index, row) for index, row in enumerate(source_rows)
        if index not in evaluation_indices and _valid_dialogue(row)
    ]
    if len(candidates) < 3150:
        raise ValueError(f"only {len(candidates)} eligible evaluation-disjoint CToMPersu dialogues")
    random.Random(seed).shuffle(candidates)
    return [{"source_index": index, **row} for index, row in candidates[:3150]]


def build_records(source_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for raw in source_rows:
        source_index = raw.get("source_index")
        if not isinstance(source_index, int) or not _valid_dialogue(raw):
            raise ValueError("selected source row is invalid")
        item_id = f"ctompersu_{source_index:05d}"
        task = _parse_task(raw["scenario"])
        history = [str(turn) for turn in raw["dialog"][:6]]
        group_id = _scenario_id(raw["scenario"])
        for stage, prefix_length in enumerate(_decision_prefix_lengths(history), 1):
            prefix = history[:prefix_length]
            plan = _make_plan(stage, task, prefix)
            records.append(
                {
                    "id": _record_id(item_id, stage),
                    "group_id": group_id,
                    "source_dialogue_id": item_id,
                    "stage": stage,
                    "context_history": prefix,
                    "prompt": _make_prompt(task, prefix),
                    "completion": serialise_plan(plan),
                    "reference_plan": plan,
                    "goal_text": task["goal"],
                }
            )
    return records


def grouped_split(records: list[dict[str, Any]], seed: int) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[row["group_id"]].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    # 525 groups -> 420 / 53 / 52, retaining whole scenarios in every split.
    test_count = round(len(keys) * 0.10)
    validation_count = round(len(keys) * 0.10)
    selected = {
        "test": set(keys[:test_count]),
        "validation": set(keys[test_count : test_count + validation_count]),
        "train": set(keys[test_count + validation_count :]),
    }
    return {
        split: [row for key in keys if key in selected[split] for row in groups[key]]
        for split in SPLITS
    }


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sft_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row[key] for key in ("id", "group_id", "source_dialogue_id", "stage", "prompt", "completion")}


def _grpo_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: row[key]
        for key in ("id", "group_id", "source_dialogue_id", "stage", "prompt", "reference_plan", "goal_text")
    }


def _source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "examples": len(rows),
        "scenario_groups": len({row["group_id"] for row in rows}),
        "source_dialogues": len({row["source_dialogue_id"] for row in rows}),
        "stages": dict(sorted(Counter(row["stage"] for row in rows).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="raw/CToMPersu.json")
    parser.add_argument("--evaluation-source", type=Path, required=True, help="disjoint CToMPersu_top5_balanced_500.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260728)
    args = parser.parse_args()
    with args.source.open(encoding="utf-8") as handle:
        source_rows = json.load(handle)
    with args.evaluation_source.open(encoding="utf-8") as handle:
        evaluation_rows = json.load(handle)
    if not isinstance(source_rows, list) or len(source_rows) != 6257:
        raise ValueError("expected the 6,257-row CToMPersu source collection")
    selected_rows = select_source_dialogues(source_rows, evaluation_rows, args.seed)
    records = build_records(selected_rows)
    if len(records) != 9450:
        raise AssertionError(f"expected 9,450 decision records, got {len(records)}")
    splits = grouped_split(records, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        _write_jsonl(args.output_dir / f"sft_{split}.jsonl", (_sft_row(row) for row in rows))
        _write_jsonl(args.output_dir / f"grpo_{split}.jsonl", (_grpo_row(row) for row in rows))
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "path": str(args.source.resolve()), "sha256": _source_sha256(args.source), "all_dialogues": len(source_rows),
            "selected_dialogues": len(selected_rows), "selection_seed": args.seed,
        },
        "evaluation_exclusion": {
            "path": str(args.evaluation_source.resolve()), "sha256": _source_sha256(args.evaluation_source),
            "excluded_cross_domain_source_indices": len(evaluation_rows),
        },
        "construction": {
            "decision_points_per_dialogue": 3,
            "source_selection": "fixed-seed sample from CToMPersu; excludes every evaluation cross_domain_source_index; requires alternating dialogue with at least six turns",
            "source_rounds": "first six turns only (three complete persuader–persuadee rounds)",
            "decision_prefixes": "0, 1, and 2 completed rounds (0, 2, and 4 dialogue turns)",
            "annotation_access": "background, roles, goal, domain, and decision-prefix dialogue history only",
            "hidden_source_fields_excluded": "scenario.preventive and scenario.generative are never passed to prompts or used as annotation evidence",
            "excluded_from_annotation": "actual next reply, later turns, final outcome, and success labels",
            "annotation_provenance": "GPT-5.6-terra high agent authored generator and quality rules, deterministically applied; no external/API model invoked",
            "output_schema": {"stage": "integer 1..3", "analysis": list(ANALYSIS_KEYS), "strategy": list(STRATEGY_KEYS)},
            "boundary_markers": [START_TAG, END_TAG],
        },
        "split": {"unit": "complete source dialogue and scenario fingerprint", "seed": args.seed, "splits": {name: _summary(rows) for name, rows in splits.items()}},
        "files": {name: [f"sft_{name}.jsonl", f"grpo_{name}.jsonl"] for name in SPLITS},
    }
    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({name: _summary(rows) for name, rows in splits.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
