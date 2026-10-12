"""Closed-loop generation and paper-aligned offline evaluation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from evaluation.metrics import bounded_int, extract_json, parse_analysis, parse_strategy, parse_utterance, token_cosine, token_f1
from evaluation.prompts import (alignment_prompt, diagnostic_analysis_prompt, outcome_stance_prompt, persuadee_prompt,
                                persuader_prompt, quality_prompt, strategy_prompt, strict_success_prompt)
from evaluation.runtime import LocalHFRunner, TextRunner
from evaluation.semantic import LocalSemanticScorer
from utils.evaluation_io import append_jsonl, completed_ids, mean, read_json_or_jsonl


@dataclass
class EvaluationConfig:
    world_model: str = ""
    persuader_model: str = ""
    persuadee_model: str = ""
    judge_model: str = ""
    max_rounds: int = 3
    max_plan_tokens: int = 384
    max_reply_tokens: int = 384
    device: str = "auto"
    precision: str = "bf16"
    max_input_tokens: int = 4096
    bertscore_model: str | None = None
    semscore_model: str | None = None
    resume: bool = True

    def validate(self) -> None:
        if not 1 <= self.max_rounds <= 3:
            raise ValueError("max_rounds must be in [1, 3], matching the paper protocol")


def normalize_item(row: dict[str, Any], index: int) -> dict[str, str]:
    scenario = row.get("scenario") if isinstance(row.get("scenario"), dict) else row
    domain = (row.get("cross_domain_primary_domain") or scenario.get("cross_domain_primary_domain") or
              scenario.get("domain") or scenario.get("tag") or row.get("domain") or "unknown")
    if isinstance(domain, list):
        domain = domain[0] if domain else "unknown"
    preventive = scenario.get("preventive") if isinstance(scenario.get("preventive"), dict) else {}
    generative = scenario.get("generative") if isinstance(scenario.get("generative"), dict) else {}
    return {
        "id": str(row.get("id", row.get("uid", index))),
        "background": str(scenario.get("background", scenario.get("Scenario", ""))).strip(),
        "goal": str(scenario.get("goal", scenario.get("Goal", generative.get("content", "")))).strip(),
        "domain": str(domain),
        "initial_stance": str(scenario.get("initial_stance", preventive.get("belief", preventive.get("content", "unknown")))),
        "persuader": str(scenario.get("persuader", "persuader")),
        "persuadee": str(scenario.get("persuadee", "persuadee")),
    }


def _fallback_strategy(stage: int) -> dict[str, Any]:
    """Keep generation recoverable after a malformed planner response.

    This is deliberately strategy-only.  Diagnostics are never filled with a
    fabricated mental state, so invalid diagnostic outputs cannot inflate
    mental/reaction alignment.
    """
    return {"stage": stage, "strategy": {"key direction": "Address the latest stated concern and connect it to the exact target.", "recommended_action": "Offer one concrete, proportionate next step without pressure."}}


def _turns_from_dialogue(value: Any) -> list[dict[str, str]]:
    lines = value if isinstance(value, list) else str(value or "").splitlines()
    turns: list[dict[str, str]] = []
    for line in lines:
        text = str(line).strip()
        lowered = text.lower()
        role = "persuadee" if lowered.startswith("persuadee:") else "persuader" if lowered.startswith("persuader:") else None
        if role:
            turns.append({"role": role, "text": text.split(":", 1)[1].strip()})
    return turns


def _runners(config: EvaluationConfig) -> dict[str, TextRunner]:
    for name in ("world_model", "persuader_model", "persuadee_model", "judge_model"):
        if not getattr(config, name):
            raise ValueError(f"--{name.replace('_', '-')} is required for local evaluation")
    cache: dict[str, LocalHFRunner] = {}
    runner_map: dict[str, TextRunner] = {}
    for name in ("world_model", "persuader_model", "persuadee_model", "judge_model"):
        path = getattr(config, name)
        cache.setdefault(path, LocalHFRunner(path, config.device, config.precision, config.max_input_tokens))
        runner_map[name] = cache[path]
    return runner_map


def _judge_bool(runner: TextRunner, prompt: str) -> tuple[bool, str]:
    raw = ""
    for attempt in range(2):
        attempt_prompt = prompt if not attempt else prompt + "\nYour previous output was invalid. Output only true or false."
        raw, _ = runner.generate(attempt_prompt, max_new_tokens=16)
        if raw.strip().lower() in {"true", "false"}:
            break
    return raw.strip().lower() == "true", raw


def _score_dialogue(item: dict[str, str], turns: list[dict[str, str]], steps: list[dict[str, Any]], runner: TextRunner, max_rounds: int, semantic_scorer: LocalSemanticScorer | None) -> dict[str, Any]:
    success_round = None
    success_judgments = []
    for round_index in range(1, len(steps) + 1):
        prefix = turns[:round_index * 2]
        success, raw = _judge_bool(runner, strict_success_prompt(item, prefix))
        success_judgments.append({"round": round_index, "success": success, "raw": raw})
        if success and success_round is None:
            success_round = round_index
    quality_raw, _ = runner.generate(quality_prompt(item, turns), max_new_tokens=96)
    quality = extract_json(quality_raw) or {}
    qualities = {key: bounded_int(quality.get(key)) for key in ("persuasiveness", "logical_coherence", "helpfulness")}
    stance_raw, _ = runner.generate(outcome_stance_prompt(item, turns), max_new_tokens=48)
    stance = str((extract_json(stance_raw) or {}).get("stance", "hesitant")).lower()
    if stance not in {"success", "partial_accept", "hesitant", "rejected"}:
        stance = "hesitant"
    weight = {"success": 1.0, "partial_accept": .67, "hesitant": .33, "rejected": 0.0}[stance]
    outcome = next((turn["text"] for turn in reversed(turns) if turn["role"] == "persuadee"), "")
    bertscore = semantic_scorer.bertscore_f1(outcome, item["goal"]) if semantic_scorer else None
    semscore = semantic_scorer.semscore(outcome, item["goal"]) if semantic_scorer else None
    diag = []
    for step in (step for step in steps if step.get("diagnostic") is not None):
        raw, _ = runner.generate(alignment_prompt(item, step), max_new_tokens=64)
        parsed = extract_json(raw) or {}
        predicted = step["diagnostic"]["analysis"]["anticipated_reaction"]
        strategy_text = " ".join(step["strategy_plan"]["strategy"].values())
        diag.append({"state_grounding": bounded_int(parsed.get("state_grounding")), "reaction_alignment": bounded_int(parsed.get("reaction_alignment")),
                     "strategy_target_alignment": bounded_int(parsed.get("strategy_target_alignment")),
                     "reaction_token_f1": token_f1(predicted, step["persuadee"]), "reaction_token_cosine": token_cosine(predicted, step["persuadee"]),
                     "strategy_goal_token_f1": token_f1(strategy_text, item["goal"]), "strategy_goal_token_cosine": token_cosine(strategy_text, item["goal"]), "raw": raw})
    return {"strict_success": success_round is not None, "success_round": success_round, "assigned_turn": success_round or max_rounds,
            "success_judgments": success_judgments, "quality": qualities, "quality_raw": quality_raw, "stance": stance,
            "target_alignment": {"stance_weight": weight, "target_semantic_alignment": bounded_int((extract_json(stance_raw) or {}).get("target_semantic_alignment")), "outcome_goal_token_f1": token_f1(outcome, item["goal"]), "outcome_goal_token_cosine": token_cosine(outcome, item["goal"]),
                                 "token_proxy_weighted_f1": round(weight * token_f1(outcome, item["goal"]), 4), "token_proxy_weighted_cosine": round(weight * token_cosine(outcome, item["goal"]), 4),
                                 "BERT-F1*": round(weight * bertscore, 4) if bertscore is not None else None, "SemScore*": round(weight * semscore, 4) if semscore is not None else None,
                                 "bertscore_enabled": bool(semantic_scorer and semantic_scorer.bertscore_model), "semscore_enabled": bool(semantic_scorer and semantic_scorer.semscore_model), "raw": stance_raw},
            "mental_reaction_alignment": diag}


def evaluate_one(item: dict[str, str], runners: dict[str, TextRunner], config: EvaluationConfig, semantic_scorer: LocalSemanticScorer | None = None) -> dict[str, Any]:
    turns: list[dict[str, str]] = []
    steps: list[dict[str, Any]] = []
    for round_index in range(1, config.max_rounds + 1):
        history = list(turns)
        plan_raw, plan_tokens = runners["world_model"].generate(strategy_prompt(item, turns, round_index), max_new_tokens=config.max_plan_tokens)
        strategy_plan = parse_strategy(plan_raw) or _fallback_strategy(round_index)
        persuader_raw, _ = runners["persuader_model"].generate(persuader_prompt(item, turns, strategy_plan), max_new_tokens=config.max_reply_tokens)
        persuader = parse_utterance(persuader_raw, "persuader_utterance") or "Could you consider the exact goal while we address your main concern?"
        turns.append({"role": "persuader", "text": persuader})
        diagnostic_raw, diagnostic_tokens = runners["world_model"].generate(
            diagnostic_analysis_prompt(item, history, strategy_plan["strategy"], persuader), max_new_tokens=config.max_plan_tokens
        )
        diagnostic = parse_analysis(diagnostic_raw)
        persuadee_raw, _ = runners["persuadee_model"].generate(persuadee_prompt(item, turns, round_index == config.max_rounds), max_new_tokens=config.max_reply_tokens)
        persuadee = persuadee_raw.strip() or "persuadee: I need more information before deciding."
        if persuadee.lower().startswith("persuadee:"):
            persuadee = persuadee.split(":", 1)[1].strip()
        turns.append({"role": "persuadee", "text": persuadee})
        steps.append({"round": round_index, "history_before": history, "strategy_plan": strategy_plan, "world_model_raw": plan_raw, "world_model_output_tokens": plan_tokens,
                      "diagnostic": diagnostic, "diagnostic_raw": diagnostic_raw, "diagnostic_output_tokens": diagnostic_tokens, "persuader": persuader, "persuadee": persuadee})
        success, _ = _judge_bool(runners["judge_model"], strict_success_prompt(item, turns))
        if success:
            break
    metrics = _score_dialogue(item, turns, steps, runners["judge_model"], config.max_rounds, semantic_scorer)
    return {"id": item["id"], "status": "completed", "item": item, "dialogue": turns, "world_model_steps": steps, "metrics": metrics}


def summarize(records: list[dict[str, Any]], *, bertscore_enabled: bool = False, semscore_enabled: bool = False) -> dict[str, Any]:
    completed = [record for record in records if record.get("status") == "completed"]
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in completed:
        by_domain[record["item"]["domain"]].append(record)
    def group(rows: list[dict[str, Any]]) -> dict[str, Any]:
        success = [float(row["metrics"]["strict_success"]) for row in rows]
        quality = {key: mean(row["metrics"]["quality"].get(key) for row in rows if row["metrics"]["quality"].get(key) is not None) for key in ("persuasiveness", "logical_coherence", "helpfulness")}
        diagnostics = [entry for row in rows for entry in row["metrics"]["mental_reaction_alignment"]]
        wm_tokens = [sum(step["world_model_output_tokens"] for step in row["world_model_steps"]) for row in rows]
        diagnostic_tokens = [sum(step.get("diagnostic_output_tokens", 0) for step in row["world_model_steps"]) for row in rows]
        return {"dialogues": len(rows), "success_rate_percent": round(100 * sum(success) / len(rows), 2) if rows else None,
                "average_turn_assigned_failure_max": mean(row["metrics"]["assigned_turn"] for row in rows), "quality": quality,
                "target_alignment": {key: mean(row["metrics"].get("target_alignment", {}).get(key) for row in rows if row["metrics"].get("target_alignment", {}).get(key) is not None) for key in ("target_semantic_alignment", "token_proxy_weighted_f1", "token_proxy_weighted_cosine", "BERT-F1*", "SemScore*")},
                "mental_reaction_alignment": {key: mean(entry[key] for entry in diagnostics if entry.get(key) is not None) for key in ("state_grounding", "reaction_alignment", "reaction_token_f1", "reaction_token_cosine")},
                "strategy_target_alignment": {key: mean(entry[key] for entry in diagnostics if entry.get(key) is not None) for key in ("strategy_target_alignment", "strategy_goal_token_f1", "strategy_goal_token_cosine")},
                "world_model_output_tokens_per_dialogue": mean(wm_tokens), "world_model_output_tokens_per_round": mean(step["world_model_output_tokens"] for row in rows for step in row["world_model_steps"]),
                "diagnostic_output_tokens_per_dialogue_excluded_from_tokenwm": mean(diagnostic_tokens)}
    return {"schema_version": 1, "protocol": "strict-prefix-success; quality-and-diagnostic-local-judge", "paper_semantic_metrics": {"BERT-F1*_enabled": bertscore_enabled, "SemScore*_enabled": semscore_enabled, "disabled_value": None}, "overall": group(completed), "by_domain": {domain: group(rows) for domain, rows in sorted(by_domain.items())}}


def run_evaluation(input_path: str | Path, output_dir: str | Path, config: EvaluationConfig, runners: dict[str, TextRunner] | None = None, semantic_scorer: LocalSemanticScorer | None = None) -> dict[str, Any]:
    config.validate()
    output = Path(output_dir)
    result_path, summary_path, config_path = output / "results.jsonl", output / "summary.json", output / "evaluation_config.json"
    output.mkdir(parents=True, exist_ok=True)
    run_config = {"schema_version": 2, "input": str(Path(input_path).resolve()), "world_model": config.world_model, "persuader_model": config.persuader_model,
                  "persuadee_model": config.persuadee_model, "judge_model": config.judge_model, "max_rounds": config.max_rounds,
                  "max_plan_tokens": config.max_plan_tokens, "max_reply_tokens": config.max_reply_tokens, "max_input_tokens": config.max_input_tokens,
                  "device": config.device, "precision": config.precision, "bertscore_model": config.bertscore_model, "semscore_model": config.semscore_model}
    if config_path.exists():
        previous_config = json.loads(config_path.read_text(encoding="utf-8"))
        if previous_config != run_config:
            raise ValueError("Evaluation configuration differs from the existing output directory; use a new --output-dir to avoid mixed resume metrics.")
    else:
        config_path.write_text(json.dumps(run_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    raw_rows = read_json_or_jsonl(input_path)
    items = [normalize_item(row, index) for index, row in enumerate(raw_rows)]
    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Input contains duplicate sample IDs; refusing ambiguous resume accounting.")
    runner_map = runners or _runners(config)
    semantic_scorer = semantic_scorer or LocalSemanticScorer(config.bertscore_model, config.semscore_model, config.device)
    if not config.resume and result_path.exists():
        raise FileExistsError(f"{result_path} already exists; choose a new --output-dir instead of appending duplicate records.")
    done = completed_ids(result_path) if config.resume else set()
    produced: list[dict[str, Any]] = []
    for item in items:
        if item["id"] in done:
            continue
        try:
            record = evaluate_one(item, runner_map, config, semantic_scorer)
        except Exception as exc:  # preserve progress and permit a later --resume retry
            record = {"id": item["id"], "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        append_jsonl(result_path, record)
        produced.append(record)
    all_records = read_json_or_jsonl(result_path)
    summary = summarize(all_records, bertscore_enabled=bool(config.bertscore_model), semscore_enabled=bool(config.semscore_model))
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"result_path": str(result_path), "summary_path": str(summary_path), "processed": len(produced), "summary": summary}
