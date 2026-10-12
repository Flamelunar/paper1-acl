#!/usr/bin/env python3
"""Rejudge frozen main-experiment dialogues with the deferred GPT6-Luna API."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_main_experiment import build_plan, scoped_repeat_config
from utils.artifacts import last_records, write_json
from utils.evaluation_io import read_json_or_jsonl


def build_deferred_plan(config: dict[str, Any], config_path: Path,
                        plan_path: Path, repeat_ids: list[int] | None = None) -> dict[str, Any]:
    cfg = deepcopy(config)
    if repeat_ids is not None:
        cfg = scoped_repeat_config(cfg, repeat_ids)
    api = cfg.get("deferred_judges", {}).get("gpt6_luna")
    if not isinstance(api, dict) or api.get("provider") != "openai-compatible":
        raise ValueError("deferred_judges.gpt6_luna must define an OpenAI-compatible API")
    cfg["judges"] = {**cfg["judges"], "gpt6_luna": api}
    cfg["plan_path"] = str(plan_path.resolve())
    plan = build_plan(cfg, config_path, plan_path)
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(plan_path, plan)
    return plan


def require_complete(directory: Path, expected: int) -> None:
    summary_path, records_path = directory / "summary.json", directory / "results.jsonl"
    if not summary_path.is_file() or not records_path.is_file():
        raise RuntimeError(f"Required completed result is missing: {directory}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not (all(summary.get(key) == expected for key in ("expected", "recorded", "known"))
            and summary.get("failed_or_missing") == 0):
        raise RuntimeError(f"Result summary is incomplete: {directory}")
    rows = last_records(read_json_or_jsonl(records_path))
    if len(rows) != expected or any(
            row.get("status") != "completed"
            or type(row.get("metrics", {}).get("strict_success")) is not bool
            for row in rows):
        raise RuntimeError(f"Result records are incomplete: {directory}")


def verify_frozen_inputs(plan: dict[str, Any]) -> None:
    expected = plan["configuration"]["data"]["expected_eval_items"]
    for cell in plan["cells"]:
        label = f"{cell['backbone']}/{cell['method']}/repeat-{cell['repeat_id']}"
        require_complete(Path(cell["generation_dir"]), expected)
        require_complete(Path(cell["judge_dirs"]["qwen3_14b"]), expected)
        print(f"verified frozen generation and Qwen3-14B judgment: {label}", flush=True)


def run_job(job: dict[str, Any]) -> None:
    environment = dict(os.environ)
    environment.update(job.get("env", {}))
    print(f"running {job['name']}", flush=True)
    subprocess.run(job["argv"], cwd=job["cwd"], env=environment, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/main_experiment_strategy.json")
    parser.add_argument("--plan-output", type=Path, default=None)
    parser.add_argument("--repeat-ids", default="0",
                        help="Comma-separated frozen rollout IDs to rejudge (default: 0)")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = Path(config["outputs_root"])
    try:
        repeat_ids = [int(part.strip()) for part in args.repeat_ids.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError("--repeat-ids must be comma-separated integers") from exc
    repeat_tag = "_".join(str(value) for value in repeat_ids)
    plan_path = args.plan_output or output / "supervisor" / f"deferred_gpt6_plan_repeat_{repeat_tag}.json"
    plan = build_deferred_plan(config, args.config, plan_path, repeat_ids)
    api = plan["configuration"]["judges"]["gpt6_luna"]
    base_env = api.get("base_url_env", "JUDGE_API_BASE_URL")
    key_env = api.get("api_key_env", "JUDGE_API_KEY")
    api_configured = bool(api.get("base_url") or os.environ.get(base_env)) and bool(os.environ.get(key_env))
    gpt_jobs = [job for job in plan["jobs"]
                if job["phase"] == "judge" and job["name"].startswith("gpt6_luna-")]
    aggregate = next(job for job in plan["jobs"] if job["phase"] == "aggregate")
    if len(gpt_jobs) != plan["counts"]["generation_jobs"]:
        raise AssertionError("Expected one GPT6-Luna judge job for every frozen dialogue set")
    print(json.dumps({"status": "READY" if api_configured else "WAITING_FOR_API_CONFIG",
                      "gpt6_luna_judge_jobs": len(gpt_jobs),
                      "total_judge_jobs_in_combined_plan": plan["counts"]["judge_jobs"],
                      "plan": str(plan_path), "api_environment_configured": api_configured},
                     ensure_ascii=False))
    if not args.execute:
        return
    if not api_configured:
        raise SystemExit(f"Set {base_env} and {key_env} before running GPT6-Luna judgments")

    verify_frozen_inputs(plan)
    for job in gpt_jobs:
        run_job(job)
    run_job(aggregate)
    report_path = output / "tables" / "main_tables.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "complete" or report.get("deferred_evaluators"):
        raise RuntimeError(f"Combined Qwen3-14B/GPT6-Luna table is not complete: {report_path}")
    print(f"complete combined table: {output / 'tables' / 'main_metric_table.png'}", flush=True)


if __name__ == "__main__":
    main()
