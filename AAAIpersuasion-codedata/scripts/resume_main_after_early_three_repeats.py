#!/usr/bin/env python3
"""Run early Qwen3-14B judgments, then resume the one-repeat main supervisor."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata")
OUTPUT = Path("/app/hzj/liujianjian/ljj-1-paper/AAAI_main_results_strategy_v2")
sys.path.insert(0, str(ROOT))
from utils.artifacts import hash_object, last_records
from utils.evaluation_io import read_json_or_jsonl


def complete(directory: Path, expected: int) -> bool:
    summary_path, results_path = directory / "summary.json", directory / "results.jsonl"
    if not summary_path.is_file() or not results_path.is_file():
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not (all(summary.get(key) == expected for key in ("expected", "recorded", "known"))
            and summary.get("failed_or_missing") == 0):
        return False
    records = last_records(read_json_or_jsonl(results_path))
    return len(records) == expected and all(
        row.get("status") == "completed"
        and type(row.get("metrics", {}).get("strict_success")) is bool
        for row in records
    )


def gpu_snapshot() -> list[dict[str, int]]:
    command = ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
               "--format=csv,noheader,nounits"]
    output = subprocess.run(command, check=True, text=True, capture_output=True).stdout
    return [{"index": int(i), "free_mib": int(free), "utilization_percent": int(util)}
            for i, free, util in (line.split(",") for line in output.splitlines())]


def judge_gpu(snapshot: list[dict[str, int]]) -> int | None:
    candidates = [gpu for gpu in snapshot if gpu["free_mib"] >= 38 * 1024
                  and gpu["utilization_percent"] <= 100]
    candidates.sort(key=lambda gpu: (gpu["index"] != 4, -gpu["free_mib"], gpu["index"]))
    return candidates[0]["index"] if candidates else None


def run_early_judges(jobs: list[dict], expected: int) -> None:
    log_dir = OUTPUT / "supervisor" / "logs" / "early_judges"
    log_dir.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        argv = job["argv"]
        target = Path(argv[argv.index("--output-dir") + 1])
        if complete(target, expected):
            print(f"Already judged {job['name']}", flush=True)
            continue

        card = None
        while card is None:
            snapshot = gpu_snapshot()
            card = judge_gpu(snapshot)
            if card is None:
                print(f"Waiting for 38 GiB free for {job['name']}: {snapshot}", flush=True)
                time.sleep(60)
                continue
            time.sleep(3)
            confirmed = {gpu["index"]: gpu for gpu in gpu_snapshot()}.get(card)
            if confirmed is None or confirmed["free_mib"] < 38 * 1024:
                card = None

        environment = dict(os.environ)
        environment["CUDA_VISIBLE_DEVICES"] = str(card)
        environment["PYTHONUNBUFFERED"] = "1"
        log_path = log_dir / f"{job['name']}.log"
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n=== start {time.strftime('%Y-%m-%d %H:%M:%S')} GPU={card} ===\n")
            log.flush()
            print(f"Running {job['name']} on GPU {card}", flush=True)
            process = subprocess.Popen(argv, cwd=ROOT, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT)
            return_code = process.wait()
        if return_code != 0 or not complete(target, expected):
            raise RuntimeError(f"Early judge failed: {job['name']}; see {log_path}")
        print(f"Completed {job['name']}", flush=True)


def main() -> None:
    config_path = ROOT / "configs/main_experiment_strategy.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = config["data"]["expected_eval_items"]
    early_config_path = ROOT / "configs/main_experiment_early_strategy.json"
    early_config = json.loads(early_config_path.read_text(encoding="utf-8"))
    early_plan = json.loads((ROOT / "artifacts/main_strategy_plan_early_repeat_0.json").read_text(encoding="utf-8"))
    if early_plan.get("config_hash") != hash_object(early_config):
        raise ValueError("Early plan belongs to a different frozen configuration")
    generation_jobs = [job for job in early_plan["jobs"] if job["phase"] == "generate"]
    judge_jobs = [job for job in early_plan["jobs"] if job["phase"] == "judge"]
    if len(generation_jobs) != 9 or len(judge_jobs) != 9:
        raise ValueError("Expected nine early generation and nine Qwen3-14B judge jobs")

    while True:
        pending = []
        for job in generation_jobs:
            argv = job["argv"]
            generation = Path(argv[argv.index("--output-dir") + 1])
            if not complete(generation, expected):
                pending.append(job["name"])
        if not pending:
            break
        print(f"Waiting for {len(pending)} early generation cells: {', '.join(pending)}", flush=True)
        time.sleep(60)

    run_early_judges(judge_jobs, expected)

    status_path = OUTPUT / "supervisor/main_status.json"
    state = json.loads(status_path.read_text(encoding="utf-8"))
    if state.get("config_hash") != hash_object(config):
        raise ValueError("Main supervisor status belongs to a different frozen config")
    if state.get("status") == "completed":
        print("Main experiment is already complete", flush=True)
        return

    log_path = OUTPUT / "supervisor/main_resume_after_early.log"
    command = [config["python"], "-u", str(ROOT / "scripts/main_supervisor.py"),
               "--config", str(config_path), "--poll-seconds", "60", "--repeat-ids", "0,1,2"]
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    (OUTPUT / "supervisor/main_resume_after_early.pid").write_text(f"{process.pid}\n", encoding="ascii")
    print(f"Resumed main supervisor with PID {process.pid}", flush=True)


if __name__ == "__main__":
    main()
