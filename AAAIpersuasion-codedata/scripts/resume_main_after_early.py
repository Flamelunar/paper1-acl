#!/usr/bin/env python3
"""Resume the full main supervisor after the early generation/judge cells finish."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata")
OUTPUT = Path("/app/hzj/liujianjian/ljj-1-paper/AAAI_main_results_strategy_v2")
BACKBONES = ("qwen25", "llama31", "gemma2")
METHODS = ("zero_shot", "ma2p", "ours")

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


def main() -> None:
    config_path = ROOT / "configs/main_experiment_strategy.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    expected = config["data"]["expected_eval_items"]
    while True:
        pending = []
        for backbone in BACKBONES:
            for method in METHODS:
                generation = OUTPUT / "generation" / backbone / method / "repeat-0"
                judge = OUTPUT / "judges" / "qwen3_14b" / backbone / method / "repeat-0"
                if not complete(generation, expected) or not complete(judge, expected):
                    pending.append(f"{backbone}/{method}")
        if not pending:
            break
        print(f"Waiting for {len(pending)} early generation/judge cells: {', '.join(pending)}", flush=True)
        time.sleep(60)

    status_path = OUTPUT / "supervisor/main_status.json"
    state = json.loads(status_path.read_text(encoding="utf-8"))
    if state.get("config_hash") != hash_object(config):
        raise ValueError("Main supervisor status belongs to a different frozen config")
    if state.get("status") == "completed":
        print("Main experiment is already complete", flush=True)
        return

    log_path = OUTPUT / "supervisor/main_resume_after_early.log"
    command = [config["python"], "-u", str(ROOT / "scripts/main_supervisor.py"),
               "--config", str(config_path), "--poll-seconds", "60", "--repeat-ids", "0"]
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    (OUTPUT / "supervisor/main_resume_after_early.pid").write_text(f"{process.pid}\n", encoding="ascii")
    print(f"Resumed main supervisor with PID {process.pid}", flush=True)


if __name__ == "__main__":
    main()
