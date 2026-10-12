#!/usr/bin/env python3
"""Start ready GRPO-only controls in SFT-created GPU gaps.

The main controller waits for every SFT before starting its training supervisor.
This waiter starts a base-initialized GRPO-only job after its matching SFT card is
released, then records the exact argv/PID so the normal supervisor can adopt it.
"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_main_experiment import build_plan
from utils.artifacts import hash_object

GPU_CANDIDATES = (0, 1, 4)
MIN_FREE_MIB = 30 * 1024
MAX_UTILIZATION = 75
MIN_REMAINING_SFT_STEPS = 300
BACKBONES = ("qwen25", "llama31", "gemma2")


def gpu_snapshot() -> list[dict[str, int]]:
    command = ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
               "--format=csv,noheader,nounits"]
    output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    return [{"index": int(i), "free_mib": int(f), "utilization_percent": int(u)}
            for i, f, u in (row.split(",") for row in output.splitlines())]


def process_argv(pid: int) -> list[str] | None:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except FileNotFoundError:
        return None
    return [part.decode(errors="replace") for part in raw.split(b"\0") if part]


def merged_sft_ready(project: Path, backbone: str, train_hash: str) -> bool:
    output = project / "runs/main_strategy_baselines_v4_20261007" / backbone / "structured_strategy_merged"
    required = (output / "training_contract.json", output / "config.json", output / "tokenizer_config.json")
    if not all(path.is_file() for path in required) or not any(output.glob("*.safetensors")):
        return False
    contract = json.loads(required[0].read_text(encoding="utf-8"))
    return (contract.get("task") == "structured_strategy"
            and contract.get("train_file_sha256") == train_hash)


def checkpoint_ready(project: Path, argv: list[str]) -> bool:
    output = project / argv[argv.index("--merged-output") + 1]
    contract_path = output / "training_contract.json"
    if not (contract_path.is_file() and (output / "config.json").is_file()
            and (output / "tokenizer_config.json").is_file()
            and any(output.glob("*.safetensors"))):
        return False
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    return (contract.get("task") == "standard_grpo"
            and contract.get("max_steps") is None
            and contract.get("epochs") == 1
            and contract.get("num_generations") == 8
            and contract.get("max_completion_length") == 512
            and contract.get("reward_family") == "generic_baseline_task_match"
            and contract.get("pmm_reward") is False
            and contract.get("progressive_compression") is False)


def write_state(path: Path, state: dict[str, Any]) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: launch_early_grpo_only.py CONFIG POLL_SECONDS")
    config_path = Path(sys.argv[1]).resolve()
    poll_seconds = int(sys.argv[2])
    if poll_seconds < 5:
        raise ValueError("poll interval must be at least five seconds")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg["data"]["expected_eval_items"] != 249 or cfg["training"].get("grpo_units") != "epochs" \
            or cfg["training"].get("grpo_epochs") != 1:
        raise ValueError("Unexpected frozen 249-scenario / one-epoch experiment configuration")

    project = Path(cfg["project_root"])
    control = Path(cfg["outputs_root"]) / "supervisor"
    sft_status_path = control / "sft_stage_status.json"
    train_status_path = control / "train_status.json"
    lock_path = control / "early_grpo.lock"
    log_dir = control / "logs" / "train"
    log_dir.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        config_hash = hash_object(cfg)
        plan = build_plan(cfg, config_path)
        commands = {job["name"]: job["argv"] for job in plan["jobs"]
                    if job["phase"] == "train" and job["name"].endswith("-grpo")}
        expected_train_hash = json.loads((project / cfg["data"]["revision_dir"] / "manifest.json").read_text())
        expected_train_hash = expected_train_hash["files"]["structured_strategy_train.jsonl"]["sha256"]

        print("early GRPO-only waiter active; waiting for a released SFT GPU", flush=True)
        while True:
            orchestration_path = control / "orchestration_status.json"
            if orchestration_path.is_file():
                orchestration = json.loads(orchestration_path.read_text(encoding="utf-8"))
                if orchestration.get("status") not in {"waiting_for_sft", "waiting_for_gpu"}:
                    return

            sft_state = json.loads(sft_status_path.read_text(encoding="utf-8"))
            jobs_by_model = {name.split("-", 1)[0]: job for name, job in sft_state["jobs"].items()}
            active_remaining = []
            released = set()
            for backbone, job in jobs_by_model.items():
                pid = job.get("pid")
                alive = isinstance(pid, int) and process_argv(pid) is not None
                if merged_sft_ready(project, backbone, expected_train_hash):
                    if not alive:
                        released.add(backbone)
                elif alive:
                    log_path = Path(job["log"])
                    text = log_path.read_text(errors="replace") if log_path.is_file() else ""
                    matches = re.findall(r"(\d+)/1419", text)
                    step = int(matches[-1]) if matches else 0
                    remaining = 1419 - step
                    if remaining >= MIN_REMAINING_SFT_STEPS:
                        active_remaining.append((backbone, remaining))

            if not active_remaining:
                return

            state = json.loads(train_status_path.read_text(encoding="utf-8")) if train_status_path.is_file() else {
                "config_hash": config_hash, "project_root": str(project), "status": "running",
                "started_at": time.time(), "jobs": {}}
            if state.get("config_hash") != config_hash:
                raise ValueError("An incompatible training supervisor already owns this result directory")
            if state.get("status") in {"completed", "failed"}:
                return

            active_sft_gpus = {job.get("gpu_indices", [None])[0] for model, job in jobs_by_model.items()
                               if model not in released and isinstance(job.get("gpu_indices"), list)}
            reserved = {gpu for job in state.get("jobs", {}).values()
                        if job.get("status") in {"running", "reattaching"}
                        for gpu in job.get("gpu_indices", []) if isinstance(gpu, int)}
            available = [gpu for gpu in gpu_snapshot()
                         if gpu["index"] in GPU_CANDIDATES and gpu["index"] not in active_sft_gpus
                         and gpu["index"] not in reserved and gpu["free_mib"] >= MIN_FREE_MIB
                         and gpu["utilization_percent"] <= MAX_UTILIZATION]
            available.sort(key=lambda gpu: (gpu["utilization_percent"], -gpu["free_mib"], gpu["index"]))

            for backbone in BACKBONES:
                if backbone not in released:
                    continue
                name = f"{backbone}-grpo_only-grpo"
                if name in state.get("jobs", {}):
                    continue
                if checkpoint_ready(project, commands[name]):
                    state.setdefault("jobs", {})[name] = {"status": "completed", "verified_at": time.time()}
                    write_state(train_status_path, state)
                    continue
                if not available:
                    break

                gpu = available.pop(0)
                argv = list(commands[name])
                environment = dict(os.environ)
                environment.pop("CUDA_VISIBLE_DEVICES", None)
                environment["CUDA_VISIBLE_DEVICES"] = str(gpu["index"])
                environment["PYTHONUNBUFFERED"] = "1"
                log_path = log_dir / f"{name}-early.log"
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"\n=== early GRPO-only start {time.strftime('%Y-%m-%d %H:%M:%S')} GPU=[{gpu['index']}] ===\n")
                    log.flush()
                    child = subprocess.Popen(argv, cwd=project, env=environment, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                state.setdefault("jobs", {})[name] = {
                    "status": "running", "pid": child.pid, "gpu_indices": [gpu["index"]], "argv": argv,
                    "log": str(log_path), "started_at": time.time(), "early_gap_launch": True,
                    "starting_gpu_snapshot": gpu_snapshot()}
                state.update(status="running", waiting_job=None, last_checked_at=time.time())
                write_state(train_status_path, state)
                print(f"started {name} on GPU {gpu['index']} pid={child.pid}", flush=True)
                break

            if len(released) == len(BACKBONES):
                return
            time.sleep(poll_seconds)


if __name__ == "__main__":
    main()
