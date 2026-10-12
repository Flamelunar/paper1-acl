#!/usr/bin/env python3
"""Persistent, serial training supervisor with live GPU admission checks."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_main_experiment import build_plan
from utils.artifacts import hash_object, write_json
from utils.distributed_launch import single_host_ddp_command

TRAIN_GPU_CANDIDATES = (0, 1, 4)
TRAIN_MIN_FREE_MIB = 30 * 1024
TRAIN_MAX_UTILIZATION = 75


def gpu_snapshot() -> list[dict[str, int]]:
    command = ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
               "--format=csv,noheader,nounits"]
    raw = subprocess.run(command, check=True, text=True, capture_output=True).stdout
    result = []
    for line in raw.splitlines():
        index, free, utilization = (int(x.strip()) for x in line.split(","))
        result.append({"index": index, "free_mib": free, "utilization_percent": utilization})
    return result


def choose_gpus(job_name: str, snapshot: list[dict[str, int]]) -> list[int] | None:
    candidates = [gpu for gpu in snapshot
                 if gpu["index"] in TRAIN_GPU_CANDIDATES
                 and gpu["free_mib"] >= TRAIN_MIN_FREE_MIB
                 and gpu["utilization_percent"] <= TRAIN_MAX_UTILIZATION]
    if not candidates:
        return None
    selected = min(candidates, key=lambda gpu: (
        gpu["utilization_percent"], -gpu["free_mib"], gpu["index"]))
    return [selected["index"]]


def process_argv(pid: int) -> list[str] | None:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except FileNotFoundError:
        return None
    if not raw:
        return None
    return [part.decode(errors="replace") for part in raw.split(b"\0") if part]


def finished_checkpoint(project: Path, job_name: str, args: list[str]) -> bool:
    output = project / args[args.index("--merged-output") + 1]
    expected = "standard_grpo" if job_name.endswith("-grpo") else args[args.index("--task") + 1]
    contract_file = output / "training_contract.json"
    if not contract_file.is_file() or not (output / "config.json").is_file() or not (output / "tokenizer_config.json").is_file():
        return False
    if not any(output.glob("*.safetensors")):
        return False
    contract = json.loads(contract_file.read_text(encoding="utf-8"))
    if contract.get("task") != expected:
        raise ValueError(f"Existing merged checkpoint has wrong task: {output}")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/main_experiment.json")
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    if args.poll_seconds < 5:
        raise ValueError("poll-seconds must be at least 5")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    project = Path(cfg["project_root"])
    result_root = Path(cfg["outputs_root"])
    control = result_root / "supervisor"
    log_dir = control / "logs" / "train"
    log_dir.mkdir(parents=True, exist_ok=True)
    lock = (control / "train.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config_hash = hash_object(cfg)
    plan_path = project / cfg.get("plan_path", "artifacts/main_plan.json")
    plan = build_plan(cfg, project / "configs" / args.config.name, plan_path)
    jobs = [job for job in plan["jobs"] if job["phase"] == "train"]
    status_path = control / "train_status.json"
    if status_path.exists():
        state = json.loads(status_path.read_text(encoding="utf-8"))
        if state.get("config_hash") != config_hash:
            raise ValueError("Training configuration changed; choose a new results directory")
    else:
        state = {"config_hash": config_hash, "project_root": str(project),
                 "status": "running", "started_at": time.time(), "jobs": {}}
    write_json(control / "train_plan.json", {"config_hash": config_hash,
        "jobs": [{"name": j["name"], "argv": j["argv"]} for j in jobs]})
    for job in jobs:
        name, argv = job["name"], list(job["argv"])
        prior = state["jobs"].get(name, {})
        if finished_checkpoint(project, name, argv):
            state["jobs"][name] = {**prior, "status": "completed", "verified_at": time.time()}
            write_json(status_path, state)
            continue
        if prior.get("status") == "running":
            pid, expected_argv = prior.get("pid"), prior.get("argv")
            if not isinstance(pid, int) or not isinstance(expected_argv, list):
                raise RuntimeError(f"Cannot safely reattach to recorded training job: {name}")
            actual_argv = process_argv(pid)
            if actual_argv is None:
                raise RuntimeError(f"Training PID {pid} is missing and has no verified checkpoint: {name}")
            if actual_argv != expected_argv:
                raise RuntimeError(f"PID {pid} no longer matches recorded training job: {name}")
            state.update(status="reattaching", waiting_job=name, last_checked_at=time.time())
            write_json(status_path, state)
            while True:
                actual_argv = process_argv(pid)
                if actual_argv is None:
                    break
                if actual_argv != expected_argv:
                    raise RuntimeError(f"PID {pid} was reused while awaiting training job: {name}")
                state.update(status="reattaching", waiting_job=name, last_checked_at=time.time())
                write_json(status_path, state)
                time.sleep(min(args.poll_seconds, 30))
            if not finished_checkpoint(project, name, argv):
                state["jobs"][name]["status"] = "failed"
                state.update(status="failed", waiting_job=None, last_checked_at=time.time())
                write_json(status_path, state)
                raise RuntimeError(f"Reattached training ended without a verified checkpoint: {name}")
            state["jobs"][name].update(status="completed", return_code=0,
                                        finished_at=time.time(), reattached=True)
            state.update(status="running", waiting_job=None, last_checked_at=time.time())
            write_json(status_path, state)
            continue
        if prior.get("status") == "failed":
            raise RuntimeError(f"Job {name} failed; inspect and resolve it before restarting the supervisor")
        while True:
            snapshot = gpu_snapshot()
            chosen = choose_gpus(name, snapshot)
            if chosen:
                break
            state.update(status="waiting_for_gpu", waiting_job=name,
                         last_gpu_snapshot=snapshot, last_checked_at=time.time())
            write_json(status_path, state)
            time.sleep(args.poll_seconds)
        state.update(status="running", waiting_job=None,
                     last_gpu_snapshot=snapshot, last_checked_at=time.time())
        if len(chosen) == 2:
            index = argv.index("--grad-accum") + 1
            argv[index] = "4"  # global batch 2 GPUs * batch 1 * accumulation 4 = 8
            argv = single_host_ddp_command(cfg["python"], argv[1:], processes=2)
        environment = dict(os.environ)
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in chosen)
        environment["PYTHONUNBUFFERED"] = "1"
        log_path = log_dir / f"{name}.log"
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"\n=== start {time.strftime('%Y-%m-%d %H:%M:%S')} GPU={chosen} ===\n")
            handle.flush()
            child = subprocess.Popen(argv, cwd=project, env=environment, stdout=handle, stderr=subprocess.STDOUT)
            state["jobs"][name] = {"status": "running", "pid": child.pid, "gpu_indices": chosen,
                "argv": argv, "log": str(log_path), "started_at": time.time(),
                "starting_gpu_snapshot": snapshot}
            write_json(status_path, state)
            return_code = child.wait()
        state["jobs"][name]["return_code"] = return_code
        state["jobs"][name]["finished_at"] = time.time()
        if return_code != 0 or not finished_checkpoint(project, name, job["argv"]):
            state["jobs"][name]["status"] = "failed"
            state["status"] = "failed"
            write_json(status_path, state)
            raise RuntimeError(f"Training failed or checkpoint incomplete: {name}; see {log_path}")
        state["jobs"][name]["status"] = "completed"
        write_json(status_path, state)
    state["status"] = "completed"
    state["finished_at"] = time.time()
    write_json(status_path, state)


if __name__ == "__main__":
    main()
