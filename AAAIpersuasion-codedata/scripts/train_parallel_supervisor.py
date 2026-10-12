#!/usr/bin/env python3
"""Schedule independent GRPO baselines across currently eligible GPUs."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_main_experiment import build_plan
from utils.artifacts import hash_object, write_json

TRAIN_GPU_CANDIDATES = (0, 1, 4)
TRAIN_MIN_FREE_MIB = 30 * 1024
TRAIN_SHARED_MIN_FREE_MIB = 45 * 1024
TRAIN_MAX_UTILIZATION = 75
MAX_JOBS_PER_GPU = 1
MAX_PARALLEL_TRAIN_JOBS = 3
MAX_RESTARTS = 3


def gpu_snapshot() -> list[dict[str, int]]:
    command = ["nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu",
               "--format=csv,noheader,nounits"]
    raw = subprocess.run(command, check=True, text=True, capture_output=True).stdout
    return [{"index": int(index), "free_mib": int(free),
             "utilization_percent": int(utilization)}
            for index, free, utilization in
            (line.split(",") for line in raw.splitlines())]


def choose_gpu(snapshot: list[dict[str, int]], reservations: dict[int, int]) -> int | None:
    candidates = []
    for gpu in snapshot:
        count = reservations.get(gpu["index"], 0)
        min_free = TRAIN_SHARED_MIN_FREE_MIB if count == 1 else TRAIN_MIN_FREE_MIB
        if (gpu["index"] in TRAIN_GPU_CANDIDATES
                and count < MAX_JOBS_PER_GPU
                and gpu["free_mib"] >= min_free
                and gpu["utilization_percent"] <= TRAIN_MAX_UTILIZATION):
            candidates.append(gpu)
    if not candidates:
        return None
    selected = min(candidates, key=lambda gpu: (
        gpu["utilization_percent"], -gpu["free_mib"], gpu["index"]))
    return selected["index"]


def process_argv(pid: int) -> list[str] | None:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except FileNotFoundError:
        return None
    if not raw:
        return None
    return [part.decode(errors="replace") for part in raw.split(b"\0") if part]


def finished_checkpoint(project: Path, job_name: str, argv: list[str]) -> bool:
    output = project / argv[argv.index("--merged-output") + 1]
    expected = "standard_grpo" if job_name.endswith("-grpo") else argv[argv.index("--task") + 1]
    contract_path = output / "training_contract.json"
    if not (contract_path.is_file() and (output / "config.json").is_file()
            and (output / "tokenizer_config.json").is_file()
            and any(output.glob("*.safetensors"))):
        return False
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if contract.get("task") != expected:
        raise ValueError(f"Existing merged checkpoint has wrong task: {output}")
    return True


def latest_training_checkpoint(project: Path, argv: list[str]) -> str | None:
    output = project / argv[argv.index("--output-dir") + 1]
    checkpoints = []
    for path in output.glob("checkpoint-*"):
        try:
            step = int(path.name.removeprefix("checkpoint-"))
        except ValueError:
            continue
        if path.is_dir() and (path / "trainer_state.json").is_file():
            checkpoints.append((step, path))
    return str(max(checkpoints)[1]) if checkpoints else None


def snapshot_candidate(snapshot: list[dict[str, int]], gpu_index: int,
                       existing_jobs: int = 0) -> bool:
    gpu = next((item for item in snapshot if item["index"] == gpu_index), None)
    min_free = TRAIN_SHARED_MIN_FREE_MIB if existing_jobs == 1 else TRAIN_MIN_FREE_MIB
    return bool(gpu and existing_jobs < MAX_JOBS_PER_GPU
                and gpu["free_mib"] >= min_free
                and gpu["utilization_percent"] <= TRAIN_MAX_UTILIZATION)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/main_experiment.json")
    parser.add_argument("--poll-seconds", type=int, default=10)
    args = parser.parse_args()
    if args.poll_seconds < 5:
        raise ValueError("poll-seconds must be at least 5")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    project = Path(cfg["project_root"])
    control = Path(cfg["outputs_root"]) / "supervisor"
    log_dir = control / "logs" / "train"
    log_dir.mkdir(parents=True, exist_ok=True)
    lock = (control / "train.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    config_hash = hash_object(cfg)
    plan_path = project / cfg.get("plan_path", "artifacts/main_plan.json")
    plan = build_plan(cfg, project / "configs" / args.config.name, plan_path)
    jobs = [job for job in plan["jobs"] if job["phase"] == "train"]
    status_path = control / "train_status.json"
    plan_status_path = control / "train_plan.json"
    write_json(plan_status_path, {"config_hash": config_hash,
        "jobs": [{"name": job["name"], "argv": job["argv"]} for job in jobs]})

    if status_path.exists():
        state = json.loads(status_path.read_text(encoding="utf-8"))
        if state.get("config_hash") != config_hash:
            raise ValueError("Training configuration changed; use a new results directory")
    else:
        state = {"config_hash": config_hash, "project_root": str(project),
                 "status": "running", "started_at": time.time(), "jobs": {}}

    argv_by_name = {job["name"]: list(job["argv"]) for job in jobs}
    while True:
        reservations: dict[int, int] = {}
        active: dict[str, int] = {}
        pending: list[str] = []
        failed: list[str] = []

        for name, argv in argv_by_name.items():
            prior = state["jobs"].get(name, {})
            prior_status = prior.get("status")
            if prior_status in {"running", "reattaching"}:
                pid, expected_argv = prior.get("pid"), prior.get("argv")
                if not isinstance(pid, int) or not isinstance(expected_argv, list):
                    raise RuntimeError(f"Cannot safely reattach to training job: {name}")
                actual_argv = process_argv(pid)
                if actual_argv is None:
                    if finished_checkpoint(project, name, argv):
                        state["jobs"][name].update(status="completed", return_code=0,
                                                   finished_at=time.time(), reattached=True)
                        continue
                    restart_count = int(prior.get("restart_count", 0))
                    if restart_count >= MAX_RESTARTS:
                        state["jobs"][name].update(status="failed", finished_at=time.time(),
                            failure="process missing after the automatic restart limit",
                            latest_checkpoint=latest_training_checkpoint(project, argv))
                        failed.append(name)
                    else:
                        state["jobs"][name].update(status="pending", restart_count=restart_count + 1,
                            interrupted_pid=pid, interrupted_at=time.time(),
                            latest_checkpoint=latest_training_checkpoint(project, argv),
                            resume_note="restarted from latest checkpoint when available")
                        pending.append(name)
                    continue
                if actual_argv != expected_argv:
                    raise RuntimeError(f"PID {pid} no longer matches recorded training job: {name}")
                cards = prior.get("gpu_indices", [])
                for card in cards:
                    if isinstance(card, int):
                        reservations[card] = reservations.get(card, 0) + 1
                active[name] = pid
                continue
            if finished_checkpoint(project, name, argv):
                if prior_status != "completed":
                    state["jobs"][name] = {**prior, "status": "completed",
                                           "verified_at": time.time()}
                continue
            if prior_status == "completed":
                state["jobs"][name].update(status="failed", finished_at=time.time(),
                                           failure="completed status has no verified checkpoint")
                failed.append(name)
                continue
            if prior_status == "failed":
                failed.append(name)
                continue
            if prior.get("status") == "interrupted":
                prior["status"] = "pending"
                pending.append(name)
                continue
            if prior.get("status") == "starting":
                raise RuntimeError(f"Training job needs inspection before scheduling: {name}")
            pending.append(name)

        if failed:
            state.update(status="failed", failed_jobs=failed,
                         waiting_job=None, last_checked_at=time.time())
            write_json(status_path, state)
            raise RuntimeError(f"Training jobs failed or lost their process: {failed}")

        snapshot = gpu_snapshot()
        while pending and len(active) < MAX_PARALLEL_TRAIN_JOBS:
            selected = choose_gpu(snapshot, reservations)
            if selected is None:
                break
            name = pending[0]
            argv = argv_by_name[name]
            existing_jobs = reservations.get(selected, 0)
            time.sleep(min(3, max(1, args.poll_seconds // 3)))
            confirmed = gpu_snapshot()
            if not snapshot_candidate(confirmed, selected, existing_jobs):
                snapshot = confirmed
                continue

            environment = dict(os.environ)
            environment.pop("CUDA_VISIBLE_DEVICES", None)
            environment["CUDA_VISIBLE_DEVICES"] = str(selected)
            environment["PYTHONUNBUFFERED"] = "1"
            log_path = log_dir / f"{name}.log"
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"\n=== start {time.strftime('%Y-%m-%d %H:%M:%S')} "
                             f"GPU=[{selected}] parallel ===\n")
                handle.flush()
                child = subprocess.Popen(argv, cwd=project, env=environment,
                                         stdout=handle, stderr=subprocess.STDOUT,
                                         start_new_session=True)
            try:
                job_state = dict(state["jobs"].get(name, {}))
                job_state.update(status="running", pid=child.pid, gpu_indices=[selected],
                    argv=argv, log=str(log_path), started_at=time.time(),
                    starting_gpu_snapshot=confirmed)
                state["jobs"][name] = job_state
                write_json(status_path, state)
            except Exception:
                child.terminate()
                child.wait(timeout=10)
                raise
            active[name] = child.pid
            reservations[selected] = existing_jobs + 1
            pending.pop(0)
            snapshot = gpu_snapshot()
            state.update(status="running", waiting_job=None,
                         last_gpu_snapshot=snapshot, last_checked_at=time.time())
            write_json(status_path, state)

        if not pending and not active:
            state.update(status="completed", waiting_job=None,
                         finished_at=time.time(), last_checked_at=time.time())
            write_json(status_path, state)
            return

        state.update(status="waiting_for_gpu" if pending and len(active) < MAX_PARALLEL_TRAIN_JOBS else "running",
                     waiting_job=pending[0] if pending else None,
                     last_gpu_snapshot=snapshot, last_checked_at=time.time())
        write_json(status_path, state)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
