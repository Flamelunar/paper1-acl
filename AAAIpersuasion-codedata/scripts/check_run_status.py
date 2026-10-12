#!/usr/bin/env python3
"""Read live handles and write a compact supervision record; never launch jobs."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def handle(pid: int) -> dict:
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text().rsplit(") ", 1)[1].split()
        return {"pid": pid, "live": stat[0] not in ("Z", "X"), "process_state": stat[0]}
    except FileNotFoundError:
        return {"pid": pid, "live": False, "process_state": "missing"}


def supervisors(name: str) -> list[dict]:
    pattern = rf"python( -u)? scripts/{name}\.py( |$)"
    result = subprocess.run(["pgrep", "-f", pattern], capture_output=True, text=True)
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr)
    found = []
    for value in result.stdout.split():
        pid = int(value)
        try:
            argv = (Path("/proc") / value / "cmdline").read_bytes().decode().split("\0")
        except FileNotFoundError:
            continue
        # A launcher shell can contain the Python command text; it is not the
        # supervisor handle and must not hide a missing Python child.
        if (argv and re.fullmatch(r"python(\d+(\.\d+)*)?", Path(argv[0]).name)
                and (Path("/proc") / value / "cwd").resolve() == ROOT.resolve()):
            found.append(handle(pid))
    return found


def progress(job: dict) -> dict:
    result = {}
    logfile = Path(job["log"])
    if not logfile.is_file():
        return {"startup_stage": "log_not_created_yet"}
    with logfile.open("rb") as stream:
        stream.seek(max(0, logfile.stat().st_size - 65536))
        text = stream.read().decode("utf-8", errors="replace")
    argv = job["argv"]
    def option(name, default=None):
        return argv[argv.index(name)+1] if name in argv else default
    if "--max-steps" in argv:
        total = int(option("--max-steps"))
    else:
        contract_path = ROOT / option("--output-dir") / "training_contract.json"
        if not contract_path.is_file():
            return {"startup_stage": "preparing_training_data; contract_not_created_yet"}
        contract = json.loads(contract_path.read_text())
        effective_batch = int(option("--batch-size")) * int(option("--grad-accum")) * len(job["gpu_indices"])
        total = math.ceil(math.ceil(contract["samples"] / effective_batch) * float(option("--epochs")))
    matches = re.findall(rf"(\d+)/{total} \[([^\]]+)\]", text)
    if matches:
        result.update(step=int(matches[-1][0]), total_steps=total, log_progress=matches[-1][1])
    for key in ("loss", "eval_loss"):
        values = re.findall(rf"['\"]{key}['\"]:\s*['\"]?([\d.eE+\-]+)", text)
        if values:
            result[key] = float(values[-1])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/main_experiment.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = Path(config["outputs_root"])
    control = output / "supervisor"
    train = json.loads((control / "train_status.json").read_text())
    main_state = json.loads((control / "main_status.json").read_text())
    plan = json.loads((ROOT / "artifacts/main_plan.json").read_text())
    if not train["config_hash"] == main_state["config_hash"] == plan["config_hash"]:
        raise ValueError("Supervisor and plan hashes differ")
    raw = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free,memory.total,utilization.gpu",
                          "--format=csv,noheader,nounits"], text=True, capture_output=True, check=True).stdout
    gpus = []
    for line in raw.splitlines():
        index, free, total, utilization = (int(v.strip()) for v in line.split(","))
        gpus.append({"index": index, "free_mib": free, "total_mib": total, "utilization_percent": utilization})
    live = {name: supervisors(name) for name in ("train_supervisor", "main_supervisor")}
    active = []
    for name, job in train["jobs"].items():
        if job.get("status") == "running":
            active.append({"name": name, **handle(job["pid"]), "gpu_indices": job["gpu_indices"], **progress(job)})
    for name, job in main_state["jobs"].items():
        if job.get("status") == "running":
            active.append({"name": name, "phase": job["phase"], **handle(job["pid"]), "gpu_indices": job["gpu_indices"]})
    issues = [f"Recorded task handle is not live: {job['name']}" for job in active if not job["live"]]
    if train["status"] == "failed":
        issues.append("Training is marked failed; inspect its recorded job and log")
    if main_state["status"] in ("failed", "blocked_by_training"):
        issues.append("Main experiment is stopped by a recorded failure")
    if train["status"] not in ("completed", "failed") and not any(item["live"] for item in live["train_supervisor"]):
        issues.append("Training supervisor is missing")
    if main_state["status"] not in ("completed", "failed", "blocked_by_training") and not any(item["live"] for item in live["main_supervisor"]):
        issues.append("Main supervisor is missing")
    jobs = [job for job in plan["jobs"] if job["phase"] == "train"]
    completed = sum(job.get("status") == "completed" for job in train["jobs"].values())
    maintenance = []
    reload_handle = None
    reload_status_path = control / "maintenance/controller_reload_status.json"
    if reload_status_path.is_file():
        reload_status = json.loads(reload_status_path.read_text(encoding="utf-8"))
        if reload_status["config_hash"] != train["config_hash"]:
            raise ValueError("Controller reload uses a different configuration")
        reload_handle = {**handle(reload_status["pid"]), "status": reload_status["status"],
                         "waiting_job": reload_status.get("waiting_job")}
        if reload_status["status"] == "failed":
            issues.append(f"Controller reload failed: {reload_status.get('error')}")
        elif reload_status["status"] != "completed":
            if not reload_handle["live"]:
                issues.append("Controller reload monitor handle is missing")
            else:
                maintenance.append(f"一次性安全接续进程 PID {reload_handle['pid']} 存活，状态 {reload_handle['status']}；现有训练作业继续运行。")
    ddp_deployment = control / "verification/grpo_ddp_runtime/deployment.json"
    if ddp_deployment.is_file():
        deployment = json.loads(ddp_deployment.read_text(encoding="utf-8"))
        if deployment.get("reload_required_at_safe_boundary") and not deployment.get("running_supervisor_loaded_fix"):
            maintenance.append("双卡 loopback 启动修复已部署；现有训练监督器仍需在无活动训练的安全边界加载，不能直接中断当前 SFT。")
    report = {"checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "train_status": train["status"], "completed_training_jobs": completed,
              "planned_training_jobs": len(jobs), "main_status": main_state["status"],
              "supervisors": live, "active_jobs": active, "gpus": gpus,
              "waiting_job": train.get("waiting_job") or main_state.get("waiting_job"),
              "issues": issues, "config_hash": plan["config_hash"], "outputs_root": str(output),
              "enabled_judges": list(config["judges"]), "plan_counts": plan["counts"],
              "pending_maintenance": maintenance, "controller_reload": reload_handle}
    (control / "current_health.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    lines = ["# AAAI 主实验监督记录", "", f"核对时间：{report['checked_at']}", "",
             f"训练完成 **{completed}/{len(jobs)}**；训练状态 `{train['status']}`；主实验状态 `{main_state['status']}`。", "",
             "本文件由只读核对脚本生成；不会启动、重启或停止任何训练、生成或评估进程。", "",
             "| 训练任务 | 状态 |", "| --- | --- |"]
    for job in jobs:
        lines.append(f"| {job['name']} | {train['jobs'].get(job['name'], {}).get('status', 'pending')} |")
    lines.extend(["", "## 正在运行", ""])
    for job in active:
        description = f"- `{job['name']}`，PID `{job['pid']}`，物理卡 `{job['gpu_indices']}`，进程存活 `{job['live']}`"
        if "step" in job:
            description += f"，训练步数 `{job['step']}/{job['total_steps']}`，进度条 `{job['log_progress']}`"
        if "loss" in job:
            description += f"，最近训练损失 `{job['loss']}`"
        if "eval_loss" in job:
            description += f"，最近验证损失 `{job['eval_loss']}`"
        if "startup_stage" in job:
            description += f"，启动阶段 `{job['startup_stage']}`"
        lines.append(description + "。")
    lines.extend(["", "## GPU 实测", "", "| 物理卡 | 空闲 GiB | 利用率 |", "| --- | ---: | ---: |"])
    lines.extend(f"| {gpu['index']} | {gpu['free_mib']/1024:.1f} | {gpu['utilization_percent']}% |" for gpu in gpus)
    lines.extend(["", "资源门槛沿用执行计划：SFT 卡 4 ≥42 GiB 空闲；GRPO 单卡 4 ≥58 GiB，或卡 4 与另一卡各 ≥42 GiB。生成阶段要求角色分卡，Persuader+Persuadee ≥48 GiB、裁判 ≥38 GiB、世界模型 ≥28 GiB。不满足时监督器等待，不停止已有任务。", "",
                  "## 当前成果与后续验收", "",
                  "- 固定三骨干、六种 World-Model 方法、500 场景和三个重复；只有 Qwen3-14B 本地评估器启用，API 评估暂不调用。",
                  "- GRPO 的 Gemma 模板/BOS 与跨阶段预取问题已修复；CPU 回归及六步真实 Trainer 验证见 `AAAI_main_results_qwen3_14b/supervisor/verification/grpo_prompt_fix/`。",
                  "- 最终表格将写入 `AAAI_main_results_qwen3_14b/tables/`，包含 Markdown、LaTeX、CSV、PDF、SVG 和 PNG；统计均取自同一个已核验的聚合结果。",
                  "- 排版预览只位于 `supervisor/verification/paper_table_preview/`，显示缺失值；不能作为实验分数或已完成结果。",
                  "- 整体目标只有在所有训练、54 个生成任务、54 个本地裁判任务和表格产物核验通过后才算完成。", "",
                  "## 本次核对异常", ""])
    lines.extend([f"- {issue}" for issue in issues] if issues else ["未发现已退出的本轮监督器或活动任务进程。"])
    if maintenance:
        lines.extend(["", "## 待执行的安全接续", "", *[f"- {note}" for note in maintenance]])
    destination = ROOT.parent / "SUPERVISION_LATEST.md"
    destination.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
