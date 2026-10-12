#!/usr/bin/env python3
"""Generate one frozen evaluation cell. External judges use judge_dialogues.py."""
from __future__ import annotations
import argparse
from dataclasses import fields
import json
from pathlib import Path
from evaluation.revision_config import RevisionConfig, METHODS
from evaluation.modern_pipeline import run_modern_evaluation

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--world-model")
    p.add_argument("--persuader-model")
    p.add_argument("--persuadee-model")
    p.add_argument("--judge-model")
    p.add_argument("--progress-scorer-model")
    p.add_argument("--backbone")
    p.add_argument("--repeat-id", type=int)
    p.add_argument("--training-seed", type=int)
    for name in ("max_rounds", "root_actions", "reaction_samples", "max_depth", "future_actions", "max_candidate_tokens",
                 "max_plan_tokens", "max_reply_tokens", "max_score_tokens", "max_input_tokens", "wm_analysis_budget", "retry_limit", "expected_items"):
        p.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("proposer_temperature", "proposer_top_p", "world_model_temperature", "world_model_top_p", "persuadee_temperature", "persuadee_top_p"):
        p.add_argument("--" + name.replace("_", "-"), type=float)
    p.add_argument("--device")
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"))
    p.add_argument("--role-device", action="append", default=[], metavar="ROLE=DEVICE")
    p.add_argument("--model-manifest")
    p.add_argument("--require-model-manifest", action="store_true", default=None)
    p.add_argument("--ma2p-root")
    p.add_argument("--ma2p-kb")
    p.add_argument("--allow-partial", action="store_true", default=None)
    p.add_argument("--no-resume", action="store_true")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    raw = json.loads(a.config.read_text(encoding="utf-8")) if a.config else None
    cfg = RevisionConfig.from_experiment(raw) if raw else RevisionConfig()
    for f in fields(cfg):
        value = getattr(a, f.name, None)
        if value is not None:
            setattr(cfg, f.name, value)
    if raw and cfg.training_seed is None and cfg.method not in {"zero_shot", "ma2p", "base_wm", "best_of_b"}:
        cfg.training_seed = raw["training"]["seed"]
    cfg.resume = not a.no_resume
    for pair in a.role_device:
        role, device = pair.split("=", 1)
        cfg.role_devices[role] = device
    for attr in ("world_model", "persuader_model", "persuadee_model", "judge_model", "progress_scorer_model", "model_manifest", "ma2p_root", "ma2p_kb"):
        value = getattr(cfg, attr)
        if value and not Path(value).is_absolute():
            setattr(cfg, attr, str(ROOT / value))
    source = a.input or (Path(raw["data"]["eval"]) if raw else ROOT / "data/eval/CToMPersu_top5_balanced_500.json")
    result = run_modern_evaluation(source, a.output_dir, cfg)
    print(json.dumps({k: result[k] for k in ("result_path", "summary_path", "processed")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
