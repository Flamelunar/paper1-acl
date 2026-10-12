#!/usr/bin/env python3
"""Evaluate PMM with local HuggingFace checkpoints only (no API/network)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.pipeline import EvaluationConfig, run_evaluation


DEFAULT_INPUT = Path(__file__).resolve().parent / "data" / "eval" / "CToMPersu_top5_balanced_500.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the PMM closed-loop, local-model evaluation protocol.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="500-dialogue cross-domain JSON/JSONL benchmark (default: final balanced CToMPersu 500; test_500 schema is also accepted).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--world-model", required=True, help="Local HF PMM/world-model checkpoint.")
    parser.add_argument("--persuader-model", required=True, help="Local HF persuader checkpoint.")
    parser.add_argument("--persuadee-model", required=True, help="Local HF persuadee checkpoint.")
    parser.add_argument("--judge-model", required=True, help="Local HF judge checkpoint; strict success and quality use this model.")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-plan-tokens", type=int, default=384)
    parser.add_argument("--max-reply-tokens", type=int, default=384)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--bertscore-model", default=None, help="Optional local HF encoder for Eq. 18 BERT-F1* (local_files_only).")
    parser.add_argument("--semscore-model", default=None, help="Optional local HF encoder for Eq. 19 SemScore* (local_files_only).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "cuda:0"), default="auto")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--no-resume", action="store_true", help="Refuse reuse of an existing results.jsonl; use a new output directory for a fresh run.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = EvaluationConfig(world_model=args.world_model, persuader_model=args.persuader_model, persuadee_model=args.persuadee_model,
                              judge_model=args.judge_model, max_rounds=args.max_rounds, max_plan_tokens=args.max_plan_tokens,
                              max_reply_tokens=args.max_reply_tokens, device=args.device, precision=args.precision,
                              max_input_tokens=args.max_input_tokens, bertscore_model=args.bertscore_model,
                              semscore_model=args.semscore_model, resume=not args.no_resume)
    result = run_evaluation(args.input, args.output_dir, config)
    print(json.dumps({key: result[key] for key in ("result_path", "summary_path", "processed")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
