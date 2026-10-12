from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from peft import PeftModel

from persuasion_imad.data import render_prompt, truncate_ids
from persuasion_imad.io import read_rows, write_json
from persuasion_imad.modeling import load_causal_model, load_tokenizer, seed_everything
from persuasion_imad.rewards import mean_breakdown, score_completion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate held-out plans and report reward components.")
    parser.add_argument("--base-model", default="/data1/liujianjian/model/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--test-file", default="data/processed/grpo_test.jsonl")
    parser.add_argument("--output", default="runs/evaluation.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-prompt-length", type=int, default=1728)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    tokenizer = load_tokenizer(args.adapter, padding_side="left")
    model = load_causal_model(args.base_model, precision=args.precision)
    model.resize_token_embeddings(len(tokenizer), mean_resizing=True)
    model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    rows = read_rows(args.test_file)
    if args.limit:
        rows = rows[: args.limit]
    results = []
    details = []
    with torch.inference_mode():
        for index, row in enumerate(rows, start=1):
            prompt_ids = tokenizer.encode(render_prompt(tokenizer, row["prompt"]), add_special_tokens=False)
            prompt_ids = truncate_ids(prompt_ids, args.max_prompt_length)
            input_ids = torch.tensor([prompt_ids], device=device)
            output = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            completion = tokenizer.decode(output[0, input_ids.shape[1] :], skip_special_tokens=False)
            detail = score_completion(
                completion,
                row,
                tokenizer=tokenizer,
                token_limit=args.max_new_tokens,
                structure_weight=0.03,
            )
            details.append(detail)
            results.append({"item_id": row["item_id"], "completion": completion, "scores": asdict(detail)})
            if index % 25 == 0:
                print(f"evaluated {index}/{len(rows)}")
    by_stage = {}
    for stage in sorted({row["stage"] for row in rows}):
        stage_details = [detail for detail, row in zip(details, rows) if row["stage"] == stage]
        by_stage[stage] = mean_breakdown(stage_details)
    macro = {}
    if by_stage:
        for key in next(iter(by_stage.values())):
            macro[key] = sum(stage[key] for stage in by_stage.values()) / len(by_stage)
    report = {"summary": mean_breakdown(details), "macro_by_stage": macro, "by_stage": by_stage, "predictions": results}
    write_json(args.output, report)
    print(json.dumps({key: report[key] for key in ("summary", "macro_by_stage", "by_stage")}, indent=2))


if __name__ == "__main__":
    main()
