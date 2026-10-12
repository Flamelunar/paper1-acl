#!/usr/bin/env python3
"""Fixed-budget GRPO control with a generic strategy-reference reward."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import re

from evaluation.revision_prompts import structured_strategy_prompt
from evaluation.revision_schema import STRUCTURED_STRATEGY_SCHEMA_VERSION, parse_structured_strategy

GRPO_TEMPERATURE = 1.0
GRPO_TOP_P = 0.92


def structured_strategy_format_reward(text: str) -> float:
    """Reward only a well-formed Analysis + Strategy completion."""
    return 1.0 if parse_structured_strategy(str(text)) is not None else 0.0


def structured_strategy_generic_reward(text: str, reference: str) -> float:
    """Combine schema validity with ordinary reference-strategy overlap."""
    prediction = parse_structured_strategy(str(text))
    target = parse_structured_strategy(str(reference))
    if prediction is None or target is None:
        return 0.0

    pred_text = " ".join(prediction["strategy"].values()).casefold()
    target_text = " ".join(target["strategy"].values()).casefold()
    pred_tokens = Counter(re.findall(r"[a-z0-9]+", pred_text))
    target_tokens = Counter(re.findall(r"[a-z0-9]+", target_text))
    overlap = sum((pred_tokens & target_tokens).values())
    precision = overlap / max(1, sum(pred_tokens.values()))
    recall = overlap / max(1, sum(target_tokens.values()))
    token_f1 = (2 * precision * recall / (precision + recall)
                if precision + recall else 0.0)
    stage_match = float(prediction["stage"] == target["stage"])
    return round(0.2 + 0.7 * token_f1 + 0.1 * stage_match, 8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-model", required=True)
    parser.add_argument("--init-mode", choices=("base", "sft"), required=True)
    parser.add_argument("--train-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--merged-output", required=True)
    duration = parser.add_mutually_exclusive_group(required=True)
    duration.add_argument("--epochs", type=float)
    duration.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--max-completion-length", type=int, default=512)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--save-steps", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_completion_length != 512:
        raise ValueError("Standard GRPO controls use the same fixed 512-token completion budget throughout training")
    if args.epochs is not None and args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("max_steps must be positive")
    if args.save_steps < 1:
        raise ValueError("save_steps must be positive")
    from merge_adapter import merge_adapter_model
    from utils.artifacts import hash_object, sha256_file, write_json
    from utils.modeling import load_model, load_tokenizer, make_lora_config, seed_everything
    from utils.peft_compat import disable_bnb_when_unusable
    from utils.training_data import read_rows

    disable_bnb_when_unusable()
    seed_everything(args.seed)

    import torch
    from peft import get_peft_model
    from transformers.trainer_utils import get_last_checkpoint
    from utils.trl_compat import load_grpo_components

    rows = read_rows(args.train_file)
    if not rows:
        raise ValueError("empty training data")
    dataset = []
    for row in rows:
        if row.get("task") != "structured_strategy":
            raise ValueError("GRPO controls require structured_strategy training examples")
        if parse_structured_strategy(row.get("completion", "")) is None:
            raise ValueError(f"Invalid strategy target: {row.get('id')}")
        prompt = structured_strategy_prompt(row["state"], row.get("history", []), int(row["stage"]))
        if row.get("prompt") != prompt:
            raise ValueError(f"Stored training prompt differs from the frozen strategy prompt: {row.get('id')}")
        dataset.append({"prompt": row["prompt"], "reference_completion": row["completion"]})

    if args.init_mode == "base" and "_merged" in args.init_model:
        raise ValueError("GRPO-only must initialize directly from the untouched backbone")
    if args.init_mode == "sft":
        sft_contract_path = Path(args.init_model) / "training_contract.json"
        if not sft_contract_path.is_file():
            raise FileNotFoundError(f"SFT initialization contract is missing: {sft_contract_path}")
        sft_contract = json.loads(sft_contract_path.read_text(encoding="utf-8"))
        if (sft_contract.get("task") != "structured_strategy"
                or sft_contract.get("schema_version") != STRUCTURED_STRATEGY_SCHEMA_VERSION):
            raise ValueError("SFT+GRPO must initialize from the structured-strategy SFT checkpoint")

    tokenizer = load_tokenizer(args.init_model, padding_side="left", add_strategy_tokens=False)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    resume_spec = {
        "init_model": str(Path(args.init_model).resolve()),
        "init_mode": args.init_mode,
        "train_file_sha256": sha256_file(args.train_file),
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "num_generations": args.num_generations,
        "max_completion_length": args.max_completion_length,
        "precision": args.precision,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "seed": args.seed,
        "reward": "structured_strategy_format_plus_reference_token_f1",
    }
    resume_signature = hash_object(resume_spec)
    last_checkpoint = get_last_checkpoint(str(output))
    previous_contract_path = output / "training_contract.json"
    if last_checkpoint:
        if not previous_contract_path.is_file():
            raise ValueError("Cannot resume GRPO checkpoint without its training contract")
        previous_contract = json.loads(previous_contract_path.read_text(encoding="utf-8"))
        if previous_contract.get("resume_signature") != resume_signature:
            raise ValueError("GRPO checkpoint does not match the current training contract")
    contract = {
        "schema_version": STRUCTURED_STRATEGY_SCHEMA_VERSION,
        "task": "standard_grpo",
        "output_analysis_budget": 512,
        "init_model": str(Path(args.init_model).resolve()),
        "init_mode": args.init_mode,
        "train_file_sha256": sha256_file(args.train_file),
        "samples": len(rows),
        "scenario_groups": len({row.get("group_id") for row in rows}),
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "num_generations": args.num_generations,
        "max_completion_length": args.max_completion_length,
        "sampling": {"temperature": GRPO_TEMPERATURE, "top_p": GRPO_TOP_P},
        "reward": "structured_strategy_format_plus_reference_token_f1",
        "reward_family": "generic_baseline_task_match",
        "reward_reference_field": "reference_completion",
        "pmm_reward": False,
        "progressive_compression": False,
        "checkpointing": {"strategy": "steps", "save_steps": args.save_steps, "save_total_limit": 3},
        "resume_signature": resume_signature,
        "arguments": vars(args),
    }
    write_json(output / "training_contract.json", contract)
    write_json(output / "run_config.json", vars(args))

    model = load_model(args.init_model, precision=args.precision)
    model = get_peft_model(model, make_lora_config(tokenizer, rank=args.lora_rank, alpha=args.lora_alpha,
        dropout=args.lora_dropout, train_special_tokens=False))
    GRPOConfig, GRPOTrainer = load_grpo_components()

    def reward_fn(completions, reference_completion, **kwargs):
        if isinstance(reference_completion, str):
            reference_completion = [reference_completion] * len(completions)
        if len(reference_completion) != len(completions):
            raise ValueError("Reference completions must align with generated completions")
        rewards = []
        for completion, reference in zip(completions, reference_completion, strict=True):
            if isinstance(completion, list):
                completion = "".join(str(message.get("content", "")) for message in completion)
            rewards.append(structured_strategy_generic_reward(str(completion), str(reference)))
        return rewards

    config = GRPOConfig(
        output_dir=str(output), max_steps=args.max_steps if args.max_steps is not None else -1,
        num_train_epochs=args.epochs if args.epochs is not None else 1.0,
        per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate, num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=GRPO_TEMPERATURE, top_p=GRPO_TOP_P,
        epsilon=0.1, beta=0.0, bf16=args.precision == "bf16", fp16=args.precision == "fp16",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=3,
        logging_steps=1, report_to="none", remove_unused_columns=False,
        dataloader_num_workers=0, seed=args.seed, data_seed=args.seed)
    trainer = GRPOTrainer(model=model, reward_funcs=reward_fn, args=config,
        train_dataset=dataset, processing_class=tokenizer)
    trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_model(str(output))
    tokenizer.save_pretrained(output)
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    merge_adapter_model(args.init_model, str(output), args.merged_output,
        precision=args.precision, add_strategy_tokens=False)


if __name__ == "__main__":
    main()
