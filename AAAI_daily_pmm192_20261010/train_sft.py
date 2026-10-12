#!/usr/bin/env python3
"""Completion-only LoRA SFT for strategy, transition or structured world models."""
from __future__ import annotations
import argparse
import gc
import json
from pathlib import Path
import time


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--task", choices=("legacy", "strategy", "transition", "structured_wm", "structured_strategy"), default="legacy")
    p.add_argument("--train-file", default="data/processed/sft_train.jsonl")
    p.add_argument("--validation-file", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--merged-output", default=None)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=5e-5)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--save-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--resume-from-checkpoint", default=None)
    p.add_argument("--skip-merge", action="store_true")
    return p.parse_args()


def main() -> None:
    import torch
    from peft import get_peft_model
    from transformers import Trainer, TrainingArguments
    from utils.training_data import CompletionOnlyDataset, CompletionCollator, read_rows
    from utils.modeling import load_model, load_tokenizer, make_lora_config, seed_everything
    from utils.peft_compat import disable_bnb_when_unusable
    from utils.artifacts import sha256_file, hash_object, write_json
    from merge_adapter import merge_adapter_model
    from evaluation.revision_schema import (SCHEMA_VERSION, STRUCTURED_STRATEGY_SCHEMA_VERSION,
                                            parse_structured_strategy, parse_transition)
    from evaluation.metrics import parse_strategy

    a = parse_args()
    disable_bnb_when_unusable()
    if a.precision == "bf16" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16 training requires a BF16-capable CUDA device; precision will not be silently changed")
    rows = read_rows(a.train_file)
    if not rows:
        raise ValueError("Empty training file")
    if a.task != "legacy":
        for r in rows:
            if r.get("task") != a.task:
                raise ValueError("Training dataset task differs from --task")
            if a.task in {"strategy", "structured_strategy"}:
                parsed = parse_strategy(r["completion"])
                if a.task == "structured_strategy":
                    parsed = parse_structured_strategy(r["completion"])
            else:
                parsed = parse_transition(r["completion"], 512 if a.task == "structured_wm" else 0)
            if parsed is None:
                raise ValueError(f"Invalid completion: {r['id']}")
    val_rows = read_rows(a.validation_file) if a.validation_file else None
    if val_rows:
        train_groups = {r.get("group_id") for r in rows}
        val_groups = {r.get("group_id") for r in val_rows}
        if None not in train_groups and train_groups & val_groups:
            raise ValueError("Train/validation scenario overlap")
    output = Path(a.output_dir)
    if output.exists() and any(output.iterdir()) and not a.resume_from_checkpoint:
        raise FileExistsError("Nonempty training directory; use a new seed/run directory or an explicit trainer checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(a.seed)
    legacy = a.task == "legacy"
    tokenizer = load_tokenizer(a.model, add_strategy_tokens=legacy)
    dataset = CompletionOnlyDataset(rows, tokenizer, a.max_length, strict_prompt=not legacy)
    val_dataset = CompletionOnlyDataset(val_rows, tokenizer, a.max_length, strict_prompt=not legacy) if val_rows else None
    # Force tokenization before loading weights; an overlong completion or
    # dropped prompt is a protocol failure, not an example to omit.
    token_counts = {"prompt_tokens": 0, "completion_tokens": 0}
    for i in range(len(dataset)):
        item = dataset[i]
        token_counts["completion_tokens"] += int(item["labels"].ne(-100).sum())
        token_counts["prompt_tokens"] += int(item["labels"].eq(-100).sum())
    contract = {"schema_version": (STRUCTURED_STRATEGY_SCHEMA_VERSION if a.task == "structured_strategy"
                                    else SCHEMA_VERSION if not legacy else "legacy-strategy-v1"),
        "task": a.task, "output_analysis_budget": 512 if a.task in {"structured_wm", "structured_strategy"} else 0,
        "base_model": str(Path(a.model).resolve()), "train_file_sha256": sha256_file(a.train_file),
        "validation_file_sha256": sha256_file(a.validation_file) if a.validation_file else None,
        "samples": len(rows), "scenario_groups": len({r.get('group_id') for r in rows}),
        "training_tokens": token_counts, "training_seed": a.seed, "arguments": vars(a),
        "loss": "completion-only cross entropy; no prompt tokens supervised",
        "analysis_provenance": "prefix-only weak inferred labels, not mental-state ground truth"
            if a.task in {"structured_wm", "structured_strategy"} else None}
    write_json(output / "training_contract.json", contract)
    write_json(output / "run_config.json", vars(a))
    model = load_model(a.model, precision=a.precision)
    if legacy:
        model.resize_token_embeddings(len(tokenizer))
    model = get_peft_model(model, make_lora_config(tokenizer, rank=a.lora_rank, alpha=a.lora_alpha,
        dropout=a.lora_dropout, train_special_tokens=legacy))
    training_args = TrainingArguments(output_dir=str(output), num_train_epochs=a.epochs, max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.learning_rate, optim="adamw_torch", lr_scheduler_type="cosine", warmup_ratio=0.05,
        max_grad_norm=0.3, bf16=a.precision == "bf16", fp16=a.precision == "fp16",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="steps", save_steps=a.save_steps, save_total_limit=2,
        eval_strategy="steps" if val_dataset else "no", eval_steps=a.save_steps,
        load_best_model_at_end=bool(val_dataset), metric_for_best_model="eval_loss" if val_dataset else None,
        greater_is_better=False if val_dataset else None,
        logging_steps=10, report_to="none", remove_unused_columns=False, seed=a.seed, data_seed=a.seed)
    trainer = Trainer(model=model, args=training_args, train_dataset=dataset, eval_dataset=val_dataset,
                      data_collator=CompletionCollator(tokenizer.pad_token_id))
    started = time.perf_counter()
    trainer.train(resume_from_checkpoint=a.resume_from_checkpoint)
    training_seconds = time.perf_counter() - started
    trainer.save_model(str(output))
    tokenizer.save_pretrained(output)
    write_json(output / "trainer_metrics.json", {"global_step": trainer.state.global_step,
        "log_history": trainer.state.log_history, "training_wall_seconds": training_seconds,
        "best_validation_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_metric": trainer.state.best_metric})
    if not a.skip_merge:
        merged = a.merged_output or str(output.with_name(output.name + "_merged"))
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        merge_adapter_model(a.model, str(output), merged, precision=a.precision, add_strategy_tokens=legacy)


if __name__ == "__main__":
    main()
