from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import get_peft_model
from trl import GRPOConfig, GRPOTrainer

from merge_adapter import merge_adapter_model
from persuasion_imad.checkpoints import resolve_resume_checkpoint, sync_checkpoint_schedule
from persuasion_imad.io import read_rows
from persuasion_imad.modeling import load_causal_model, load_tokenizer, make_lora_config, resolve_model_family, seed_everything
from persuasion_imad.rewards import mean_breakdown, reward_std, score_completion


def completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "".join(str(message.get("content", "")) for message in completion if isinstance(message, dict))
    return str(completion)


def phase_for_step(step: int, args: argparse.Namespace) -> tuple[int, int, float, float]:
    """Return phase, target length, format weight, and compression weight."""
    if step < args.phase1_steps:
        return 1, args.phase1_token_limit, args.phase1_structure_weight, args.phase1_length_weight
    if step < args.phase1_steps + args.phase2_steps:
        return 2, args.phase2_token_limit, args.phase2_structure_weight, args.phase2_length_weight
    return 3, args.phase3_token_limit, args.phase3_structure_weight, args.phase3_length_weight


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reference-grounded GRPO with IMAD-style dynamic compression.")
    parser.add_argument(
        "--sft-merged",
        required=True,
        help="Required full SFT model directory produced by merging the SFT adapter.",
    )
    parser.add_argument(
        "--model-name",
        "--model_name",
        choices=("auto", "llama3.1", "llama31", "gemma4", "ministral3", "qwen2.5", "qwen25"),
        default="auto",
        help="Model loading profile. Defaults to config.json auto-detection.",
    )
    parser.add_argument("--train-file", default="/home1/liujianjian/persuasion_new/data/processed/grpo_train.jsonl")
    parser.add_argument("--output-dir", default="runs/llama31/grpo_adapter")
    parser.add_argument("--merged-output", default="runs/llama31/grpo_merged")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--phase1-steps", type=int, default=150)
    parser.add_argument("--phase2-steps", type=int, default=150)
    parser.add_argument("--phase1-token-limit", type=int, default=448)
    parser.add_argument("--phase2-token-limit", type=int, default=336)
    parser.add_argument("--phase3-token-limit", type=int, default=272)
    parser.add_argument("--phase1-structure-weight", type=float, default=0.25)
    parser.add_argument("--phase2-structure-weight", type=float, default=0.10)
    parser.add_argument("--phase3-structure-weight", type=float, default=0.03)
    parser.add_argument("--phase1-length-weight", type=float, default=0.04)
    parser.add_argument("--phase2-length-weight", type=float, default=0.12)
    parser.add_argument("--phase3-length-weight", type=float, default=0.24)
    parser.add_argument("--correctness-threshold", type=float, default=0.58)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device-map", choices=("auto",), default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=20)
    parser.add_argument(
        "--resume-from-checkpoint",
        nargs="?",
        const="auto",
        default=None,
        metavar="PATH",
        help="Resume from PATH, or from the latest output-dir checkpoint when passed without PATH.",
    )
    parser.add_argument("--merge-precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--skip-merge", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.phase1_steps <= 0 or args.phase2_steps <= 0:
        raise ValueError("phase1-steps and phase2-steps must be positive")
    if args.phase1_steps + args.phase2_steps >= args.max_steps:
        raise ValueError("max-steps must leave at least one optimizer step for phase 3")
    token_limits = (args.phase1_token_limit, args.phase2_token_limit, args.phase3_token_limit)
    if not (token_limits[0] >= token_limits[1] >= token_limits[2] > 0):
        raise ValueError("phase token limits must be positive and monotonically non-increasing")
    seed_everything(args.seed)
    family = resolve_model_family(args.sft_merged, args.model_name)
    tokenizer = load_tokenizer(args.sft_merged, padding_side="left", family=family)
    print(f"Using model profile: {args.model_name} -> {family}")
    device_map = args.device_map
    if family in {"gemma4", "ministral3"} and device_map is None and torch.cuda.is_available():
        device_map = "auto"
        print(f"Using text-only {family} profile with device_map=auto")
    model = load_causal_model(
        args.sft_merged,
        precision=args.precision,
        device_map=device_map,
        family=family,
    )
    model.resize_token_embeddings(len(tokenizer), mean_resizing=family not in {"gemma4", "ministral3"})
    model = get_peft_model(model, make_lora_config(tokenizer))
    merge_base_model = args.sft_merged
    print(f"Starting GRPO from merged SFT model {args.sft_merged} with a fresh trainable LoRA adapter")

    rows = read_rows(args.train_file)
    dataset_rows = []
    for row in rows:
        prepared = dict(row)
        # Conversational form lets TRL apply the exact tokenizer chat template once.
        prompt_messages = []
        system_prompt = getattr(tokenizer, "persuasion_system_prompt", None)
        if system_prompt:
            prompt_messages.append({"role": "system", "content": system_prompt})
        prompt_messages.append({"role": "user", "content": row["prompt"].rstrip()})
        prepared["prompt"] = prompt_messages
        dataset_rows.append(prepared)
    dataset = Dataset.from_list(dataset_rows)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    resume_checkpoint = resolve_resume_checkpoint(args.resume_from_checkpoint, output_dir)
    if args.resume_from_checkpoint == "auto" and resume_checkpoint is None:
        print(f"No checkpoint found in {output_dir}; starting GRPO from scratch")
    elif resume_checkpoint is not None:
        sync_checkpoint_schedule(
            resume_checkpoint,
            save_steps=args.save_steps,
            logging_steps=args.logging_steps,
        )
        print(f"Resuming GRPO from {resume_checkpoint}")
    reward_log = output_dir / "reward_log.jsonl"
    reward_state = {"calls": 0}

    def reward_fn(completions, **kwargs):
        trainer_state = kwargs.get("trainer_state")
        step = int(getattr(trainer_state, "global_step", 0))
        phase, token_limit, structure_weight, length_weight = phase_for_step(step, args)
        batch_size = len(completions)
        items = []
        for index in range(batch_size):
            item = {}
            for key, values in kwargs.items():
                if isinstance(values, (list, tuple)) and len(values) == batch_size:
                    item[key] = values[index]
            items.append(item)
        details = [
            score_completion(
                completion_text(completion),
                item,
                tokenizer=tokenizer,
                token_limit=token_limit,
                structure_weight=structure_weight,
                length_weight=length_weight,
                correctness_threshold=args.correctness_threshold,
            )
            for completion, item in zip(completions, items)
        ]
        reward_state["calls"] += 1
        if reward_state["calls"] % args.logging_steps == 0:
            summary = mean_breakdown(details)
            summary.update(
                {
                    "global_step": step,
                    "phase": phase,
                    "reward_std": reward_std([row.total for row in details]),
                }
            )
            with reward_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary) + "\n")
        return [detail.total for detail in details]

    train_args = GRPOConfig(
        output_dir=str(output_dir),
        max_steps=args.max_steps,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        num_generations=args.num_generations,
        # Generation keeps the largest cap; the reward clips at the active phase limit.
        max_completion_length=args.phase1_token_limit,
        temperature=args.temperature,
        top_p=args.top_p,
        beta=args.beta,
        epsilon=0.1,
        loss_type="dr_grpo",
        scale_rewards="none",
        mask_truncated_completions=False,
        max_grad_norm=0.3,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        log_completions=True,
        num_completions_to_print=2,
        bf16=args.precision == "bf16",
        fp16=args.precision == "fp16",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        chat_template_kwargs=getattr(tokenizer, "persuasion_chat_template_kwargs", {}),
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_fn,
        args=train_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(output_dir)
    trainer.save_state()
    if not args.skip_merge:
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        merged_output = merge_adapter_model(
            merge_base_model,
            str(output_dir),
            args.merged_output,
            precision=args.merge_precision,
        )
        print(f"GRPO merged model saved to {merged_output}")


if __name__ == "__main__":
    main()
