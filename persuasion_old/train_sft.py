from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from peft import get_peft_model
from transformers import Trainer, TrainingArguments

from merge_adapter import merge_adapter_model
from persuasion_imad.checkpoints import resolve_resume_checkpoint, sync_checkpoint_schedule
from persuasion_imad.data import CompletionCollator, CompletionOnlyDataset
from persuasion_imad.io import read_rows
from persuasion_imad.modeling import (
    load_causal_model,
    load_tokenizer,
    make_lora_config,
    model_family,
    seed_everything,
)


_DEFAULT_SFT_PROFILE = {
    "grad_accum": 16,
    "learning_rate": 5e-5,
    "lora_rank": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.10,
}

# The generic LoRA builder now handles tied and untied token embeddings for
# every model family. Ministral3 retains only a smaller family-specific LoRA
# profile, following the previously stable Ministral3 SFT implementation.
_MINISTRAL3_SFT_PROFILE = {
    "grad_accum": 8,
    "learning_rate": 5e-5,
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Completion-only SFT for persuasion strategy plans.")
    parser.add_argument("--model", default="/data1/liujianjian/model/Meta-Llama-3.1-8B-Instruct")
    parser.add_argument("--train-file", default="/home1/liujianjian/persuasion_new/data/processed/sft_train.jsonl")
    parser.add_argument("--output-dir", default="runs/llama31/sft_adapter")
    parser.add_argument("--merged-output", default="runs/llama31/sft_merged")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device-map", choices=("auto",), default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--save-steps", type=int, default=50)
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


def apply_sft_profile(args: argparse.Namespace, family: str) -> None:
    """Fill only unspecified hyperparameters with family-specific defaults."""
    profile = _MINISTRAL3_SFT_PROFILE if family == "ministral3" else _DEFAULT_SFT_PROFILE
    for name, value in profile.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    print(
        f"Using {family} SFT profile: rank={args.lora_rank}, alpha={args.lora_alpha}, "
        f"dropout={args.lora_dropout}, grad_accum={args.grad_accum}, lr={args.learning_rate}"
    )


def verify_special_token_adapters(model, *, untied_output: bool) -> None:
    """Ensure PEFT configured the token rows required by this embedding layout."""
    trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    has_input_rows = any("embed_tokens" in name and "trainable_tokens_delta" in name for name in trainable_names)
    has_output_rows = any("lm_head" in name and "trainable_tokens_delta" in name for name in trainable_names)
    if not has_input_rows or (untied_output and not has_output_rows):
        raise RuntimeError(
            "Invalid special-token adapter layout: "
            f"untied_output={untied_output}, embed_tokens={has_input_rows}, lm_head={has_output_rows}."
        )
    layout = "independent embed_tokens + lm_head" if untied_output else "tied input/output rows"
    print(f"Verified special-token adapters: {layout}")


def validate_resume_token_layout(checkpoint: str | Path | None, *, untied_output: bool) -> None:
    """Reject old checkpoints that omitted an independent output-token adapter."""
    if checkpoint is None or not untied_output:
        return
    config_path = Path(checkpoint) / "adapter_config.json"
    try:
        adapter_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot validate checkpoint token configuration: {config_path}") from exc
    token_modules = adapter_config.get("trainable_token_indices")
    compatible = (
        isinstance(token_modules, dict)
        and bool(token_modules.get("embed_tokens"))
        and bool(token_modules.get("lm_head"))
    )
    if not compatible:
        raise RuntimeError(
            f"Refusing to resume incompatible checkpoint {checkpoint}. The old checkpoint "
            "trained special-token rows only in embed_tokens and cannot be safely upgraded in place. "
            "Start from scratch with new --output-dir and --merged-output directories, without "
            "--resume-from-checkpoint."
        )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    family = model_family(args.model)
    apply_sft_profile(args, family)
    tokenizer = load_tokenizer(args.model)
    train_rows = read_rows(args.train_file)
    train_dataset = CompletionOnlyDataset(train_rows, tokenizer, args.max_length)

    device_map = args.device_map
    if family in {"gemma4", "ministral3"} and device_map is None and torch.cuda.is_available():
        # Conditional-generation checkpoints are substantially larger on CPU
        # than their text decoder alone.  Dispatching them directly to the one
        # visible GPU avoids a transient host-memory spike while leaving all
        # other model families on their existing loading path.
        device_map = "auto"
        print(f"Using text-only {family} profile with device_map=auto")
    model = load_causal_model(args.model, precision=args.precision, device_map=device_map)
    # Gemma4/Ministral3 have very large vocabularies.  Statistical mean
    # resizing of their embedding matrix is needlessly expensive for two
    # training-only tags; initialize those two rows directly instead.
    model.resize_token_embeddings(len(tokenizer), mean_resizing=family not in {"gemma4", "ministral3"})
    untied_output = not bool(getattr(model.config, "tie_word_embeddings", False))
    lora_config = make_lora_config(
        tokenizer,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
    )
    model = get_peft_model(model, lora_config)
    verify_special_token_adapters(model, untied_output=untied_output)
    model.print_trainable_parameters()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    resume_checkpoint = resolve_resume_checkpoint(args.resume_from_checkpoint, output_dir)
    validate_resume_token_layout(resume_checkpoint, untied_output=untied_output)
    if args.resume_from_checkpoint == "auto" and resume_checkpoint is None:
        print(f"No checkpoint found in {output_dir}; starting SFT from scratch")
    elif resume_checkpoint is not None:
        sync_checkpoint_schedule(
            resume_checkpoint,
            save_steps=args.save_steps,
            logging_steps=10,
        )
        print(f"Resuming SFT from {resume_checkpoint}")

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=args.save_steps,
        logging_steps=10,
        save_total_limit=2,
        load_best_model_at_end=False,
        bf16=args.precision == "bf16",
        fp16=args.precision == "fp16",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_grad_norm=0.3,
        optim="adamw_torch",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=CompletionCollator(tokenizer.pad_token_id),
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
            args.model,
            str(output_dir),
            args.merged_output,
            precision=args.merge_precision,
        )
        print(f"SFT merged model saved to {merged_output}")


if __name__ == "__main__":
    main()
