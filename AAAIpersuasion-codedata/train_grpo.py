"""PMM GRPO: Eq. 3--13 with progressive explicit-analysis compression."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from transformers import TrainerCallback

from utils.rewards import cycle_for_step, mean_breakdown, score_completion
from utils.training_data import read_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PMM GRPO adapter from a merged SFT checkpoint.")
    parser.add_argument("--sft-merged", required=True, help="Merged SFT model; it is frozen as the KL reference policy.")
    parser.add_argument("--train-file", default="data/processed/grpo_train.jsonl")
    parser.add_argument("--output-dir", default="runs/grpo_adapter")
    parser.add_argument("--merged-output", default="runs/grpo_merged")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--beta", type=float, default=0.08)
    parser.add_argument("--max-strategy-tokens", type=int, default=512,
                        help="Generation allowance for strategy; it is never length-rewarded.")
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--skip-merge", action="store_true")
    return parser.parse_args()


def completion_text(completion: Any, *, completion_ids: Any | None = None, tokenizer: Any | None = None) -> str:
    """Recover special boundary tags that TRL strips from decoded completions.

    TRL 1.5.1 decodes its ``completions`` argument with
    ``skip_special_tokens=True``.  Our tags are intentionally registered as
    special tokens, so Eq. 4 must instead use the raw token ids supplied to a
    callable reward function.
    """
    if completion_ids is not None and tokenizer is not None:
        return tokenizer.decode(completion_ids, skip_special_tokens=False)
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "".join(str(message.get("content", "")) for message in completion if isinstance(message, dict))
    return str(completion)


def validate_grpo_rows(rows: list[dict[str, Any]]) -> None:
    for index, row in enumerate(rows):
        if not isinstance(row.get("prompt"), str) or not isinstance(row.get("reference_plan"), (dict, str)):
            raise ValueError(f"GRPO row {index} requires prompt and reference_plan")
        if not str(row.get("goal_text") or row.get("goal") or "").strip():
            raise ValueError(f"GRPO row {index} requires goal_text (or goal)")


def cycle_instruction(analysis_budget: int) -> str:
    """An explicit rollout contract aligned with the active Eq. 5 budget."""
    if analysis_budget == 0:
        return (
            "\n\nCurrent GRPO compression cycle: omit `analysis` entirely. "
            "Return exactly {\"stage\": ..., \"strategy\": {\"key direction\": ..., "
            "\"recommended_action\": ...}} between the two StrategyPlan markers."
        )
    return (
        f"\n\nCurrent GRPO compression cycle: retain the analysis object, but use at most {analysis_budget} "
        "tokens for it. Keep the strategy schema unchanged; its length is not constrained by this cycle."
    )


class CurriculumState:
    """One source of truth for a rollout's progressive-compression cycle."""

    def __init__(self, max_steps: int, step: int = 0) -> None:
        self.max_steps = max_steps
        self.step = step

    def set_step(self, step: int) -> None:
        self.step = max(0, step)

    @property
    def cycle(self):
        return cycle_for_step(self.step, self.max_steps)


class CurriculumPromptDataset(Dataset):
    """Makes the active 512→256→0 contract visible to every rollout."""

    def __init__(self, rows: list[dict[str, Any]], state: CurriculumState) -> None:
        self.rows, self.state = rows, state

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = dict(self.rows[index])
        cycle = self.state.cycle
        row["prompt"] = [{"role": "user", "content": row["prompt"].rstrip() + cycle_instruction(cycle.analysis_budget)}]
        # TRL forwards every dataset column to callable reward functions. This
        # marker makes any dataloader-prefetch mismatch immediately detectable.
        row["curriculum_cycle"] = cycle.index
        return row


class CurriculumCallback(TrainerCallback):
    """Advance shared state at the optimizer boundary, before the next fetch."""

    def __init__(self, state: CurriculumState) -> None:
        self.curriculum_state = state

    def on_train_begin(self, args, state, control, **kwargs):
        self.curriculum_state.set_step(int(state.global_step))
        return control

    def on_step_begin(self, args, state, control, **kwargs):
        self.curriculum_state.set_step(int(state.global_step))
        return control

    def on_step_end(self, args, state, control, **kwargs):
        # Trainer increments global_step immediately before this callback. The
        # following dataloader fetch therefore sees the next cycle already.
        self.curriculum_state.set_step(int(state.global_step))
        return control


def active_cycle(state: CurriculumState, row_cycles: list[int] | tuple[int, ...] | None):
    """Return the shared cycle and fail fast if a prefetched batch is stale."""
    cycle = state.cycle
    if row_cycles is not None and {int(value) for value in row_cycles} != {cycle.index}:
        raise RuntimeError(
            "GRPO prompt/reward curriculum mismatch: dataset cycle "
            f"{sorted({int(value) for value in row_cycles})}, reward cycle {cycle.index}."
        )
    return cycle


def main() -> None:
    from peft import get_peft_model
    from utils.trl_compat import load_grpo_components
    GRPOConfig, GRPOTrainer = load_grpo_components()

    from merge_adapter import merge_adapter_model
    from utils.modeling import load_model, load_tokenizer, make_lora_config, seed_everything
    from utils.peft_compat import disable_bnb_when_unusable

    args = parse_args()
    disable_bnb_when_unusable()
    if args.max_steps < 3:
        raise ValueError("--max-steps must be at least 3 for the 512→256→0 curriculum")
    seed_everything(args.seed)
    rows = read_rows(args.train_file)
    validate_grpo_rows(rows)
    tokenizer = load_tokenizer(args.sft_merged, padding_side="left")
    model = load_model(args.sft_merged, precision=args.precision)
    model.resize_token_embeddings(len(tokenizer))
    # This is deliberately a *new* LoRA adapter. The merged SFT weights form
    # the base/ref policy, as specified in the supplement.
    model = get_peft_model(model, make_lora_config(tokenizer, rank=args.lora_rank, alpha=args.lora_alpha, dropout=args.lora_dropout))
    curriculum_state = CurriculumState(args.max_steps)
    dataset = CurriculumPromptDataset(rows, curriculum_state)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    reward_log = output / "reward_log.jsonl"
    calls = 0

    def reward_fn(completions, **kwargs):
        nonlocal calls
        # Do not depend on TRL injecting trainer_state into reward kwargs.
        # The callback and dataset share this explicit state object instead.
        cycle = active_cycle(curriculum_state, kwargs.get("curriculum_cycle"))
        n = len(completions)
        items = [{key: values[i] for key, values in kwargs.items() if isinstance(values, (list, tuple)) and len(values) == n}
                 for i in range(n)]
        completion_ids = kwargs.get("completion_ids")
        details = [
            score_completion(
                completion_text(
                    text,
                    completion_ids=completion_ids[index] if isinstance(completion_ids, (list, tuple)) else None,
                    tokenizer=tokenizer,
                ),
                item,
                cycle=cycle,
                tokenizer=tokenizer,
            )
            for index, (text, item) in enumerate(zip(completions, items))
        ]
        calls += 1
        if calls % args.logging_steps == 0:
            summary = mean_breakdown(details)
            summary.update({"global_step": curriculum_state.step, "analysis_budget": cycle.analysis_budget})
            with reward_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary) + "\n")
        return [detail.total for detail in details]

    config = GRPOConfig(
        output_dir=str(output), max_steps=args.max_steps, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.learning_rate, lr_scheduler_type="cosine",
        warmup_ratio=0.08, max_grad_norm=0.2, num_generations=args.num_generations,
        # 512 is the largest analysis allowance. Strategy budget stays fixed.
        max_completion_length=512 + args.max_strategy_tokens, temperature=args.temperature, top_p=args.top_p,
        epsilon=args.epsilon, beta=args.beta, loss_type="dr_grpo", scale_rewards="none",
        mask_truncated_completions=False, bf16=args.precision == "bf16", fp16=args.precision == "fp16",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=2, logging_steps=args.logging_steps,
        report_to="none", seed=args.seed, data_seed=args.seed, remove_unused_columns=False,
        dataloader_num_workers=0, dataloader_persistent_workers=False,
    )
    trainer = GRPOTrainer(model=model, reward_funcs=reward_fn, args=config,
                          train_dataset=dataset, processing_class=tokenizer,
                          callbacks=[CurriculumCallback(curriculum_state)])
    trainer.train()
    trainer.save_model(str(output))
    tokenizer.save_pretrained(output)
    if not args.skip_merge:
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        merge_adapter_model(args.sft_merged, str(output), args.merged_output, precision=args.precision)


if __name__ == "__main__":
    main()
