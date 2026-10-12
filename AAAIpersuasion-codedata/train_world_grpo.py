#!/usr/bin/env python3
"""Prediction-aligned GRPO: keep predicted_reply, compress analysis 512->256->0."""
from __future__ import annotations
import argparse
import gc
import os
from pathlib import Path
from typing import Any
from evaluation.revision_prompts import transition_prompt
from evaluation.revision_schema import SCHEMA_VERSION
from utils.rewards import Cycle, cycle_for_step
from utils.prediction_rewards import prediction_reward
from utils.chat import render_chat


class CurriculumState:
    def __init__(self, max_steps: int) -> None:
        self.max_steps, self.step = max_steps, 0
    @property
    def cycle(self):
        return cycle_for_step(self.step, self.max_steps)


def curriculum_example(source: dict[str, Any], cycle: Cycle, tokenizer: Any) -> dict[str, Any]:
    row = dict(source)
    # Replace the previous budget instruction; observed_reply remains a reward-only column.
    prompt = transition_prompt(row["state"], row["history"], row["action"], cycle.analysis_budget)
    # Shared SFT/inference rendering supports base Gemma without a chat template.
    row["prompt"] = render_chat(tokenizer, prompt)
    row["curriculum_cycle"] = cycle.index
    return row


class WorldCurriculumDataset:
    def __init__(self, rows: list[dict[str, Any]], state: CurriculumState, tokenizer: Any) -> None:
        self.rows, self.state, self.tokenizer = rows, state, tokenizer
    def __len__(self) -> int:
        return len(self.rows)
    def __getitem__(self, i: int) -> dict[str, Any]:
        return curriculum_example(self.rows[i], self.state.cycle, self.tokenizer)


class GenerationTimeCurriculum:
    """Refresh prefetched examples at the optimizer step that generates them."""
    def _generate_and_score_completions(self, inputs):
        # Accelerate's DataLoaderShard reads one batch ahead even with zero workers.
        # At steps 133/266, that batch can contain the old 512/256-token prompt.
        # Refresh before sampling, preserving both the reward check and the full
        # 400-step curriculum; never relabel an already generated completion.
        cycle = cycle_for_step(int(self.state.global_step), self.args.max_steps)
        current = [curriculum_example(row, cycle, self.processing_class) for row in inputs]
        return super()._generate_and_score_completions(current)


class RenderedPromptTokenization:
    """Keep the SFT BOS/template exactly once in installed TRL 1.5.x."""
    def _tokenize_prompts(self, prompts: list[str]):
        if not prompts or not all(isinstance(prompt, str) for prompt in prompts):
            raise ValueError("World GRPO expects pre-rendered text prompts")
        # TRL's default string branch adds special tokens. Our shared renderer
        # already includes BOS (Gemma/Llama) or the complete chat template.
        ids = self.processing_class(text=prompts, add_special_tokens=False)["input_ids"]
        return ids, None, {}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sft-merged", required=True)
    p.add_argument("--train-file", default="data/revision/grpo_train.jsonl")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--merged-output", required=True)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--learning-rate", type=float, default=5e-6)
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--max-reply-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.75)
    p.add_argument("--top-p", type=float, default=0.92)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=0.08)
    p.add_argument("--semantic-model", default=None)
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--resume-from-checkpoint", default=None)
    p.add_argument("--skip-merge", action="store_true")
    return p.parse_args()


def main() -> None:
    import torch
    from peft import get_peft_model
    from torch.utils.data import Dataset
    from transformers import TrainerCallback
    from utils.trl_compat import load_grpo_components
    GRPOConfig, GRPOTrainer = load_grpo_components()
    from utils.modeling import load_model, load_tokenizer, make_lora_config, seed_everything
    from utils.peft_compat import disable_bnb_when_unusable
    from utils.training_data import read_rows
    from utils.artifacts import sha256_file, write_json
    from utils.evaluation_io import append_jsonl
    from evaluation.semantic import LocalSemanticScorer
    from merge_adapter import merge_adapter_model

    a = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    disable_bnb_when_unusable()
    if a.max_steps < 3:
        raise ValueError("max_steps must be at least 3 for the three compression stages")
    if a.precision == "bf16" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("BF16-capable CUDA is required; precision will not be silently changed")
    output = Path(a.output_dir)
    if rank == 0 and output.exists() and any(output.iterdir()) and not a.resume_from_checkpoint:
        raise FileExistsError("Output directory contains a prior run; use a new directory or explicit resume")
    output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(a.train_file)
    if not rows or any(r.get("task") != "transition_grpo" or not isinstance(r.get("observed_reply"), str) for r in rows):
        raise ValueError("GRPO requires action-conditioned observed-reply training rows")
    # Prevent accidentally recycling the old strategy reward/schema checkpoint.
    import json
    prior = json.loads((Path(a.sft_merged) / "training_contract.json").read_text(encoding="utf-8"))
    if prior.get("task") != "structured_wm" or prior.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("GRPO initialization must be the new Structured-WM-SFT checkpoint")
    seed_everything(a.seed)
    tokenizer = load_tokenizer(a.sft_merged, padding_side="left", add_strategy_tokens=False)
    model = load_model(a.sft_merged, precision=a.precision)
    model = get_peft_model(model, make_lora_config(tokenizer, rank=a.lora_rank, alpha=a.lora_alpha,
                                                  dropout=a.lora_dropout, train_special_tokens=False))
    curriculum = CurriculumState(a.max_steps)
    class LiveDataset(WorldCurriculumDataset, Dataset):
        pass
    dataset = LiveDataset(rows, curriculum, tokenizer)
    class Callback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            curriculum.step = int(state.global_step)
            return control
        def on_step_begin(self, args, state, control, **kwargs):
            curriculum.step = int(state.global_step)
            return control
        def on_step_end(self, args, state, control, **kwargs):
            curriculum.step = int(state.global_step)
            return control
    scorer = LocalSemanticScorer(semscore_model=a.semantic_model, device="cpu") if a.semantic_model else None
    semantic_fn = (lambda x, y: scorer.semscore(x, y)) if scorer else None
    def reward_fn(completions, **kwargs):
        cycle = curriculum.cycle
        if set(map(int, kwargs.get("curriculum_cycle", []))) != {cycle.index}:
            raise RuntimeError("Prefetched GRPO prompt/reward compression cycles differ")
        n = len(completions)
        details = []
        completion_ids = kwargs.get("completion_ids")
        for i, value in enumerate(completions):
            if completion_ids is not None:
                text = tokenizer.decode(completion_ids[i], skip_special_tokens=True)
            elif isinstance(value, list):
                text = "".join(m.get("content", "") for m in value)
            else:
                text = str(value)
            row = {k: v[i] for k, v in kwargs.items() if isinstance(v, (list, tuple)) and len(v) == n}
            details.append(prediction_reward(text, row, cycle.analysis_budget, tokenizer,
                                             semantic_fn, cycle.format_weight))
        reward_path = output / (f"reward_log.rank-{rank}.jsonl" if world_size > 1 else "reward_log.jsonl")
        append_jsonl(reward_path, {"step": curriculum.step, "cycle": cycle.index,
            "analysis_budget": cycle.analysis_budget, "components": details,
            "reward_source": "observed_reply_consistency; NO goal-progress or acceptance reward"})
        return [d["total"] for d in details]
    contract = {"schema_version": SCHEMA_VERSION, "task": "compact_wm", "output_analysis_budget": 0,
        "sft_merged": str(Path(a.sft_merged).resolve()), "sft_contract_sha256": sha256_file(Path(a.sft_merged) / "training_contract.json"),
        "train_file_sha256": sha256_file(a.train_file), "samples": len(rows), "training_seed": a.seed,
        "analysis_budgets": [512, 256, 0], "prediction_reward": "token-F1" if not a.semantic_model else "0.5 token-F1 + 0.5 normalized frozen semantic cosine",
        "semantic_model": a.semantic_model, "arguments": vars(a), "optimism_reward": False}
    contract["prompt_rendering"] = "utils.chat.render_chat; identical to SFT/inference, no double templating"
    contract["curriculum_binding"] = "prompts refreshed before generation from trainer global_step"
    if rank == 0:
        write_json(output / "training_contract.json", contract)
        write_json(output / "run_config.json", vars(a))
    config = GRPOConfig(output_dir=str(output), max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size, gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.learning_rate, lr_scheduler_type="cosine", warmup_ratio=0.08, max_grad_norm=0.2,
        num_generations=a.num_generations, max_completion_length=512 + a.max_reply_tokens,
        temperature=a.temperature, top_p=a.top_p, epsilon=a.epsilon, beta=a.beta,
        loss_type="dr_grpo", scale_rewards="none", mask_truncated_completions=True,
        bf16=a.precision == "bf16", fp16=a.precision == "fp16", gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, save_strategy="steps", save_steps=a.save_steps,
        save_total_limit=2, logging_steps=5, report_to="none", seed=a.seed, data_seed=a.seed,
        remove_unused_columns=False, dataloader_num_workers=0, dataloader_persistent_workers=False)
    class WorldGRPOTrainer(GenerationTimeCurriculum, RenderedPromptTokenization, GRPOTrainer):
        pass
    trainer = WorldGRPOTrainer(model=model, reward_funcs=reward_fn, args=config, train_dataset=dataset,
                          processing_class=tokenizer, callbacks=[Callback()])
    trainer.train(resume_from_checkpoint=a.resume_from_checkpoint)
    trainer.save_model(str(output))
    if rank == 0:
        tokenizer.save_pretrained(output)
        write_json(output / "trainer_metrics.json", {"global_step": trainer.state.global_step,
            "log_history": trainer.state.log_history, "world_size": world_size,
            "effective_global_batch": world_size * a.batch_size * a.grad_accum})
    if world_size > 1 and torch.distributed.is_initialized():
        torch.distributed.barrier()
    if not a.skip_merge and rank == 0:
        del trainer, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        merge_adapter_model(a.sft_merged, str(output), a.merged_output, precision=a.precision, add_strategy_tokens=False)


if __name__ == "__main__":
    main()
