"""Conservative, quality-gated GRPO with materially stronger compression.

This is an experimental successor to ``train_grpo.py``.  It intentionally
keeps the data/model/checkpoint pipeline unchanged while defining its reward
locally, so the proven baseline and shared reward module remain untouched.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import get_peft_model
from trl import GRPOConfig, GRPOTrainer

from merge_adapter import merge_adapter_model
from persuasion_imad.checkpoints import resolve_resume_checkpoint, sync_checkpoint_schedule
from persuasion_imad.constants import END_TAG, STRATEGY_TAG
from persuasion_imad.io import read_rows
from persuasion_imad.modeling import (
    load_causal_model,
    load_tokenizer,
    make_lora_config,
    resolve_model_family,
    seed_everything,
)
from persuasion_imad.rewards import (
    categorical_score,
    extract_plan_relaxed,
    grounding_score,
    keyword_recall,
    repetition_penalty,
    reward_std,
    schema_score,
    semantic_plan_score,
    text_similarity,
    token_length,
)


VALID_STAGES = {"attention", "comprehension", "acceptance"}
FSDP_TRANSFORMER_LAYER_CLASSES = {
    "generic": "LlamaDecoderLayer",
    "gemma4": "Gemma4TextDecoderLayer",
    "ministral3": "MistralDecoderLayer",
    "qwen2": "Qwen2DecoderLayer",
}
GOAL_PROGRESS_INSTRUCTION = """
Additional requirements for this training version:
- `stage` must be exactly one of: attention, comprehension, acceptance. Infer it from the dialogue; when a Current stage is supplied, treat it as authoritative.
- In `core_concern`, `current_need`, and `strategy_focus`, identify the concrete gap between the persuadee's current state and the stated Goal.
- In `objective`, `key_point`, and `next_step`, recommend the smallest useful action that closes that gap and advances the stated Goal.
- Stay goal-directed without copying the Goal verbatim, and do not add fields or explanatory text.
""".strip()
TP_OPTIMIZER_FILE = "optimizer_tp_rank_{rank}.pt"


class TensorParallelGRPOTrainer(GRPOTrainer):
    """Make PEFT checkpoint save/resume collective-safe under native TP."""

    @property
    def is_tensor_parallel(self) -> bool:
        # Some non-TP models (including Qwen2.5) expose ``tp_size`` but leave
        # it as ``None``.  Treat that the same as an absent attribute: a
        # regular single-process model with an effective TP size of one.
        tp_size = getattr(self.model, "tp_size", None)
        return tp_size is not None and int(tp_size) > 1

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False) -> None:
        if not self.is_tensor_parallel:
            return super().save_model(output_dir, _internal_call=_internal_call)

        output_dir = output_dir or self.args.output_dir
        model = self.accelerator.unwrap_model(self.model, keep_torch_compile=False)
        # PEFT gathers sharded LoRA tensors with TP collectives. Every rank
        # must enter save_pretrained; is_main_process limits filesystem writes
        # to rank 0 after the gather has completed.
        model.save_pretrained(
            output_dir,
            is_main_process=self.args.should_save,
        )
        if self.args.should_save:
            if self.processing_class is not None:
                self.processing_class.save_pretrained(output_dir)
            torch.save(self.args, Path(output_dir) / "training_args.bin")
        self.accelerator.wait_for_everyone()

    def _save_optimizer_and_scheduler(self, output_dir: str) -> None:
        if not self.is_tensor_parallel:
            return super()._save_optimizer_and_scheduler(output_dir)

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        # TP LoRA parameters and their optimizer moments are sharded, so each
        # rank needs its own optimizer state for an exact resume.
        optimizer_file = TP_OPTIMIZER_FILE.format(rank=self.args.process_index)
        torch.save(self.optimizer.state_dict(), output_path / optimizer_file)
        if self.args.should_save:
            torch.save(self.lr_scheduler.state_dict(), output_path / "scheduler.pt")
        self.accelerator.wait_for_everyone()

    def _load_optimizer_and_scheduler(self, checkpoint: str | None) -> None:
        if not self.is_tensor_parallel or checkpoint is None:
            return super()._load_optimizer_and_scheduler(checkpoint)

        checkpoint_path = Path(checkpoint)
        optimizer_path = checkpoint_path / TP_OPTIMIZER_FILE.format(rank=self.args.process_index)
        scheduler_path = checkpoint_path / "scheduler.pt"
        if not optimizer_path.is_file() or not scheduler_path.is_file():
            raise ValueError(
                "Incomplete tensor-parallel checkpoint: expected "
                f"{optimizer_path.name} and {scheduler_path.name} in {checkpoint_path}."
            )
        self.optimizer.load_state_dict(
            torch.load(optimizer_path, map_location=self.args.device, weights_only=True)
        )
        self.lr_scheduler.load_state_dict(torch.load(scheduler_path, map_location="cpu", weights_only=True))

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields):
        if self.is_tensor_parallel:
            # Training dropout consumes a different number of random values on
            # differently sharded TP layers. If generate() inherits those rank-
            # local RNG states, the ranks can eventually sample different next
            # tokens and enter different collective sequences. Re-key every
            # rollout from shared training state so all TP ranks sample exactly
            # the same token while successive rollouts remain stochastic.
            rollout_index = getattr(self, "_tp_rollout_index", 0)
            self._tp_rollout_index = rollout_index + 1
            rollout_seed = (
                self.args.seed
                + (int(self.state.global_step) + 1) * 1_000_003
                + rollout_index * 97_409
            ) % (2**63 - 1)
            torch.manual_seed(rollout_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(rollout_seed)
        return super()._generate_single_turn(prompt_ids, images, multimodal_fields)


def completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return "".join(str(message.get("content", "")) for message in completion if isinstance(message, dict))
    return str(completion)


def phase_for_step(step: int, args: argparse.Namespace) -> tuple[int, int, float, float, float]:
    """Return phase, length cap, format weight, compression weight, and noise weight."""
    if step < args.phase1_steps:
        return 1, args.phase1_token_limit, args.phase1_format_weight, args.phase1_length_weight, 0.04
    if step < args.phase1_steps + args.phase2_steps:
        return 2, args.phase2_token_limit, args.phase2_format_weight, args.phase2_length_weight, 0.10
    return 3, args.phase3_token_limit, args.phase3_format_weight, args.phase3_length_weight, 0.18


def fsdp_config_for_model_family(family: str) -> dict[str, Any]:
    """Return an FSDP2 profile that shards each text decoder layer."""
    try:
        layer_class = FSDP_TRANSFORMER_LAYER_CLASSES[family]
    except KeyError as exc:
        raise ValueError(f"FSDP is not configured for model family: {family}") from exc
    return {
        "version": 2,
        "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
        "transformer_layer_cls_to_wrap": [layer_class],
        "activation_checkpointing": True,
        "reshard_after_forward": True,
        # Trainer.save_model needs a full state dict to save the PEFT adapter
        # in a standard Hugging Face directory for the final merge step.
        "state_dict_type": "FULL_STATE_DICT",
    }


def reference_token_length(reference: dict[str, Any], tokenizer) -> int:
    text = f"{STRATEGY_TAG}\n{json.dumps(reference, ensure_ascii=False, separators=(',', ':'))}\n{END_TAG}"
    return token_length(text, tokenizer)


def compression_target(reference_length: int, phase: int, phase_limit: int) -> int:
    """Compress progressively relative to each row's concise teacher plan."""
    if phase == 1:
        target = reference_length + 24
    elif phase == 2:
        target = reference_length
    else:
        # A 10% content compression is meaningful but still leaves enough
        # room for every required field.  Very short references are not
        # squeezed below the schema's practical floor.
        target = max(168, round(reference_length * 0.90))
    return max(1, min(phase_limit, target))


def compression_score(length: int, target: int) -> float:
    """Full credit at target; a strong, smooth penalty for verbose output."""
    if length <= 0:
        return -1.0
    if length <= target:
        return 1.0
    overflow_ratio = (length - target) / max(1, target)
    return max(-1.0, 1.0 - 2.5 * overflow_ratio)


def json_noise_tokens(text: str, tokenizer) -> int:
    """Count generated tokens outside the first complete plan JSON object."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            candidate, consumed = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if not isinstance(candidate, dict):
            continue
        if not isinstance(candidate.get("analysis"), dict) or not isinstance(candidate.get("strategy"), dict):
            continue
        outside = text[:start] + text[start + consumed :]
        outside = outside.replace(STRATEGY_TAG, "").replace(END_TAG, "").strip()
        return token_length(outside, tokenizer) if outside else 0
    return token_length(text, tokenizer)


def goal_progress_score(plan: dict[str, Any], item: dict[str, Any]) -> float:
    """Reward diagnosis of the goal gap and an actionable bridge across it.

    This combines row grounding with teacher-plan similarity. Exact repetition
    of the goal is unnecessary, while generic plans that ignore either the
    remaining resistance or the desired outcome cannot receive full credit.
    """
    analysis = plan.get("analysis", {})
    strategy = plan.get("strategy", {})
    reference = item.get("reference_plan", {})
    if isinstance(reference, str):
        try:
            reference = json.loads(reference)
        except json.JSONDecodeError:
            reference = {}
    reference_analysis = reference.get("analysis", {}) if isinstance(reference, dict) else {}
    reference_strategy = reference.get("strategy", {}) if isinstance(reference, dict) else {}

    strategy_text = " ".join(
        str(strategy.get(key, "")) for key in ("objective", "key_point", "next_step")
    )
    gap_text = " ".join(
        str(analysis.get(key, "")) for key in ("core_concern", "current_need", "strategy_focus")
    )
    gap_source = f"{item.get('latest_persuadee_signal', '')} {item.get('resistance_text', '')}"

    goal_grounding = keyword_recall(strategy_text, str(item.get("goal_text", "")), limit=None)
    gap_grounding = keyword_recall(gap_text, gap_source, limit=16)
    # The reference comparison supplies partial paraphrase credit and teaches
    # what a useful bridge looks like without requiring verbatim goal copying.
    bridge_similarity = sum(
        text_similarity(strategy.get(key, ""), reference_strategy.get(key, ""))
        for key in ("objective", "key_point", "next_step")
    ) / 3.0
    diagnosis_similarity = sum(
        text_similarity(analysis.get(key, ""), reference_analysis.get(key, ""))
        for key in ("core_concern", "current_need", "strategy_focus")
    ) / 3.0
    return (
        0.30 * goal_grounding
        + 0.25 * gap_grounding
        + 0.25 * bridge_similarity
        + 0.20 * diagnosis_similarity
    )


def score_completion_v1(
    completion: str,
    item: dict[str, Any],
    *,
    tokenizer,
    phase: int,
    phase_limit: int,
    format_weight: float,
    length_weight: float,
    noise_weight: float,
    correctness_threshold: float,
) -> dict[str, float]:
    """Score useful compression while making quality a hard prerequisite."""
    length = token_length(completion, tokenizer)
    plan, format_score = extract_plan_relaxed(completion)
    if plan is None:
        # Invalid generations usually run to the cap.  A stable negative
        # value keeps useful group variance without recreating the old -1 gate.
        return {
            "total": -0.35 + 0.02 * format_score,
            "valid": 0.0,
            "format": format_score,
            "schema": 0.0,
            "categorical": 0.0,
            "semantic": 0.0,
            "grounding": 0.0,
            "goal_progress": 0.0,
            "correctness": 0.0,
            "quality_gate": 0.0,
            "compression": -1.0,
            "length": float(length),
            "target_length": float(phase_limit),
            "reference_length": 0.0,
            "noise_tokens": float(length),
            "penalty": 0.35,
        }

    reference = item.get("reference_plan")
    if isinstance(reference, str):
        reference = json.loads(reference)
    if not isinstance(reference, dict):
        raise ValueError("GRPO row is missing reference_plan")

    schema = schema_score(plan)
    categorical = categorical_score(plan, reference)
    semantic = semantic_plan_score(plan, reference)
    grounding = grounding_score(plan, item)
    goal_progress = goal_progress_score(plan, item)
    stage_valid = str(plan.get("stage", "")).strip().lower() in VALID_STAGES

    # Semantic agreement preserves SFT knowledge; the increased grounding
    # share favors plans that address the actual goal and current resistance
    # instead of merely copying a generic teacher phrase or category label.
    correctness = 0.60 * semantic + 0.15 * categorical + 0.25 * grounding
    quality_gate = max(
        0.0,
        min(1.0, (correctness - (correctness_threshold - 0.08)) / 0.15),
    )
    # Compression is unavailable to incomplete or low-quality plans.  This is
    # the central guard against learning short empty JSON.
    quality_gate *= max(0.0, min(1.0, (schema - 0.80) / 0.20))

    reference_length = reference_token_length(reference, tokenizer)
    target_length = compression_target(reference_length, phase, phase_limit)
    compression = compression_score(length, target_length)
    noise_tokens = json_noise_tokens(completion, tokenizer)

    penalty = max(0.0, repetition_penalty(plan) - repetition_penalty(reference))
    if not stage_valid:
        penalty += 0.15
    if "persuader:" in completion.lower() or "persuadee:" in completion.lower():
        penalty += 0.12
    # Content below the preservation threshold is explicitly worse even when
    # it is short, while high-quality verbosity receives a stronger penalty.
    penalty += 0.45 * max(0.0, correctness_threshold - correctness)
    noise_ratio = min(1.0, noise_tokens / max(24.0, target_length * 0.35))
    penalty += noise_weight * quality_gate * noise_ratio

    # Use convex blends so strong samples do not all clip at 1.0. This keeps
    # a usable advantage between equally correct long and short generations.
    performance = (
        0.38 * semantic
        + 0.07 * categorical
        + 0.20 * grounding
        + 0.15 * goal_progress
        + 0.10 * schema
        + 0.10 * float(correctness >= correctness_threshold)
    )
    quality = (1.0 - format_weight) * performance + format_weight * format_score
    total = (
        (1.0 - length_weight) * quality
        + length_weight * quality_gate * compression
        - penalty
    )
    total = max(-1.0, min(1.0, total))
    return {
        "total": total,
        "valid": 1.0,
        "format": format_score,
        "schema": schema,
        "categorical": categorical,
        "semantic": semantic,
        "grounding": grounding,
        "goal_progress": goal_progress,
        "correctness": correctness,
        "quality_gate": quality_gate,
        "compression": compression,
        "length": float(length),
        "target_length": float(target_length),
        "reference_length": float(reference_length),
        "noise_tokens": float(noise_tokens),
        "penalty": penalty,
    }


def mean_details(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quality-preserving GRPO v1 with reference-relative compression."
    )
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
    parser.add_argument("--output-dir", default="runs/llama31/grpo_v1_adapter")
    parser.add_argument("--merged-output", default="runs/llama31/grpo_v1_merged")
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-7)
    parser.add_argument("--beta", type=float, default=0.08)
    parser.add_argument("--phase1-steps", type=int, default=100)
    parser.add_argument("--phase2-steps", type=int, default=100)
    parser.add_argument("--phase1-token-limit", type=int, default=360)
    parser.add_argument("--phase2-token-limit", type=int, default=220)
    parser.add_argument("--phase3-token-limit", type=int, default=128)
    parser.add_argument("--phase1-format-weight", type=float, default=0.15)
    parser.add_argument("--phase2-format-weight", type=float, default=0.08)
    parser.add_argument("--phase3-format-weight", type=float, default=0.05)
    parser.add_argument("--phase1-length-weight", type=float, default=0.08)
    parser.add_argument("--phase2-length-weight", type=float, default=0.25)
    parser.add_argument("--phase3-length-weight", type=float, default=0.40)
    parser.add_argument("--correctness-threshold", type=float, default=0.58)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device-map", choices=("auto",), default=None)
    parser.add_argument(
        "--distributed-fsdp",
        action="store_true",
        help=(
            "Use two or more torchrun ranks with FSDP2 parameter sharding. "
            "Do not combine with --device-map auto."
        ),
    )
    parser.add_argument(
        "--distributed-tp",
        action="store_true",
        help=(
            "Use all torchrun ranks as one native tensor-parallel model so the same "
            "logical batch is computed jointly across GPUs. Currently supports Gemma4."
        ),
    )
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
    # v2 deliberately compresses the final phase to 128 tokens.  Keep the
    # validation contract in sync with that configured practical floor.
    if not (token_limits[0] >= token_limits[1] >= token_limits[2] >= 128):
        raise ValueError("phase token limits must decrease monotonically and phase 3 must be at least 128")
    format_weights = (args.phase1_format_weight, args.phase2_format_weight, args.phase3_format_weight)
    if not all(0.0 <= weight <= 1.0 for weight in format_weights):
        raise ValueError("phase format weights must be between 0 and 1")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.distributed_fsdp and args.distributed_tp:
        raise ValueError("--distributed-fsdp and --distributed-tp are mutually exclusive.")
    if args.distributed_fsdp and world_size < 2:
        raise ValueError("--distributed-fsdp requires torchrun with at least two processes.")
    if args.distributed_tp and world_size < 2:
        raise ValueError("--distributed-tp requires torchrun with at least two processes.")
    if args.distributed_fsdp and args.device_map is not None:
        raise ValueError("--distributed-fsdp cannot be combined with --device-map auto.")
    if args.distributed_tp and args.device_map is not None:
        raise ValueError("--distributed-tp cannot be combined with --device-map auto.")

    rank = int(os.environ.get("RANK", "0"))
    # Each FSDP rank owns different prompts/generation groups, so its sampling
    # stream must differ. Single-process runs retain the exact requested seed.
    seed_everything(args.seed + rank if args.distributed_fsdp else args.seed)
    family = resolve_model_family(args.sft_merged, args.model_name)
    if args.distributed_tp and family != "gemma4":
        raise ValueError("--distributed-tp is currently supported only with --model_name gemma4.")
    tokenizer = load_tokenizer(args.sft_merged, padding_side="left", family=family)
    print(f"Using model profile: {args.model_name} -> {family}")
    device_map = args.device_map
    if args.distributed_fsdp:
        print(
            f"Using FSDP2 distributed profile across {world_size} torchrun ranks "
            f"with {FSDP_TRANSFORMER_LAYER_CLASSES[family]} wrapping",
            flush=True,
        )
    elif args.distributed_tp:
        print(
            f"Using native tensor parallelism: one logical model/batch split across "
            f"{world_size} torchrun ranks",
            flush=True,
        )
    elif family in {"gemma4", "ministral3"} and device_map is None and torch.cuda.is_available():
        device_map = "auto"
        print(f"Using text-only {family} profile with device_map=auto")
    model = load_causal_model(
        args.sft_merged,
        precision=args.precision,
        device_map=device_map,
        family=family,
        distributed_tp=args.distributed_tp,
    )
    if family == "gemma4":
        # GRPO prompts are text-only. Gemma4's vision/audio towers account for
        # roughly 0.48B frozen parameters and are never called without media
        # inputs, but FSDP would still shard and all-gather them. The final
        # merge reloads the intact SFT checkpoint, so removing them here only
        # reduces transient training memory.
        multimodal_backbone = getattr(model, "model", None)
        removed_towers = []
        for component in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            if multimodal_backbone is not None and getattr(multimodal_backbone, component, None) is not None:
                setattr(multimodal_backbone, component, None)
                removed_towers.append(component)
        if removed_towers:
            print(f"Disabled unused Gemma4 modalities for text-only GRPO: {', '.join(removed_towers)}", flush=True)
    model.resize_token_embeddings(len(tokenizer), mean_resizing=family not in {"gemma4", "ministral3"})
    model = get_peft_model(
        model,
        # The merged SFT checkpoint already contains the trained strategy-tag
        # embeddings. Re-wrapping those rows with PEFT TrainableTokens would
        # materialize a full large-vocabulary embedding copy every forward.
        make_lora_config(tokenizer, train_special_tokens=False),
        # PEFT normally promotes LoRA weights from bf16/fp16 to fp32. Keep
        # adapters in the selected base-model precision in both single-process
        # and FSDP training; with the default precision this means bf16 LoRA.
        autocast_adapter_dtype=False,
    )
    merge_base_model = args.sft_merged
    print(f"Starting GRPO v1 from merged SFT model {args.sft_merged} with a fresh trainable LoRA adapter")

    rows = read_rows(args.train_file)
    dataset_rows = []
    for row in rows:
        prepared = dict(row)
        prompt_messages = []
        system_prompt = getattr(tokenizer, "persuasion_system_prompt", None)
        if system_prompt:
            prompt_messages.append({"role": "system", "content": system_prompt})
        prompt = f"{row['prompt'].rstrip()}\n\n{GOAL_PROGRESS_INSTRUCTION}"
        prompt_messages.append({"role": "user", "content": prompt})
        prepared["prompt"] = prompt_messages
        dataset_rows.append(prepared)
    dataset = Dataset.from_list(dataset_rows)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    resume_checkpoint = resolve_resume_checkpoint(args.resume_from_checkpoint, output_dir)
    if args.resume_from_checkpoint == "auto" and resume_checkpoint is None:
        print(f"No checkpoint found in {output_dir}; starting GRPO v1 from scratch")
    elif resume_checkpoint is not None:
        sync_checkpoint_schedule(
            resume_checkpoint,
            save_steps=args.save_steps,
            logging_steps=args.logging_steps,
        )
        print(f"Resuming GRPO v1 from {resume_checkpoint}")

    reward_log = output_dir / "reward_log.jsonl"
    reward_state = {"calls": 0}
    is_log_process = not (args.distributed_fsdp or args.distributed_tp) or rank == 0

    def reward_fn(completions, **kwargs):
        trainer_state = kwargs.get("trainer_state")
        step = int(getattr(trainer_state, "global_step", 0))
        phase, phase_limit, format_weight, length_weight, noise_weight = phase_for_step(step, args)
        batch_size = len(completions)
        items = []
        for index in range(batch_size):
            item = {}
            for key, values in kwargs.items():
                if isinstance(values, (list, tuple)) and len(values) == batch_size:
                    item[key] = values[index]
            items.append(item)
        details = [
            score_completion_v1(
                completion_text(completion),
                item,
                tokenizer=tokenizer,
                phase=phase,
                phase_limit=phase_limit,
                format_weight=format_weight,
                length_weight=length_weight,
                noise_weight=noise_weight,
                correctness_threshold=args.correctness_threshold,
            )
            for completion, item in zip(completions, items)
        ]
        reward_state["calls"] += 1
        if is_log_process and reward_state["calls"] % args.logging_steps == 0:
            summary = mean_details(details)
            summary.update(
                {
                    "global_step": step,
                    "phase": phase,
                    "phase_limit": phase_limit,
                    "format_weight": format_weight,
                    "length_weight": length_weight,
                    "noise_weight": noise_weight,
                    "reward_std": reward_std([row["total"] for row in details]),
                }
            )
            with reward_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary) + "\n")
        return [detail["total"] for detail in details]

    if args.distributed_fsdp:
        # The checkpoint and adapters are already stored in the requested
        # low precision. Accelerate's mixed-precision mode otherwise promotes
        # only trainable parameters to fp32 before FSDP2 wrapping, producing
        # an invalid mixed-dtype shard.
        os.environ["ACCELERATE_MIXED_PRECISION"] = "no"

    # TRL otherwise batches one generation slice for every gradient-
    # accumulation step (8 per rank with the defaults). Use the smallest
    # global batch that still contains complete GRPO comparison groups. This
    # substantially reduces Gemma4 KV-cache and attention memory under FSDP.
    generation_batch_size = None
    if args.distributed_fsdp:
        global_micro_batch = args.batch_size * world_size
        generation_batch_size = math.lcm(global_micro_batch, args.num_generations)
    elif args.distributed_tp:
        # GRPOConfig derives steps_per_generation before Trainer constructs its
        # TP-aware data loader, so at that point it still sees WORLD_SIZE ranks.
        # Compensate for that bookkeeping factor. Accelerate later gives every
        # TP rank the same samples; this produces one complete logical group of
        # num_generations rather than splitting that group between ranks.
        generation_batch_size = world_size * math.lcm(args.batch_size, args.num_generations)

    train_args = GRPOConfig(
        output_dir=str(output_dir),
        max_steps=args.max_steps,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.08,
        num_generations=args.num_generations,
        generation_batch_size=generation_batch_size,
        # Phase 1 leaves generous room for a complete plan.  The later phases
        # progressively compress it, with phase 3 staying just above the 168-
        # token structural floor required by the full JSON schema.
        max_completion_length=args.phase1_token_limit,
        temperature=args.temperature,
        top_p=args.top_p,
        # Gemma4's no-cache decoding can leave the attention mask one token
        # ahead at the maximum generation boundary. Cache only applies to the
        # no-grad rollout; TRL explicitly disables it for training log-probs.
        generation_kwargs={"use_cache": True},
        beta=args.beta,
        epsilon=0.1,
        loss_type="dr_grpo",
        scale_rewards="none",
        mask_truncated_completions=False,
        max_grad_norm=0.2,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        log_completions=True,
        num_completions_to_print=2,
        # The model and LoRA parameters are already loaded in the requested
        # dtype. Enabling Trainer mixed precision under Accelerate FSDP2
        # upcasts only trainable parameters to fp32, which creates an invalid
        # mixed-dtype shard. Run FSDP directly in the model's native dtype.
        bf16=args.precision == "bf16" and not args.distributed_fsdp,
        fp16=args.precision == "fp16" and not args.distributed_fsdp,
        # FSDP2 uses activation checkpointing from fsdp_config instead. Using
        # both would add redundant all-gathers during the backward pass.
        gradient_checkpointing=not args.distributed_fsdp,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        chat_template_kwargs=getattr(tokenizer, "persuasion_chat_template_kwargs", {}),
        fsdp=args.distributed_fsdp,
        fsdp_config=fsdp_config_for_model_family(family) if args.distributed_fsdp else None,
    )
    # Keep the established GRPOTrainer path unchanged for ordinary single-GPU
    # and FSDP runs.  The TP subclass is needed only when native tensor
    # parallelism was explicitly requested.
    trainer_class = TensorParallelGRPOTrainer if args.distributed_tp else GRPOTrainer
    trainer = trainer_class(
        model=model,
        reward_funcs=reward_fn,
        args=train_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    accelerator = trainer.accelerator
    if args.distributed_tp:
        if getattr(trainer.model, "tp_size", 1) != world_size:
            raise RuntimeError(
                f"Tensor-parallel model reports tp_size={getattr(trainer.model, 'tp_size', None)}, "
                f"but torchrun WORLD_SIZE={world_size}."
            )
        if trainer.is_world_process_zero:
            print(
                f"Tensor-parallel check passed: tp_size={trainer.model.tp_size}; "
                "all ranks share each logical batch",
                flush=True,
            )
        # GRPOTrainer normally assigns a different sampling seed to every
        # distributed rank. TP ranks participate in one generate() call and
        # must therefore make the same sampling decision at every token.
        seed_everything(args.seed)
    if args.distributed_fsdp:
        target_dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }[args.precision]
        # With beta > 0, TRL adds a frozen ``ref`` copy of the initial LoRA
        # adapter during GRPOTrainer construction. PEFT creates that copy in
        # fp32 by default even when the policy adapter is bf16/fp16. Normalize
        # it before FSDP2 performs its lazy parameter-group initialization.
        for parameter in trainer.model.parameters():
            if parameter.is_floating_point() and parameter.dtype != target_dtype:
                parameter.data = parameter.data.to(dtype=target_dtype)

        parameters_by_dtype: dict[torch.dtype, list[str]] = {}
        for name, parameter in trainer.model.named_parameters():
            if parameter.is_floating_point():
                parameters_by_dtype.setdefault(parameter.dtype, []).append(name)
        parameter_dtypes = set(parameters_by_dtype)
        if accelerator.mixed_precision != "no" or len(parameter_dtypes) != 1:
            dtype_examples = {
                str(dtype): names[:8]
                for dtype, names in parameters_by_dtype.items()
            }
            raise RuntimeError(
                "FSDP2 must keep all model and LoRA parameters in one native dtype; "
                f"Accelerate mixed_precision={accelerator.mixed_precision!r}, "
                f"parameter dtypes={sorted(map(str, parameter_dtypes))}, "
                f"examples={dtype_examples}."
            )
        if trainer.is_world_process_zero:
            print(
                "FSDP2 native-precision check passed: "
                f"mixed_precision=no, parameter dtype={next(iter(parameter_dtypes))}",
                flush=True,
            )
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    trainer.save_model(str(output_dir))
    if trainer.is_world_process_zero:
        tokenizer.save_pretrained(output_dir)
    trainer.save_state()
    accelerator.wait_for_everyone()

    if not args.skip_merge and trainer.is_world_process_zero:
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
        print(f"GRPO v1 merged model saved to {merged_output}")
    if args.distributed_fsdp or args.distributed_tp:
        accelerator.wait_for_everyone()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
