from __future__ import annotations

import random
import json
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig
from transformers import (
    AddedToken,
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

from .constants import LORA_TARGET_MODULES, SPECIAL_TAGS


# These checkpoints expose a conditional-generation wrapper with a vision
# tower.  Our data contains text only, so LoRA must be restricted to the text
# decoder.  Keeping these patterns in a profile rather than changing the
# generic target names prevents Llama/Qwen-style text checkpoints from being
# affected.
_TEXT_DECODER_TARGETS = {
    "gemma4": (
        r"(?:^|\.)(?:model\.)?language_model\.layers\.\d+\."
        r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))$"
    ),
    "ministral3": (
        r"(?:^|\.)(?:model\.)?language_model\.(?:model\.)?layers\.\d+\."
        r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))$"
    ),
}
TEXT_ONLY_SYSTEM_PROMPT = (
    "This is a text-only training task. Do not use or describe tools, images, audio, video, "
    "or other multimodal capabilities. Respond directly with the requested text."
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_family(path: str | Path) -> str:
    """Identify the model family needed for loading and distributed wrapping."""
    checkpoint = Path(path)
    candidates = [checkpoint]
    adapter_config = checkpoint / "adapter_config.json"
    if adapter_config.is_file():
        try:
            base_path = json.loads(adapter_config.read_text(encoding="utf-8")).get("base_model_name_or_path")
            if base_path:
                candidates.append(Path(str(base_path)))
        except (OSError, ValueError, TypeError):
            pass

    for candidate in candidates:
        config_path = candidate / "config.json"
        if config_path.is_file():
            try:
                model_type = str(json.loads(config_path.read_text(encoding="utf-8")).get("model_type", "")).lower()
            except (OSError, ValueError, TypeError):
                model_type = ""
            if model_type == "gemma4":
                return "gemma4"
            if model_type in {"mistral3", "ministral3"}:
                return "ministral3"
            if model_type == "qwen2":
                return "qwen2"
            # A valid model_type is authoritative.  In particular,
            # TokenizersBackend is shared by several text-only checkpoints and
            # must not cause a Llama config to be mistaken for Ministral3.
            if model_type:
                return "generic"

        tokenizer_config = candidate / "tokenizer_config.json"
        if tokenizer_config.is_file():
            try:
                tokenizer_data = json.loads(tokenizer_config.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                tokenizer_data = {}
            processor = str(tokenizer_data.get("processor_class", "")).lower()
            tokenizer_class = str(tokenizer_data.get("tokenizer_class", "")).lower()
            if "gemma4" in processor or "gemma" in tokenizer_class:
                return "gemma4"
            if "pixtral" in processor or tokenizer_class == "tokenizersbackend":
                return "ministral3"
    return "generic"


def resolve_model_family(path: str | Path, model_name: str | None = None) -> str:
    """Resolve an optional CLI model name to the internal loading profile."""
    if model_name in {None, "auto"}:
        return model_family(path)
    aliases = {
        "llama3.1": "generic",
        "llama31": "generic",
        "gemma4": "gemma4",
        "ministral3": "ministral3",
        "qwen2.5": "qwen2",
        "qwen25": "qwen2",
    }
    try:
        return aliases[model_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported model name: {model_name}") from exc


def _tokenizer_kwargs(path: str | Path, family: str) -> dict[str, Any]:
    checkpoint = Path(path)
    if not any((checkpoint / name).exists() for name in ("tokenizer.json", "tokenizer_config.json", "spiece.model")):
        raise FileNotFoundError(
            f"{checkpoint} is not a HuggingFace checkpoint/tokenizer directory. "
            "Pass the actual base model directory, not an experiment output directory."
        )
    kwargs: dict[str, Any] = {"local_files_only": True, "trust_remote_code": True}
    if family == "gemma4":
        # Gemma4 ships a tokenizer.json; explicitly select that backend rather
        # than falling back to a SentencePiece conversion.
        kwargs["use_fast"] = True
    elif family == "ministral3":
        # Required by the Tekken tokenizer in current Transformers releases.
        kwargs["fix_mistral_regex"] = True
    return kwargs


def load_tokenizer(
    path: str | Path,
    *,
    padding_side: str = "right",
    family: str | None = None,
):
    family = family or model_family(path)
    tokenizer = AutoTokenizer.from_pretrained(path, **_tokenizer_kwargs(path, family))
    added = [AddedToken(tag, normalized=False, special=True) for tag in SPECIAL_TAGS]
    tokenizer.add_special_tokens({"additional_special_tokens": added})
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    # `render_prompt` and GRPO use these attributes to opt out of Gemma4
    # thinking and Ministral3's long tool/multimodal default system prompt.
    tokenizer.persuasion_model_family = family
    # TRL supplies ``tools=None`` itself when rendering prompts.  Keeping it
    # here would pass the same keyword twice; only Gemma4's thinking switch
    # needs to be provided by this pipeline.
    tokenizer.persuasion_chat_template_kwargs = {"enable_thinking": False} if family == "gemma4" else {}
    tokenizer.persuasion_system_prompt = TEXT_ONLY_SYSTEM_PROMPT if family == "ministral3" else None
    tokenizer.persuasion_lora_target_modules = _TEXT_DECODER_TARGETS.get(family, LORA_TARGET_MODULES)
    return tokenizer


def special_token_ids(tokenizer) -> list[int]:
    ids = [tokenizer.convert_tokens_to_ids(tag) for tag in SPECIAL_TAGS]
    if any(token_id is None or token_id < 0 for token_id in ids):
        raise ValueError("strategy special tokens were not registered")
    return ids


def _gemma4_tensor_parallel_plan(path: str | Path) -> dict[str, str]:
    """Build the scalar-safe, text-decoder-only TP plan for Gemma4."""
    from transformers.integrations.tensor_parallel import ALL_PARALLEL_STYLES, RowwiseParallel

    class ScalarSafeRowwiseParallel(RowwiseParallel):
        """Replicate scalar checkpoint entries instead of trying to shard them."""

        def shard_tensor(self, param, tensor_idx=None, device=None, dtype=None):
            ndim = param.dim() if isinstance(param, torch.Tensor) else len(param.get_shape())
            if ndim == 0:
                return param[...].to(device=device, dtype=dtype)
            return super().shard_tensor(
                param,
                tensor_idx=tensor_idx,
                device=device,
                dtype=dtype,
            )

    # Transformers 5.12's stock rowwise checkpoint loader assumes every
    # tensor has at least one dimension. Gemma4 includes scalar entries, so a
    # zero-dimensional tensor must be replicated across TP ranks.
    ALL_PARALLEL_STYLES.register("rowwise_scalar_safe", ScalarSafeRowwiseParallel())

    config = AutoConfig.from_pretrained(
        path,
        local_files_only=True,
        trust_remote_code=True,
    )
    text_config = getattr(config, "text_config", None)
    base_plan = getattr(text_config, "base_model_tp_plan", None)
    if not base_plan:
        raise ValueError("This Gemma4 checkpoint does not provide a native tensor-parallel plan.")

    plan = {}
    for name, style in base_plan.items():
        # E4B is dense. Its generic Gemma4 config also lists MoE expert paths,
        # which do not exist in this checkpoint and should not enter the plan.
        if ".experts" in name:
            continue
        if style == "rowwise":
            style = "rowwise_scalar_safe"
        plan[f"model.language_model.{name}"] = style
    return plan


def load_causal_model(
    path: str | Path,
    *,
    precision: str = "bf16",
    device_map: str | None = None,
    family: str | None = None,
    distributed_tp: bool = False,
):
    if precision == "bf16" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        precision = "fp32"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    family = family or model_family(path)
    kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": True,
        "dtype": dtype,
    }
    if device_map:
        kwargs["device_map"] = device_map
    if distributed_tp:
        if family != "gemma4":
            raise ValueError("Native tensor parallelism is currently configured only for Gemma4.")
        kwargs["tp_plan"] = _gemma4_tensor_parallel_plan(path)
    # Ministral3 is not registered in AutoModelForCausalLM.  Gemma4 maps to
    # the same conditional class today, but using the multimodal auto class
    # makes both profiles explicit and future-proof.  No image/audio input is
    # ever supplied by this training pipeline.
    model_class = AutoModelForImageTextToText if family in {"gemma4", "ministral3"} else AutoModelForCausalLM
    model = model_class.from_pretrained(path, **kwargs)
    if distributed_tp:
        # The custom style is needed only while checkpoint scalars are loaded.
        # Restore the standard name so PEFT installs its native rowwise LoRA
        # sharding/synchronization hooks on these already-sharded layers.
        for module in model.modules():
            if getattr(module, "_hf_tp_plan", None) == "rowwise_scalar_safe":
                module._hf_tp_plan = "rowwise"
        if isinstance(getattr(model, "tp_plan", None), dict):
            model.tp_plan = {
                name: "rowwise" if style == "rowwise_scalar_safe" else style
                for name, style in model.tp_plan.items()
            }
    model.config.use_cache = False
    if hasattr(model, "generation_config"):
        model.generation_config.use_cache = False
    return model


def make_lora_config(
    tokenizer,
    *,
    rank: int = 32,
    alpha: int = 64,
    dropout: float = 0.10,
    target_modules: list[str] | tuple[str, ...] | str | None = None,
    train_special_tokens: bool = True,
) -> LoraConfig:
    selected_targets = target_modules or getattr(tokenizer, "persuasion_lora_target_modules", LORA_TARGET_MODULES)
    kwargs: dict[str, Any] = {}
    if train_special_tokens:
        token_ids = special_token_ids(tokenizer)
        # Declaring both modules is correct for either embedding layout. PEFT
        # shares one token adapter automatically when the checkpoint ties its
        # input/output weights, and keeps two independent adapters when it does
        # not. A bare list targets only the input embedding on untied models.
        kwargs["trainable_token_indices"] = {
            "embed_tokens": token_ids,
            "lm_head": token_ids,
        }
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=selected_targets if isinstance(selected_targets, str) else list(selected_targets),
        task_type="CAUSAL_LM",
        bias="none",
        **kwargs,
    )
