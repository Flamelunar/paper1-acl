"""Local Hugging Face model setup for PMM; no remote/API model is used."""

from __future__ import annotations

import random
from pathlib import Path

import torch
from peft import LoraConfig
from transformers import AddedToken, AutoModelForCausalLM, AutoTokenizer

from .schema import SPECIAL_TAGS

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_tokenizer(model_path: str | Path, *, padding_side: str = "right", add_strategy_tokens: bool = True):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    if add_strategy_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": [AddedToken(tag, normalized=False, special=True) for tag in SPECIAL_TAGS]})
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def load_model(model_path: str | Path, *, precision: str = "bf16"):
    if precision == "bf16" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        precision = "fp32"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, trust_remote_code=True, dtype=dtype)
    model.config.use_cache = False
    return model


def make_lora_config(tokenizer, *, rank: int = 32, alpha: int = 64, dropout: float = 0.1,
                     train_special_tokens: bool = True) -> LoraConfig:
    if not train_special_tokens:
        return LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none", task_type="CAUSAL_LM",
                          target_modules=list(LORA_TARGETS))
    token_ids = [tokenizer.convert_tokens_to_ids(tag) for tag in SPECIAL_TAGS]
    return LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none", task_type="CAUSAL_LM",
                      target_modules=list(LORA_TARGETS), trainable_token_indices={"embed_tokens": token_ids, "lm_head": token_ids})
