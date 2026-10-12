"""Shared training/inference chat rendering, including plain base checkpoints."""
from __future__ import annotations

import inspect
from typing import Any


def chat_kwargs(tokenizer: Any) -> dict[str, Any]:
    """HF 5.12 supports template arguments through **kwargs.

    Some custom/older tokenizers have a closed signature. Inspect that
    signature instead of retrying all TypeErrors (which can hide a broken
    template). Qwen3.5 thinking is disabled wherever the API supports it.
    """
    parameters = inspect.signature(tokenizer.apply_chat_template).parameters
    if "enable_thinking" in parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
        return {"enable_thinking": False}
    if "template_kwargs" in parameters:
        return {"template_kwargs": {"enable_thinking": False}}
    return {}


def render_chat(tokenizer: Any, prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt.rstrip()}], tokenize=False,
            add_generation_prompt=True, **chat_kwargs(tokenizer))
    return (getattr(tokenizer, "bos_token", "") or "") + prompt.rstrip() + "\n"
