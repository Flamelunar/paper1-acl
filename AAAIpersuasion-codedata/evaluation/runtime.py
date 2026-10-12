"""Lazy HF inference and configurable external judge clients; no implicit calls."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Any, Protocol
from urllib.request import Request, urlopen
from utils.chat import render_chat


class TextRunner(Protocol):
    def generate(self, prompt: str, *, max_new_tokens: int, temperature: float = 0.0,
                 top_p: float = 1.0, seed: int | None = None) -> tuple[str, int]: ...


@dataclass
class LocalHFRunner:
    model_path: str
    device: str = "auto"
    precision: str = "bf16"
    max_input_tokens: int = 4096
    _loaded: bool = False
    last_usage: dict[str, Any] = field(default_factory=dict, init=False)

    def _load(self) -> None:
        if self._loaded:
            return
        if not Path(self.model_path).is_dir():
            raise FileNotFoundError(f"Local model not found: {self.model_path}")
        import torch
        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True, trust_remote_code=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        config = AutoConfig.from_pretrained(self.model_path, local_files_only=True, trust_remote_code=True)
        # Qwen3.5-9B is distributed as a conditional-generation architecture.
        # Loading it through the CausalLM auto registry is not portable.
        if config.model_type == "qwen3_5":
            cls = getattr(transformers, "Qwen3_5ForConditionalGeneration", None)
            if cls is None:
                raise RuntimeError("This Transformers version does not support Qwen3_5ForConditionalGeneration")
        else:
            cls = AutoModelForCausalLM
        dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[self.precision]
        kwargs = {"local_files_only": True, "trust_remote_code": True, "dtype": dtype}
        if self.device == "auto":
            kwargs["device_map"] = "auto"
        self.model = cls.from_pretrained(self.model_path, **kwargs).eval()
        if self.device != "auto":
            self.model.to(self.device)
        self.torch = torch
        self._loaded = True

    def unload(self) -> None:
        if not self._loaded:
            return
        import gc
        torch = self.torch
        del self.model
        del self.tokenizer
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            for device in range(torch.cuda.device_count()):
                torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

    def generate(self, prompt: str, *, max_new_tokens: int, temperature: float = 0.0,
                 top_p: float = 1.0, seed: int | None = None) -> tuple[str, int]:
        self._load()
        rendered = render_chat(self.tokenizer, prompt)
        encoded = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
        input_count = int(encoded["input_ids"].shape[1])
        if input_count > self.max_input_tokens:
            raise ValueError(f"Prompt has {input_count} tokens, exceeds frozen limit {self.max_input_tokens}; refusing silent history truncation")
        device = self.model.get_input_embeddings().weight.device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        kwargs = {"do_sample": temperature > 0, "max_new_tokens": max_new_tokens,
                  "pad_token_id": self.tokenizer.pad_token_id}
        # Keep a checkpoint's multi-token end-of-turn configuration (Llama,
        # Gemma instruction checkpoints). Only supply tokenizer EOS if absent.
        if getattr(getattr(self.model, "generation_config", None), "eos_token_id", None) is None:
            kwargs["eos_token_id"] = self.tokenizer.eos_token_id
        if temperature > 0:
            kwargs.update(temperature=temperature, top_p=top_p)
        if seed is not None:
            # Calls are serial. Seed all visible CUDA RNGs, preserving their
            # states with fork_rng so sharded generation is reproducible too.
            devices = list(range(self.torch.cuda.device_count())) if self.torch.cuda.is_available() else []
            with self.torch.random.fork_rng(devices=devices):
                self.torch.manual_seed(seed)
                with self.torch.no_grad():
                    output = self.model.generate(**encoded, **kwargs)
        else:
            with self.torch.no_grad():
                output = self.model.generate(**encoded, **kwargs)
        generated = output[0][input_count:]
        count = int(generated.shape[0])
        self.last_usage = {"input_tokens": input_count, "output_tokens": count,
                           "token_usage_source": "local_tokenizer", "seed_supported": True,
                           "precision": self.precision}
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip(), count


@dataclass
class OpenAICompatibleRunner:
    """User-specified API ID and endpoint; credentials stay in the environment.

    protocol can be chat_completions or responses. Optional sampling/seed
    fields are opt-in because reasoning-model gateways differ in support.
    Errors propagate and are recorded by the request ledger; no hidden retry.
    """
    model: str
    base_url: str
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float = 120.0
    protocol: str = "chat_completions"
    token_parameter: str = "max_completion_tokens"
    send_sampling: bool = False
    send_seed: bool = False
    last_usage: dict[str, Any] = field(default_factory=dict, init=False)

    def generate(self, prompt: str, *, max_new_tokens: int, temperature: float = 0.0,
                 top_p: float = 1.0, seed: int | None = None) -> tuple[str, int]:
        if self.protocol not in {"chat_completions", "responses"}:
            raise ValueError("API protocol must be chat_completions or responses")
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"Missing environment variable {self.api_key_env}")
        if self.protocol == "responses":
            suffix = "/responses"
            payload: dict[str, Any] = {"model": self.model, "input": prompt, "max_output_tokens": max_new_tokens,
                                       "store": False}
        else:
            suffix = "/chat/completions"
            if self.token_parameter not in {"max_tokens", "max_completion_tokens"}:
                raise ValueError("Unsupported chat token parameter")
            payload = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                       self.token_parameter: max_new_tokens}
        if self.send_sampling:
            payload.update(temperature=temperature, top_p=top_p)
        if self.send_seed and seed is not None:
            payload["seed"] = seed
        base = self.base_url.rstrip("/")
        endpoint = base if base.endswith(suffix) else base + suffix
        request = Request(endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"}, method="POST")
        with urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        if self.protocol == "responses":
            pieces = [part["text"] for msg in body.get("output", []) if msg.get("type") == "message"
                      for part in msg.get("content", []) if part.get("type") == "output_text"]
            text = "".join(pieces)
        else:
            choices = body.get("choices", [])
            text = choices[0].get("message", {}).get("content", "") if choices else ""
            if isinstance(text, list):
                text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
        usage = body.get("usage", {})
        input_tokens = usage.get("prompt_tokens", usage.get("input_tokens"))
        output_tokens = usage.get("completion_tokens", usage.get("output_tokens"))
        self.last_usage = {"input_tokens": input_tokens, "output_tokens": output_tokens,
                           "token_usage_source": "api_usage" if usage else "unavailable",
                           "seed_supported": self.send_seed, "response_id": body.get("id"),
                           "returned_model": body.get("model"), "service_fingerprint": body.get("system_fingerprint")}
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("API judge returned no visible text (possibly token budget exhausted by reasoning)")
        return text.strip(), int(output_tokens or 0)
