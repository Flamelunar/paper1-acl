"""Local-only transport for sharing frozen BF16 inference weights."""
from dataclasses import dataclass, field
import json
from typing import Any
from urllib.request import Request, build_opener, ProxyHandler
from urllib.parse import urlparse

LOCAL_OPENER = build_opener(ProxyHandler({}))


@dataclass
class SharedLocalRunner:
    model_path: str
    endpoint: str
    precision: str = "bf16"
    max_input_tokens: int = 4096
    timeout: float = 1800.0
    last_usage: dict[str, Any] = field(default_factory=dict, init=False)
    _checked: bool = field(default=False, init=False)

    def _load(self):
        if self._checked:
            return
        parsed = urlparse(self.endpoint)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}:
            raise ValueError("Shared inference must use a local loopback endpoint")
        with LOCAL_OPENER.open(self.endpoint.rstrip("/") + "/health", timeout=10) as response:
            health = json.load(response)
        if (health.get("precision") != self.precision
                or health.get("max_input_tokens") != self.max_input_tokens
                or self.model_path not in health.get("model_paths", [])
                or health.get("status") != "ready"):
            raise ValueError("Shared inference model/precision/input contract mismatch")
        self._checked = True

    def generate(self, prompt, *, max_new_tokens, temperature=0.0, top_p=1.0, seed=None):
        self._load()
        payload = {"model_path": self.model_path, "prompt": prompt,
                   "max_new_tokens": max_new_tokens, "temperature": temperature,
                   "top_p": top_p, "seed": seed}
        request = Request(self.endpoint.rstrip("/") + "/generate",
                          data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        with LOCAL_OPENER.open(request, timeout=self.timeout) as response:
            body = json.load(response)
        if (body.get("model_path") != self.model_path
                or body.get("precision") != self.precision
                or not isinstance(body.get("text"), str)
                or type(body.get("output_tokens")) is not int):
            raise ValueError("Malformed shared-local inference response")
        self.last_usage = dict(body["usage"])
        self.last_usage["inference_backend"] = "shared_local_hf_v1"
        return body["text"], body["output_tokens"]
