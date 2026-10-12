"""Optional local implementations of the paper's Eq. 18--19 semantic metrics.

These are intentionally opt-in: no checkpoint is downloaded, and the token
overlap proxies elsewhere in the report are never labelled BERT-F1/SemScore.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class LocalSemanticScorer:
    bertscore_model: str | None = None
    semscore_model: str | None = None
    device: str = "auto"
    max_input_tokens: int = 512

    def __post_init__(self) -> None:
        self._models: dict[str, tuple[Any, Any, Any]] = {}

    def _load(self, path: str) -> tuple[Any, Any, Any]:
        if path in self._models:
            return self._models[path]
        if not Path(path).is_dir():
            raise FileNotFoundError(f"Local semantic metric model path does not exist: {path}")
        import torch
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
        model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=True).eval()
        target_device = "cuda" if self.device == "auto" and torch.cuda.is_available() else ("cpu" if self.device == "auto" else self.device)
        model.to(target_device)
        self._models[path] = (model, tokenizer, torch)
        return self._models[path]

    @staticmethod
    def _hidden(outputs: Any) -> Any:
        return outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]

    def _encode_pair(self, path: str, prediction: str, reference: str) -> tuple[Any, Any, Any, Any]:
        model, tokenizer, torch = self._load(path)
        encoded = tokenizer([prediction, reference], padding=True, truncation=True, max_length=self.max_input_tokens, return_tensors="pt")
        device = model.get_input_embeddings().weight.device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            hidden = self._hidden(model(**encoded))
        special = torch.zeros_like(encoded["attention_mask"], dtype=torch.bool)
        for token_id in tokenizer.all_special_ids:
            special |= encoded["input_ids"].eq(token_id)
        valid = encoded["attention_mask"].bool() & ~special
        return hidden[0][valid[0]], hidden[1][valid[1]], torch, valid

    def bertscore_f1(self, prediction: str, reference: str) -> float | None:
        if not self.bertscore_model:
            return None
        pred, ref, torch, _ = self._encode_pair(self.bertscore_model, prediction, reference)
        if pred.numel() == 0 or ref.numel() == 0:
            return 0.0
        pred = torch.nn.functional.normalize(pred.float(), p=2, dim=-1)
        ref = torch.nn.functional.normalize(ref.float(), p=2, dim=-1)
        similarity = pred @ ref.transpose(0, 1)
        precision, recall = similarity.max(dim=1).values.mean(), similarity.max(dim=0).values.mean()
        return float((2 * precision * recall / (precision + recall)).item()) if float(precision + recall) else 0.0

    def semscore(self, prediction: str, reference: str) -> float | None:
        if not self.semscore_model:
            return None
        pred, ref, torch, _ = self._encode_pair(self.semscore_model, prediction, reference)
        if pred.numel() == 0 or ref.numel() == 0:
            return 0.0
        pred_sentence, ref_sentence = pred.float().mean(dim=0), ref.float().mean(dim=0)
        return float(torch.nn.functional.cosine_similarity(pred_sentence, ref_sentence, dim=0).item())
