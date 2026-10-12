"""Content fingerprints and atomic writes for experiment contracts."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hash_object(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def code_fingerprint(root: Path) -> str:
    entries = {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*.py"))
               if not any(part in {"tests", ".venv", "runs", "outputs", "__pycache__"} for part in p.parts)}
    # MA2P release templates and frozen KB are part of the model inputs.
    for p in sorted((root / "baselines" / "ma2p").rglob("*")):
        if p.is_file():
            entries[str(p.relative_to(root))] = sha256_file(p)
    return hash_object(entries)


def last_records(records: list[dict[str, Any]], key: str = "id") -> list[dict[str, Any]]:
    latest = {}
    for r in records:
        latest[r[key]] = r
    return list(latest.values())


def check_lock(path: Path, contract: dict[str, Any]) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != contract:
            raise ValueError("Evaluation configuration differs from existing output directory; choose a new directory")
    else:
        write_json(path, contract)
