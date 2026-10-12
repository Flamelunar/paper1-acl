"""Full weight/tokenizer fingerprints with fast immutable-snapshot verification."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Iterable
from concurrent.futures import ThreadPoolExecutor
import hashlib
from utils.artifacts import sha256_file, hash_object


def inspect_model(path: str | Path, *, dtype: str = "bf16", device_map: str = "auto", role: str = "",
                  include_weights: bool = True) -> dict:
    root = Path(path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if not (root / "config.json").is_file() or not (root / "tokenizer_config.json").is_file():
        raise ValueError(f"Missing model or tokenizer configuration: {root}")
    weights = sorted([p for p in root.iterdir() if p.suffix in {".safetensors", ".bin"} and p.is_file()])
    if include_weights and not weights:
        raise ValueError(f"No local weight shards found: {root}")
    files = sorted({p for p in root.iterdir() if p.is_file() and (p.suffix in {".json", ".jinja", ".model", ".txt"}
                   or (include_weights and p in weights))})
    def fingerprint(p: Path):
        stat = p.stat()
        digest = sha256_file(p)
        return p.name, {"sha256": digest, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    # Model shards are independent immutable files. Hash them concurrently so
    # the initial freeze does not spend tens of minutes waiting on one shard.
    workers = min(8, max(1, len(files)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        entries = dict(pool.map(fingerprint, files))
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    return {"role": role, "path": str(root), "model_type": config.get("model_type"),
        "architectures": config.get("architectures"), "revision": "local full-file snapshot",
        "dtype": dtype, "device_map": device_map, "files": entries,
        "fingerprint_kind": "sha256_full_weights" if include_weights else "metadata_only",
        "checkpoint_hash": hash_object({name: e["sha256"] for name, e in entries.items()})}


def build(paths: dict[str, str], *, dtype: str = "bf16", device_map: str = "auto", include_weights: bool = True) -> dict:
    cache, models = {}, {}
    for role, path in paths.items():
        absolute = str(Path(path).resolve())
        if absolute not in cache:
            cache[absolute] = inspect_model(path, dtype=dtype, device_map=device_map, include_weights=include_weights)
        models[role] = {**cache[absolute], "role": role}
    return {"schema_version": "model-manifest-v2", "models": models, "manifest_hash": hash_object(models)}


def verify_manifest(path: str | Path, required_paths: Iterable[str], *, full_rehash: bool = False) -> None:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    models = data.get("models", {})
    if data.get("manifest_hash") != hash_object(models):
        raise ValueError("Model manifest checksum mismatch")
    needed = {str(Path(p).resolve()) for p in required_paths if p}
    available = {m["path"]: m for m in models.values()}
    if needed - set(available):
        raise ValueError(f"Model manifest missing required paths: {sorted(needed - set(available))}")
    for root in needed:
        model = available[root]
        if model.get("fingerprint_kind") != "sha256_full_weights":
            raise ValueError("Metadata-only fingerprints cannot lock a main-experiment checkpoint")
        actual = {p.name for p in Path(root).iterdir() if p.is_file() and p.suffix in {".safetensors", ".bin"}}
        recorded = {n for n in model["files"] if Path(n).suffix in {".safetensors", ".bin"}}
        if actual != recorded:
            raise ValueError(f"Checkpoint shard list changed: {root}")
        for name, entry in model["files"].items():
            p = Path(root) / name
            stat = p.stat()
            if stat.st_size != entry["size"] or stat.st_mtime_ns != entry["mtime_ns"]:
                raise ValueError(f"Frozen model file changed: {p}")
            # All small configuration/tokenizer files are verified each time.
            # Large immutable shards use size/mtime unless explicitly rehashed.
            if full_rehash or p.suffix not in {".bin", ".safetensors"}:
                if sha256_file(p) != entry["sha256"]:
                    raise ValueError(f"Frozen model checksum changed: {p}")
