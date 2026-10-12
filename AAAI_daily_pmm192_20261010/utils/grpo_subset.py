"""Validate an unchanged, complete scenario subset of the original SFT corpus."""
from pathlib import Path
import json
from utils.artifacts import sha256_file
from utils.training_data import read_rows


def validate_grpo_subset(train_file, manifest_file, expected_parent_sha256):
    manifest_path = Path(manifest_file)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parent = Path(manifest["parent_train_file"])
    if manifest["parent_train_sha256"] != expected_parent_sha256:
        raise ValueError("GRPO subset parent does not match the SFT training corpus")
    if sha256_file(parent) != expected_parent_sha256:
        raise ValueError("GRPO parent corpus fingerprint changed")
    if sha256_file(train_file) != manifest["train_file_sha256"]:
        raise ValueError("GRPO subset fingerprint changed")
    original = read_rows(str(parent))
    selected = read_rows(str(train_file))
    groups = set(manifest["selected_group_ids"])
    expected_rows = [r for r in original if r["group_id"] in groups]
    if selected != expected_rows:
        raise ValueError("GRPO subset must preserve every original turn and target in source order")
    if len(groups) != 1000 or len({r["group_id"] for r in selected}) != 1000:
        raise ValueError("GRPO subset must contain exactly 1000 original scenario groups")
    if len(selected) != manifest["samples"]:
        raise ValueError("GRPO subset row count differs from its manifest")
    return {"manifest_sha256": sha256_file(manifest_path),
            "parent_train_sha256": expected_parent_sha256,
            "scenario_groups": len(groups), "samples": len(selected)}
