#!/usr/bin/env python3
"""Freeze a seeded, domain-balanced subset of complete held-out scenarios.

Reference dialogues remain offline judge inputs. Live dialogue history is empty.
This script does not load models or change any training files.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_frozen(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError(f"Refusing to replace a different frozen artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=249)
    parser.add_argument("--seed", type=int, default=20261007)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from utils.build_trajectory_data import _scenario_id
    from evaluation.modern_pipeline import normalize_item

    source = json.loads(args.source.read_text(encoding="utf-8"))
    if not isinstance(source, list) or not 0 < args.count <= len(source):
        raise ValueError("Source must be a scenario list with sufficient items")
    groups = defaultdict(list)
    seen_ids, seen_groups = set(), set()
    for row in source:
        index = row.get("cross_domain_source_index")
        scenario = row.get("scenario")
        if type(index) is not int or not isinstance(scenario, dict):
            raise ValueError("A complete scenario and stable raw source index are required")
        for key in ("background", "goal", "persuader", "persuadee"):
            if not isinstance(scenario.get(key), str) or not scenario[key].strip():
                raise ValueError(f"Incomplete scenario {index}: {key}")
        domain = row.get("cross_domain_primary_domain")
        if not isinstance(domain, str) or not domain:
            raise ValueError(f"Missing primary domain: {index}")
        group_id = _scenario_id(scenario)
        if index in seen_ids or group_id in seen_groups:
            raise ValueError("Duplicate source index or scenario content")
        seen_ids.add(index)
        seen_groups.add(group_id)
        if not isinstance(row.get("dialog"), list) or not row["dialog"]:
            raise ValueError(f"Missing offline reference dialogue: {index}")
        # The source references have variable length and occasional empty rows.
        # Keep them intact; normalize_item records its existing reference audit.
        # Never select scenarios by the outcome or length of these references.
        groups[domain].append(row)
    domains = sorted(groups)
    base, extra = divmod(args.count, len(domains))
    # Seeded remainder assignment avoids choosing the 49-item domain by results.
    rng = random.Random(args.seed)
    remainder_order = domains[:]
    rng.shuffle(remainder_order)
    quotas = {domain: base + int(domain in remainder_order[:extra]) for domain in domains}
    selected = []
    for domain in domains:
        pool = sorted(groups[domain], key=lambda row: row["cross_domain_source_index"])
        if len(pool) < quotas[domain]:
            raise ValueError(f"Insufficient domain {domain}")
        for original in rng.sample(pool, quotas[domain]):
            row = deepcopy(original)
            row["id"] = f"ctompersu_{row['cross_domain_source_index']:05d}"
            row["initial_history"] = []
            selected.append(row)
    rng.shuffle(selected)
    selected_indices = {row["cross_domain_source_index"] for row in selected}
    selected_groups = {_scenario_id(row["scenario"]) for row in selected}
    split_audit = {}
    for split in ("train", "validation", "test"):
        path = args.training_dir / f"structured_strategy_{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        overlapping = [row["id"] for row in rows if row["source_index"] in selected_indices or row["group_id"] in selected_groups]
        if overlapping:
            raise ValueError(f"Selected evaluation scenarios overlap {split}: {overlapping[:3]}")
        split_audit[split] = {"sha256": digest(path), "examples": len(rows), "overlap_scenarios": 0}
    pairs = [normalize_item(row, i) for i, row in enumerate(selected)]
    assert len(pairs) == args.count and len({p[0]["id"] for p in pairs}) == args.count
    assert all(not public["initial_history"] for public, _ in pairs)
    assert all(public["_offline_reference_persuader_replies"] for public, _ in pairs)
    write_frozen(args.output, selected)
    manifest = {
        "schema_version": "balanced-complete-scenario-subset-v1",
        "source": str(args.source.resolve()), "source_sha256": digest(args.source),
        "source_count": len(source), "output": str(args.output.resolve()),
        "output_sha256": digest(args.output), "count": args.count, "seed": args.seed,
        "sampling": "uniform seeded sampling without replacement within primary domains; seeded remainder assignment",
        "source_domain_counts": dict(Counter(row["cross_domain_primary_domain"] for row in source)),
        "selected_domain_counts": dict(sorted(Counter(row["cross_domain_primary_domain"] for row in selected).items())),
        "max_domain_count_difference": max(quotas.values()) - min(quotas.values()),
        "initial_history_policy": "empty; start every live dialogue from its scenario",
        "reference_policy": "original dialog preserved intact for offline judging only",
        "training_split_audit": split_audit,
        "ordered_scenario_ids": [row["id"] for row in selected],
        "ordered_source_indices": [row["cross_domain_source_index"] for row in selected],
    }
    write_frozen(args.output.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
