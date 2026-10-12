#!/usr/bin/env python3
"""Build a balanced, duplicate-free CToMPersu cross-domain evaluation set."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


DEFAULT_DOMAINS = ["Education", "Lifestyle", "Career", "Technology", "Business"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/eval/CToMPersu.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/CToMPersu_top5_balanced_500.json"),
    )
    parser.add_argument("--per-domain", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260722)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list in {args.input}, got {type(rows).__name__}.")

    rng = random.Random(args.seed)
    candidates = {}
    for domain in DEFAULT_DOMAINS:
        indices = [
            index
            for index, row in enumerate(rows)
            if domain in row.get("scenario", {}).get("domain", [])
        ]
        rng.shuffle(indices)
        candidates[domain] = indices

    # Greedily reserve a unique row for each requested domain.  The candidate
    # pools are large enough that this yields exactly the requested balance.
    used = set()
    selected_by_domain = {}
    for domain in DEFAULT_DOMAINS:
        selected = []
        for index in candidates[domain]:
            if index not in used:
                selected.append(index)
                used.add(index)
                if len(selected) == args.per_domain:
                    break
        if len(selected) != args.per_domain:
            raise RuntimeError(
                f"Only found {len(selected)} unique rows for {domain}; "
                f"need {args.per_domain}."
            )
        selected_by_domain[domain] = selected

    selected_rows = []
    for domain in DEFAULT_DOMAINS:
        for index in selected_by_domain[domain]:
            row = dict(rows[index])
            row["cross_domain_primary_domain"] = domain
            row["cross_domain_source_index"] = index
            selected_rows.append(row)
    rng.shuffle(selected_rows)

    all_domains = Counter(
        domain
        for row in selected_rows
        for domain in row.get("scenario", {}).get("domain", [])
    )
    primary_counts = Counter(row["cross_domain_primary_domain"] for row in selected_rows)
    manifest = {
        "description": "Balanced CToMPersu cross-domain evaluation set.",
        "source_file": str(args.input),
        "seed": args.seed,
        "requested_domains": DEFAULT_DOMAINS,
        "per_domain": args.per_domain,
        "total_items": len(selected_rows),
        "primary_domain_counts": dict(primary_counts),
        "all_domain_label_counts": dict(all_domains.most_common()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Keep the test file itself in the same list format as test_500.json so
    # all existing generators and metrics can consume it directly.
    args.output.write_text(json.dumps(selected_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(selected_rows)} unique rows to {args.output}")
    print(f"Wrote selection manifest to {manifest_path}")
    print("Primary allocation:", dict(primary_counts))


if __name__ == "__main__":
    main()
