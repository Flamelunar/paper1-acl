from __future__ import annotations

import argparse
from pathlib import Path

from persuasion_imad.constants import ANALYSIS_KEYS, END_TAG, SCHEMA_VERSION, STRATEGY_KEYS, STRATEGY_TAG
from persuasion_imad.data import compact_grpo_row, compact_sft_row, grouped_split, scenario_key, split_summary
from persuasion_imad.io import read_rows, write_json, write_jsonl

DEFAULT_SOURCE = Path("data/raw")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create leakage-free paired SFT/GRPO splits.")
    parser.add_argument("--sft-source", default=str(DEFAULT_SOURCE / "train_sft_3150.json"))
    parser.add_argument("--grpo-source", default=str(DEFAULT_SOURCE / "train_grpo_3150.json"))
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sft_rows = read_rows(args.sft_source)
    grpo_rows = read_rows(args.grpo_source)
    grpo_by_id = {row["item_id"]: row for row in grpo_rows}
    if len(grpo_by_id) != len(grpo_rows):
        raise ValueError("duplicate item_id in GRPO source")
    if {row["item_id"] for row in sft_rows} != set(grpo_by_id):
        raise ValueError("SFT and GRPO sources do not contain the same item_id values")
    for row in sft_rows:
        if scenario_key(row) != scenario_key(grpo_by_id[row["item_id"]]):
            raise ValueError(f"scenario mismatch for {row['item_id']}")

    splits = grouped_split(sft_rows, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed)
    output_dir = Path(args.output_dir)
    manifest: dict[str, object] = {
        "seed": args.seed,
        "schema": {
            "version": SCHEMA_VERSION,
            "tags": [STRATEGY_TAG, END_TAG],
            "analysis_keys": list(ANALYSIS_KEYS),
            "strategy_keys": list(STRATEGY_KEYS),
        },
        "sources": {"sft": str(Path(args.sft_source).resolve()), "grpo": str(Path(args.grpo_source).resolve())},
        "splits": split_summary(splits),
    }
    for split, rows in splits.items():
        write_jsonl(output_dir / f"sft_{split}.jsonl", (compact_sft_row(row) for row in rows))
        write_jsonl(
            output_dir / f"grpo_{split}.jsonl",
            (compact_grpo_row(grpo_by_id[row["item_id"]]) for row in rows),
        )
    write_json(output_dir / "manifest.json", manifest)
    print(f"Wrote leakage-free data to {output_dir}")
    for split, details in manifest["splits"].items():
        print(f"{split}: {details}")


if __name__ == "__main__":
    main()
