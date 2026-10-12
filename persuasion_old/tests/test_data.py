from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from persuasion_imad.constants import END_TAG, STRATEGY_TAG
from persuasion_imad.data import (
    CompletionOnlyDataset,
    build_psychological_plan,
    grouped_split,
    latest_persuadee_turn,
    parse_tagged_plan,
    scenario_key,
)


def plan() -> dict:
    return {
        "stage": "acceptance",
        "analysis": {
            "barrier_type": "risk_commitment",
            "inferred_belief": "the commitment may be risky",
            "underlying_desire": "make progress without avoidable risk",
            "core_concern": "worries about commitment",
            "current_need": "a reversible trial with a clear exit",
            "readiness": "near_acceptance",
            "strategy_focus": "offer a reversible trial",
        },
        "strategy": {
            "objective": "secure a small trial",
            "approach": "reduce risk",
            "key_point": "the trial is reversible",
            "next_step": "try it once this week",
            "success_signal": "agrees to one trial",
            "avoid": "pressure or guarantees",
        },
    }


def tagged(value: dict) -> str:
    return f"{STRATEGY_TAG}\n{json.dumps(value)}\n{END_TAG}"


class TinyTokenizer:
    eos_token_id = 99
    pad_token_id = 0
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(1, len(text.split()) + 1))


class DataTests(unittest.TestCase):
    def test_parse_tagged_plan_requires_full_schema(self) -> None:
        self.assertEqual(parse_tagged_plan(tagged(plan())), plan())
        self.assertIsNone(parse_tagged_plan(f"{STRATEGY_TAG}{{}}{END_TAG}"))

    def test_grouped_split_never_leaks_scenarios(self) -> None:
        rows = []
        for scenario in range(20):
            for source in range(3):
                rows.append({"prompt": f"p-{scenario}-{source}", "prompt_context": {"task_text": f"task-{scenario}"}})
        splits = grouped_split(rows, val_ratio=0.2, test_ratio=0.2, seed=7)
        key_sets = [{scenario_key(row) for row in split} for split in splits.values()]
        self.assertFalse(key_sets[0] & key_sets[1] or key_sets[0] & key_sets[2] or key_sets[1] & key_sets[2])
        self.assertEqual(sum(map(len, splits.values())), len(rows))

    def test_sft_masks_only_prompt_and_keeps_completion(self) -> None:
        row = {"item_id": "x", "prompt": "one two three four five", "completion": "six seven"}
        example = CompletionOnlyDataset([row], TinyTokenizer(), max_length=6)[0]
        self.assertEqual(example["input_ids"].shape, torch.Size([6]))
        self.assertEqual(example["labels"].tolist(), [-100, -100, -100, 1, 2, 99])

    def test_latest_persuadee_turn_uses_full_prompt_instead_of_truncated_metadata(self) -> None:
        row = {
            "prompt": "Dialogue history:\npersuadee: first\npersuader: reply\npersuadee: full latest concern and condition\n",
            "latest_persuadee_signal": "full latest con",
        }
        self.assertEqual(latest_persuadee_turn(row), "full latest concern and condition")

    def test_psychological_plan_extracts_current_need_and_concern(self) -> None:
        source = plan()
        row = {
            "prompt": (
                "Dialogue history:\npersuadee: The trial sounds useful, but I still need independent evidence "
                "before I commit.\n"
            ),
            "target_text": "content: try it; belief: it may help; desire: reduce stress safely.",
            "resistance_text": "content: wait; belief: the trial may be risky; desire: avoid unnecessary risk.",
            "stage": "acceptance",
            "barrier_type": "proof_credibility",
            "readiness": "near_acceptance",
        }
        result = build_psychological_plan(source, row)
        self.assertEqual(result["analysis"]["inferred_belief"], "the trial may be risky")
        self.assertEqual(result["analysis"]["underlying_desire"], "reduce stress safely")
        self.assertEqual(result["analysis"]["core_concern"], "I still need independent evidence before I commit")
        self.assertIn("credible evidence", result["analysis"]["current_need"])


if __name__ == "__main__":
    unittest.main()
