from __future__ import annotations

import json
import unittest

from utils.strategy_pmm import cycle_for_step, parse_strategy_plan, score_strategy_completion


FULL = {"analysis": {"belief": "likely useful", "desire": "save time", "concern": "cost is high"},
        "stage": 1,
        "strategy": {"key direction": "reduce effort", "recommended_action": "offer a short first step"}}
COMPACT = {"stage": 1, "strategy": FULL["strategy"]}


class WhitespaceTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class StrategyPMMTrainingTests(unittest.TestCase):
    def test_curriculum_boundaries_are_512_256_0(self):
        self.assertEqual([cycle_for_step(step, 400).analysis_budget
                          for step in (0, 132, 133, 265, 266, 399)],
                         [512, 512, 256, 256, 0, 0])

    def test_parser_enforces_analysis_schema_per_cycle(self):
        self.assertEqual(parse_strategy_plan(json.dumps(FULL), 512)["stage"], 1)
        self.assertIsNone(parse_strategy_plan(json.dumps(FULL), 0))
        self.assertEqual(parse_strategy_plan(json.dumps(COMPACT), 0), COMPACT)
        malformed = {**FULL, "analysis": {"belief": "b", "desire": "d", "anticipated_reaction": "c"}}
        self.assertIsNone(parse_strategy_plan(json.dumps(malformed), 256))

    def test_reward_uses_matching_strategy_reference_and_analysis_length(self):
        cycle = cycle_for_step(0, 400)
        item = {"reference_completion": json.dumps(FULL),
                "goal_text": "reduce effort offer a short first step"}
        reward = score_strategy_completion(json.dumps(FULL), item, cycle=cycle,
                                           tokenizer=WhitespaceTokenizer())
        self.assertEqual((reward.format, reward.length, reward.pmm), (1.0, 1.0, 1.0))
        compact_item = {"reference_completion": json.dumps(FULL),
                        "goal_text": "reduce effort offer a short first step"}
        compact_reward = score_strategy_completion(json.dumps(COMPACT), compact_item,
            cycle=cycle_for_step(399, 400), tokenizer=WhitespaceTokenizer())
        self.assertEqual((compact_reward.format, compact_reward.length, compact_reward.pmm), (1.0, 1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
