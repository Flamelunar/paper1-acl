from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_grpo import (
    CurriculumCallback,
    CurriculumPromptDataset,
    CurriculumState,
    active_cycle,
    completion_text,
    validate_grpo_rows,
)
from utils.rewards import cycle_for_step, format_reward, length_reward, score_completion
from utils.schema import END_TAG, STRATEGY_TAG, parse_tagged_plan, serialize_plan
from utils.training_data import CompletionOnlyDataset


FULL = {
    "stage": 1,
    "analysis": {
        "belief": "The proposal may be financially risky.",
        "desire": "Keep the downside controlled.",
        "anticipated_reaction": "May consider a small reversible trial.",
    },
    "strategy": {
        "key direction": "Address risk before discussing upside.",
        "recommended_action": "Offer a small allocation with a fixed stop-loss.",
    },
}
FINAL = {"stage": 1, "strategy": FULL["strategy"]}


class TinyTokenizer:
    eos_token_id = 99
    pad_token_id = 0
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(1, len(text.split()) + 1))

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "decoded"


class MarkerTokenizer:
    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "plain json" if skip_special_tokens else serialize_plan(FINAL)


class TrainingContractTests(unittest.TestCase):
    def test_curriculum_matches_paper_budgets_and_weights(self) -> None:
        self.assertEqual((cycle_for_step(0, 400).analysis_budget, cycle_for_step(133, 400).analysis_budget,
                          cycle_for_step(266, 400).analysis_budget), (512, 256, 0))
        self.assertEqual((cycle_for_step(0, 400).format_weight, cycle_for_step(133, 400).format_weight,
                          cycle_for_step(266, 400).format_weight), (1.0, 0.5, 0.1))

    def test_phase_three_requires_analysis_omission_and_never_limits_strategy(self) -> None:
        full_text, final_text = serialize_plan(FULL), serialize_plan(FINAL)
        self.assertIsNotNone(parse_tagged_plan(full_text, analysis_budget=512))
        self.assertIsNone(parse_tagged_plan(full_text, analysis_budget=0))
        self.assertEqual(format_reward(final_text, analysis_budget=0), 1.0)
        self.assertEqual(length_reward(final_text, analysis_budget=0), 1.0)
        verbose = dict(FINAL)
        verbose["strategy"] = dict(FINAL["strategy"], **{"recommended_action": "evidence " * 1000})
        self.assertEqual(length_reward(serialize_plan(verbose), analysis_budget=0), 1.0)

    def test_partial_format_reward_uses_a_fixed_cycle_denominator(self) -> None:
        malformed = f"{STRATEGY_TAG}\nnot json\n{END_TAG}"
        self.assertAlmostEqual(format_reward(malformed, analysis_budget=512), 0.9 * 3 / 12)

        missing = {**FULL, "strategy": {"key direction": FULL["strategy"]["key direction"]}}
        self.assertAlmostEqual(format_reward(serialize_plan(missing), analysis_budget=512), 0.9 * 11 / 12)

        # The final cycle has nine fixed checks; retaining analysis fails the
        # dedicated omission check while the other eight checks still pass.
        self.assertAlmostEqual(format_reward(serialize_plan(FULL), analysis_budget=0), 0.9 * 8 / 9)

    def test_eq3_combines_format_length_and_pmm(self) -> None:
        item = {"reference_plan": FULL, "goal_text": "persuade Mark to consider a small controlled Tesla investment"}
        cycle = cycle_for_step(0, 400)
        score = score_completion(serialize_plan(FULL), item, cycle=cycle, tokenizer=TinyTokenizer())
        self.assertEqual(score.format, 1.0)
        self.assertEqual(score.length, 1.0)
        # The reference is exact for analysis/strategy/constraints; the goal
        # term remains deliberately independent (Eq. 8), so it need not be 1.
        self.assertGreater(score.pmm, 0.4)
        self.assertAlmostEqual(score.total, cycle.format_weight + score.length + score.pmm)

    def test_sft_is_completion_only(self) -> None:
        row = {"prompt": "one two three four five", "completion": "six seven"}
        item = CompletionOnlyDataset([row], TinyTokenizer(), max_length=6)[0]
        self.assertEqual(item["labels"].tolist(), [-100, -100, -100, 1, 2, 99])

    def test_grpo_data_contract(self) -> None:
        validate_grpo_rows([{"prompt": "context", "reference_plan": FULL, "goal_text": "a goal"}])
        with self.assertRaises(ValueError):
            validate_grpo_rows([{"prompt": "context", "reference_plan": FULL}])

    def test_rollout_prompt_switches_to_analysis_free_schema(self) -> None:
        state = CurriculumState(400)
        dataset = CurriculumPromptDataset([{"prompt": "context", "reference_plan": FULL, "goal_text": "a goal"}], state)
        state.set_step(0)
        self.assertIn("at most 512 tokens", dataset[0]["prompt"][0]["content"])
        state.set_step(266)
        item = dataset[0]
        prompt = item["prompt"][0]["content"]
        self.assertIn("omit `analysis` entirely", prompt)
        self.assertIn('"strategy"', prompt)
        self.assertEqual(item["curriculum_cycle"], 3)

    def test_callback_state_keeps_prompt_and_reward_on_the_same_cycle(self) -> None:
        shared = CurriculumState(400)
        callback = CurriculumCallback(shared)
        control = object()
        # on_step_end is deliberately used to prepare the next dataloader
        # fetch, whose global step will be 266.
        callback.on_step_end(None, SimpleNamespace(global_step=266), control)
        dataset = CurriculumPromptDataset([{"prompt": "context", "reference_plan": FULL, "goal_text": "a goal"}], shared)
        item = dataset[0]
        self.assertEqual(shared.cycle.index, 3)
        self.assertEqual(active_cycle(shared, [item["curriculum_cycle"]]).index, 3)
        with self.assertRaises(RuntimeError):
            active_cycle(shared, [1])

    def test_reward_reconstructs_special_boundary_tags_from_trl_token_ids(self) -> None:
        # TRL's supplied completion string has special tags stripped; the raw
        # completion_ids preserve them for our format/schema reward.
        self.assertEqual(
            completion_text("plain json", completion_ids=[1, 2], tokenizer=MarkerTokenizer()),
            serialize_plan(FINAL),
        )


if __name__ == "__main__":
    unittest.main()
