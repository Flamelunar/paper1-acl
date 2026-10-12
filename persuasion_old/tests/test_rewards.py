from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from persuasion_imad.constants import END_TAG, STRATEGY_TAG
from persuasion_imad.rewards import keyword_recall, score_completion, semantic_plan_score, token_f1


REFERENCE = {
    "stage": "acceptance",
    "analysis": {
        "barrier_type": "habit_consistency",
        "inferred_belief": "missing one day may cause the habit to fail",
        "underlying_desire": "reduce stress with a sustainable routine",
        "core_concern": "fear of losing consistency after missing a day",
        "current_need": "a forgiving recovery plan after lapses",
        "readiness": "near_acceptance",
        "strategy_focus": "make recovery after a lapse easy",
    },
    "strategy": {
        "objective": "turn willingness into a small trial",
        "approach": "normalize lapses and use an existing cue",
        "key_point": "missing once does not end the habit",
        "next_step": "try two minutes after morning coffee tomorrow",
        "success_signal": "Jane agrees to one low risk trial",
        "avoid": "pressure guarantees and all or nothing framing",
    },
}


def tagged(plan: dict) -> str:
    return f"{STRATEGY_TAG}\n{json.dumps(plan)}\n{END_TAG}"


def item() -> dict:
    return {
        "reference_plan": REFERENCE,
        "goal_text": "persuade Jane to try meditation",
        "target_text": "practice mindfulness meditation",
        "resistance_text": "worried about time and consistency",
        "latest_persuadee_signal": "two minutes sounds manageable but I worry about consistency if I miss once",
    }


class RewardTests(unittest.TestCase):
    def test_reference_plan_scores_above_generic_plan(self) -> None:
        generic = json.loads(json.dumps(REFERENCE))
        for section in ("analysis", "strategy"):
            for key in generic[section]:
                if key not in {"barrier_type", "readiness"}:
                    generic[section][key] = "provide a useful and supportive response"
        self.assertGreater(semantic_plan_score(REFERENCE, REFERENCE), semantic_plan_score(generic, REFERENCE))
        self.assertGreater(
            score_completion(tagged(REFERENCE), item(), token_limit=300).total,
            score_completion(tagged(generic), item(), token_limit=300).total,
        )

    def test_invalid_text_is_penalized_but_length_target_does_not_break_parsing(self) -> None:
        self.assertLess(score_completion("plain answer", item()).total, 0)
        over_limit = score_completion(tagged(REFERENCE), item(), token_limit=5)
        self.assertEqual(over_limit.valid, 1)
        self.assertEqual(over_limit.length_score, 0)

    def test_json_without_special_tokens_still_receives_content_reward(self) -> None:
        decoded_by_trl = "noise before JSON\n" + json.dumps(REFERENCE) + "\nnoise after JSON"
        scored = score_completion(decoded_by_trl, item(), token_limit=300)
        self.assertEqual(scored.valid, 1)
        self.assertGreater(scored.total, 0)
        self.assertLess(scored.format, 1)

    def test_token_f1_is_bounded(self) -> None:
        self.assertEqual(token_f1("small reversible trial", "reversible small trial"), 1.0)
        self.assertEqual(token_f1("unrelated", "reversible small trial"), 0.0)

    def test_goal_recall_keeps_all_goal_words(self) -> None:
        goal = "persuade Mark to support the proposal for a new public park in the city"
        self.assertEqual(keyword_recall("public park city", goal, limit=None), 3 / 8)


if __name__ == "__main__":
    unittest.main()
