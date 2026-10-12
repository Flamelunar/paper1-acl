from __future__ import annotations

import sys
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_grpo import phase_for_step


class ScheduleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.args = Namespace(
            phase1_steps=150,
            phase2_steps=150,
            phase1_token_limit=448,
            phase2_token_limit=336,
            phase3_token_limit=272,
            phase1_structure_weight=0.25,
            phase2_structure_weight=0.10,
            phase3_structure_weight=0.03,
            phase1_length_weight=0.04,
            phase2_length_weight=0.12,
            phase3_length_weight=0.24,
        )

    def test_three_phase_boundaries(self) -> None:
        self.assertEqual(phase_for_step(0, self.args), (1, 448, 0.25, 0.04))
        self.assertEqual(phase_for_step(149, self.args), (1, 448, 0.25, 0.04))
        self.assertEqual(phase_for_step(150, self.args), (2, 336, 0.10, 0.12))
        self.assertEqual(phase_for_step(299, self.args), (2, 336, 0.10, 0.12))
        self.assertEqual(phase_for_step(300, self.args), (3, 272, 0.03, 0.24))
        self.assertEqual(phase_for_step(399, self.args), (3, 272, 0.03, 0.24))


if __name__ == "__main__":
    unittest.main()
