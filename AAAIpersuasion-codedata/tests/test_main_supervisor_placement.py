import unittest

from scripts.main_supervisor import generation_placement, generation_placement_valid


def gpu(index: int, free_gib: int, utilization: int = 100) -> dict[str, int]:
    return {
        "index": index,
        "free_mib": free_gib * 1024,
        "utilization_percent": utilization,
    }


class GenerationPlacementTests(unittest.TestCase):
    def test_single_card_fallback_waits_for_bf16_judge_capacity(self):
        snapshot = [
            gpu(0, 81, 0),
            gpu(1, 5, 0),
            gpu(2, 5, 0),
            gpu(3, 5, 0),
            gpu(4, 5, 0),
        ]

        self.assertIsNone(generation_placement(snapshot, "zero_shot"))

    def test_two_card_placement_rejects_insufficient_colocation_memory(self):
        snapshot = [
            gpu(0, 39),
            gpu(1, 43),
            gpu(2, 5, 0),
            gpu(3, 5, 0),
            gpu(4, 20),
        ]

        self.assertIsNone(generation_placement(snapshot, "zero_shot"))

    def test_two_card_placement_accepts_pair_and_judge_headroom(self):
        snapshot = [
            gpu(0, 39),
            gpu(1, 64),
            gpu(2, 5, 0),
            gpu(3, 5, 0),
            gpu(4, 20),
        ]

        placement = generation_placement(snapshot, "zero_shot")

        self.assertIsNotNone(placement)
        cards, _flags = placement
        self.assertEqual(cards, [1, 0])
        self.assertTrue(generation_placement_valid(snapshot, cards, "zero_shot"))
