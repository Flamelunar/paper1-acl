from __future__ import annotations

import unittest

from scripts.train_parallel_supervisor import choose_gpu, snapshot_candidate


class ParallelSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = [
            {"index": 0, "free_mib": 8 * 1024, "utilization_percent": 99},
            {"index": 1, "free_mib": 62 * 1024, "utilization_percent": 50},
            {"index": 2, "free_mib": 5 * 1024, "utilization_percent": 0},
            {"index": 3, "free_mib": 5 * 1024, "utilization_percent": 0},
            {"index": 4, "free_mib": 21 * 1024, "utilization_percent": 100},
        ]

    def test_shares_a_quiet_card_only_with_extra_memory_headroom(self):
        self.assertEqual(choose_gpu(self.snapshot, {0: 1, 1: 1, 4: 1}), 1)
        self.assertTrue(snapshot_candidate(self.snapshot, 1, existing_jobs=1))

        low_headroom = [{**gpu, "free_mib": 44 * 1024} if gpu["index"] == 1 else gpu
                        for gpu in self.snapshot]
        self.assertIsNone(choose_gpu(low_headroom, {1: 1}))
        self.assertFalse(snapshot_candidate(low_headroom, 1, existing_jobs=1))

    def test_never_assigns_a_third_training_job_to_one_card(self):
        self.assertIsNone(choose_gpu(self.snapshot, {1: 2}))
        self.assertFalse(snapshot_candidate(self.snapshot, 1, existing_jobs=2))


if __name__ == "__main__":
    unittest.main()
