import unittest

from scripts.main_supervisor import early_ready_generation_jobs


class EarlyReadyGenerationTests(unittest.TestCase):
    def test_only_base_methods_are_ready_without_training(self):
        jobs = [{"name": f"{backbone}-{method}-r0"}
                for backbone in ("qwen25", "llama31", "gemma2")
                for method in ("zero_shot", "sft", "ma2p", "grpo_only", "sft_grpo", "ours")]

        selected = early_ready_generation_jobs(jobs, lambda _backbone: False)

        self.assertEqual(
            [job["name"] for job in selected],
            [f"{backbone}-{method}-r0"
             for backbone in ("qwen25", "llama31", "gemma2")
             for method in ("zero_shot", "ma2p")],
        )

    def test_sft_method_is_ready_only_for_verified_backbones(self):
        jobs = [{"name": f"{backbone}-{method}-r0"}
                for backbone in ("qwen25", "llama31", "gemma2")
                for method in ("zero_shot", "sft", "ma2p")]

        selected = early_ready_generation_jobs(jobs, lambda backbone: backbone == "qwen25")

        self.assertEqual(
            [job["name"] for job in selected],
            ["qwen25-zero_shot-r0", "qwen25-sft-r0", "qwen25-ma2p-r0",
             "llama31-zero_shot-r0", "llama31-ma2p-r0",
             "gemma2-zero_shot-r0", "gemma2-ma2p-r0"],
        )
