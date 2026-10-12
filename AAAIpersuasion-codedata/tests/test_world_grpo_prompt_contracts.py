"""CPU regression checks for GRPO on base and chat-template checkpoints."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_world_grpo import CurriculumState, WorldCurriculumDataset, RenderedPromptTokenization, GenerationTimeCurriculum
from utils.chat import render_chat
from evaluation.revision_prompts import transition_prompt
from trl.data_utils import maybe_apply_chat_template


ROW = {
    "task": "transition_grpo",
    "state": {"id": "validation-prompt-contract", "background": "The course costs 50.",
              "goal": "Enroll in the course.", "success_criteria": ["Enroll in the course."]},
    "history": [{"role": "persuadee", "text": "I have limited time."}],
    "action": "The course runs on Saturday.",
    "observed_reply": "REWARD_ONLY_SENTINEL_8cddfd",
    "prompt": "outdated prompt must be regenerated",
}


class PlainTokenizer:
    chat_template = None
    bos_token = "<bos>"


class ChatTokenizer:
    chat_template = "has-template"
    bos_token = "<bos>"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        assert tokenize is False and add_generation_prompt is True
        assert kwargs.get("enable_thinking") is False
        return "<user>" + messages[0]["content"] + "<assistant>"


class WorldPromptContracts(unittest.TestCase):
    def check_tokenizer(self, tokenizer):
        rows = [deepcopy(ROW)]
        original = deepcopy(rows)
        state = CurriculumState(400)
        data = WorldCurriculumDataset(rows, state, tokenizer)
        for step, budget, cycle in ((0, 512, 1), (132, 512, 1), (133, 256, 2),
                                    (265, 256, 2), (266, 0, 3), (399, 0, 3)):
            state.step = step
            item = data[0]
            self.assertIsInstance(item["prompt"], str)
            self.assertEqual(item["curriculum_cycle"], cycle)
            expected = render_chat(tokenizer, transition_prompt(ROW["state"], ROW["history"],
                                                                ROW["action"], budget))
            self.assertEqual(item["prompt"], expected)
            # TRL must leave the pre-rendered prompt intact, including base-model BOS.
            self.assertEqual(maybe_apply_chat_template(item, tokenizer)["prompt"], expected)
            self.assertIn(ROW["action"], expected)
            self.assertIn(ROW["history"][0]["text"], expected)
            self.assertNotIn(ROW["observed_reply"], expected)
            self.assertEqual(item["observed_reply"], ROW["observed_reply"])
            if budget:
                self.assertIn(f"at most {budget} analysis tokens", expected)
                self.assertNotIn("Omit analysis entirely", expected)
            else:
                self.assertIn("Omit analysis entirely", expected)
                self.assertNotIn("at most 512 analysis tokens", expected)
        self.assertEqual(rows, original)

    def test_plain_base_checkpoint_and_all_curriculum_boundaries(self):
        self.check_tokenizer(PlainTokenizer())

    def test_chat_checkpoint_is_not_templated_twice(self):
        self.check_tokenizer(ChatTokenizer())

    def test_installed_backbone_tokenizers(self):
        from utils.modeling import load_tokenizer
        paths = [Path("/app/hzj/models") / name for name in
                 ("Qwen2.5-7B-Instruct", "Meta-Llama-3.1-8B-Instruct", "gemma-2-9b")]
        if not all(path.is_dir() for path in paths):
            self.skipTest("Requires the target server's local backbone tokenizers")
        for path in paths:
            with self.subTest(backbone=path.name):
                tokenizer = load_tokenizer(path, add_strategy_tokens=False)
                self.check_tokenizer(tokenizer)
                prompt = WorldCurriculumDataset([deepcopy(ROW)], CurriculumState(400), tokenizer)[0]["prompt"]
                # Exercise the installed TRL processor without loading any model weights.
                encoded = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                self.assertGreater(len(encoded), 0)
                target = SimpleNamespace(processing_class=tokenizer)
                batch_ids, images, fields = RenderedPromptTokenization._tokenize_prompts(target, [prompt])
                self.assertEqual(batch_ids, [encoded])
                self.assertIsNone(images)
                self.assertEqual(fields, {})
                if path.name == "gemma-2-9b":
                    self.assertFalse(tokenizer.chat_template)
                    self.assertEqual(encoded.count(tokenizer.bos_token_id), 1)

    def test_nonrendered_prompts_fail_before_generation(self):
        with self.assertRaisesRegex(ValueError, "pre-rendered"):
            RenderedPromptTokenization._tokenize_prompts(SimpleNamespace(), [[{"role": "user", "content": "hi"}]])

    def test_prefetched_old_budget_is_refreshed_before_sampling(self):
        class CapturingGenerator:
            def _generate_and_score_completions(self, inputs):
                return inputs
        class Trainer(GenerationTimeCurriculum, CapturingGenerator):
            pass
        trainer = Trainer()
        trainer.processing_class = PlainTokenizer()
        trainer.args = SimpleNamespace(max_steps=400)
        for previous_step, actual_step, budget, cycle in ((132, 133, 256, 2), (265, 266, 0, 3)):
            previous = CurriculumState(400)
            previous.step = previous_step
            stale = WorldCurriculumDataset([deepcopy(ROW)], previous, trainer.processing_class)[0]
            saved = deepcopy(stale)
            trainer.state = SimpleNamespace(global_step=actual_step)
            refreshed = trainer._generate_and_score_completions([stale])[0]
            self.assertEqual(refreshed["curriculum_cycle"], cycle)
            self.assertEqual(refreshed["prompt"], render_chat(trainer.processing_class,
                transition_prompt(ROW["state"], ROW["history"], ROW["action"], budget)))
            self.assertEqual(stale, saved)
            self.assertEqual(refreshed["observed_reply"], ROW["observed_reply"])
            self.assertNotIn(ROW["observed_reply"], refreshed["prompt"])


if __name__ == "__main__":
    unittest.main()
