from __future__ import annotations

import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from peft import get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from utils.modeling import make_lora_config
from utils.trl_compat import load_grpo_components
from utils.peft_compat import disable_bnb_when_unusable

GRPOConfig, GRPOTrainer = load_grpo_components()
disable_bnb_when_unusable()


class TinyTokenizer:
    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|StrategyPlan|>": 62, "<|endofstrategy|>": 63}[token]


class RuntimeContractTests(unittest.TestCase):
    def test_local_trl_151_accepts_paper_grpo_options(self) -> None:
        config = GRPOConfig(
            output_dir="/tmp/pmm-grpo-contract", per_device_train_batch_size=1,
            gradient_accumulation_steps=8, num_generations=8, epsilon=0.1,
            beta=0.08, scale_rewards="none", loss_type="dr_grpo",
        )
        self.assertEqual(config.epsilon, 0.1)
        self.assertEqual(config.beta, 0.08)
        self.assertEqual(config.scale_rewards, "none")
        self.assertEqual(config.loss_type, "dr_grpo")
        self.assertIn("processing_class", inspect.signature(GRPOTrainer).parameters)

    def test_trl_forwards_dataset_columns_to_callable_rewards(self) -> None:
        source = inspect.getsource(GRPOTrainer._calculate_rewards)
        self.assertIn('reward_kwargs = {key: [example[key] for example in inputs] for key in keys}', source)
        self.assertIn('reward_kwargs["trainer_state"] = self.state', source)

    def test_trl_strips_special_tokens_from_decoded_completions(self) -> None:
        source = inspect.getsource(GRPOTrainer._generate)
        self.assertIn("batch_decode(completion_ids, skip_special_tokens=True)", source)

    def test_peft_config_trains_both_new_special_token_rows(self) -> None:
        config = make_lora_config(TinyTokenizer())
        self.assertEqual(config.trainable_token_indices, {"embed_tokens": [62, 63], "lm_head": [62, 63]})

    def test_peft_materializes_trainable_special_token_adapters(self) -> None:
        # This is a tiny local architecture instantiated from config, not a
        # downloaded checkpoint. It proves PEFT 0.19 actually creates both
        # token-row adapters required by an untied Qwen/Llama-style LM head.
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=64, hidden_size=16, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                tie_word_embeddings=False,
            )
        )
        model = get_peft_model(model, make_lora_config(TinyTokenizer()))
        trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        self.assertTrue(any("embed_tokens.token_adapter.trainable_tokens_delta" in name for name in trainable))
        self.assertTrue(any("lm_head.token_adapter.trainable_tokens_delta" in name for name in trainable))


if __name__ == "__main__":
    unittest.main()
