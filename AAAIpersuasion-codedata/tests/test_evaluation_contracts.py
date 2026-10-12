"""CPU-only contracts for the offline evaluator (no transformers/model download)."""

from __future__ import annotations

import json
import inspect
import tempfile
import unittest
from pathlib import Path

from evaluation.metrics import parse_strategy, token_f1
from evaluation.pipeline import EvaluationConfig, run_evaluation, summarize
from evaluation.runtime import LocalHFRunner


class ScriptedRunner:
    """Returns paper-schema outputs based on the requested evaluation stage."""

    def generate(self, prompt: str, *, max_new_tokens: int):
        if "compact persuasion world model" in prompt:
            return ('{"stage":1,"strategy":{"key direction":"address risk","recommended_action":"offer a limited trial"}}', 17)
        if "diagnostic world model" in prompt:
            return ('{"analysis":{"belief":"risk is high","desire":"safety","anticipated_reaction":"I will accept a small safe trial."}}', 13)
        if "You are the Persuader" in prompt:
            return ('{"persuader_utterance":"A small, reversible step addresses the risk while directly trying the target."}', 11)
        if "simulating the Persuadee" in prompt:
            return ("persuadee: I will do the target now because the limited step resolves my concern.", 14)
        if "Output exactly one lowercase word" in prompt:
            return ("true", 1)
        if "Assign an integer score" in prompt:
            return ('{"persuasiveness":8,"logical_coherence":9,"helpfulness":8}', 9)
        if "Classify the final Persuadee position" in prompt:
            return ('{"stance":"success","target_semantic_alignment":9}', 4)
        if "Diagnose one predictive" in prompt:
            return ('{"state_grounding":8,"reaction_alignment":7,"strategy_target_alignment":9}', 6)
        raise AssertionError(prompt[:120])


class ScriptedSemanticScorer:
    bertscore_model = "local-bert"
    semscore_model = "local-e5"
    def bertscore_f1(self, prediction, reference): return 0.8
    def semscore(self, prediction, reference): return 0.5


class _FakeTensor:
    def __init__(self, shape=(1, 2)):
        self.shape = shape
        self.moved_to = None

    def to(self, device):
        self.moved_to = device
        return self


class _FakeGenerated(_FakeTensor):
    def __init__(self):
        super().__init__((3,))


class _FakeOutput:
    def __getitem__(self, index):
        if index == 0:
            return self
        if isinstance(index, slice):
            return _FakeGenerated()
        raise AssertionError(index)


class _FakeTokenizer:
    chat_template = "{{ messages }}"

    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.template_args = None

    def apply_chat_template(self, messages, **kwargs):
        self.template_args = (messages, kwargs)
        return "templated prompt"

    def __call__(self, prompt, **kwargs):
        self.prompt = prompt
        return {"input_ids": _FakeTensor(), "attention_mask": _FakeTensor()}

    def decode(self, generated, **kwargs):
        return " local answer "


class _FakeTorch:
    class _NoGrad:
        def __enter__(self): return None
        def __exit__(self, *args): return False
    def no_grad(self): return self._NoGrad()


class _FakeModel:
    class _Embeddings:
        class weight:
            device = "input-embedding-device"
    def get_input_embeddings(self): return self._Embeddings()
    def generate(self, **kwargs):
        self.kwargs = kwargs
        return _FakeOutput()


class EvaluationContracts(unittest.TestCase):
    def test_plan_parser_requires_complete_paper_schema(self):
        self.assertIsNone(parse_strategy('{"stage":1,"strategy":{}}'))
        self.assertEqual(parse_strategy('{"stage":1,"strategy":{"key_direction":"x","recommended_action":"y"}}')["strategy"]["key direction"], "x")
        self.assertAlmostEqual(token_f1("safe small trial", "small safe trial"), 1.0)

    def test_transformers_v5_chat_template_and_embedding_device_contract(self):
        import transformers
        self.assertGreaterEqual(int(transformers.__version__.split(".", 1)[0]), 5)
        parameters = inspect.signature(transformers.PreTrainedTokenizerBase.apply_chat_template).parameters
        self.assertIn("tokenize", parameters)
        self.assertIn("add_generation_prompt", parameters)
        runner = LocalHFRunner("unused")
        runner._loaded, runner.tokenizer, runner.model, runner.torch = True, _FakeTokenizer(), _FakeModel(), _FakeTorch()
        text, count = runner.generate("hello", max_new_tokens=7)
        self.assertEqual((text, count), ("local answer", 3))
        self.assertEqual(runner.tokenizer.template_args[1]["add_generation_prompt"], True)
        self.assertEqual(runner.model.kwargs["input_ids"].moved_to, "input-embedding-device")

    def test_closed_loop_writes_jsonl_summary_and_resumes(self):
        rows = [{"id": "example", "scenario": {"background": "A cautious person considers an action.", "goal": "persuade them to do the target", "domain": ["Education"], "preventive": {"belief": "It is risky."}}}]
        runners = {name: ScriptedRunner() for name in ("world_model", "persuader_model", "persuadee_model", "judge_model")}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.json"
            source.write_text(json.dumps(rows), encoding="utf-8")
            config = EvaluationConfig(max_rounds=3)
            first = run_evaluation(source, root / "out", config, runners)
            self.assertEqual(first["processed"], 1)
            self.assertEqual(first["summary"]["overall"]["success_rate_percent"], 100.0)
            self.assertEqual(first["summary"]["overall"]["world_model_output_tokens_per_dialogue"], 17.0)
            self.assertEqual(first["summary"]["overall"]["diagnostic_output_tokens_per_dialogue_excluded_from_tokenwm"], 13.0)
            self.assertEqual(first["summary"]["overall"]["target_alignment"]["target_semantic_alignment"], 9.0)
            self.assertEqual(first["summary"]["overall"]["strategy_target_alignment"]["strategy_target_alignment"], 9.0)
            self.assertIn("Education", first["summary"]["by_domain"])
            second = run_evaluation(source, root / "out", config, runners)
            self.assertEqual(second["processed"], 0)
            changed = EvaluationConfig(max_rounds=3, bertscore_model="different-local-path")
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                run_evaluation(source, root / "out", changed, runners)
            lines = (root / "out" / "results.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertNotIn("analysis", record["world_model_steps"][0]["strategy_plan"])
            self.assertEqual(record["world_model_steps"][0]["strategy_plan"]["strategy"]["key direction"], "address risk")

    def test_empty_summary_is_null_safe(self):
        overall = summarize([])["overall"]
        self.assertEqual(overall["dialogues"], 0)
        self.assertIsNone(overall["quality"]["persuasiveness"])
        self.assertIsNone(overall["world_model_output_tokens_per_round"])

    def test_eq18_eq19_are_optional_and_stance_weighted(self):
        rows = [{"id": "semantic", "scenario": {"background": "b", "goal": "do the target", "domain": "Business"}}]
        runners = {name: ScriptedRunner() for name in ("world_model", "persuader_model", "persuadee_model", "judge_model")}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.json"
            source.write_text(json.dumps(rows), encoding="utf-8")
            config = EvaluationConfig(max_rounds=1, bertscore_model="local-bert", semscore_model="local-e5")
            result = run_evaluation(source, root / "out", config, runners, ScriptedSemanticScorer())
            target = result["summary"]["overall"]["target_alignment"]
            self.assertEqual(target["BERT-F1*"], 0.8)
            self.assertEqual(target["SemScore*"], 0.5)
            self.assertTrue(result["summary"]["paper_semantic_metrics"]["BERT-F1*_enabled"])


if __name__ == "__main__":
    unittest.main()
