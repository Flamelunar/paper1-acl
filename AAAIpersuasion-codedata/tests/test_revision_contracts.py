"""CPU-only contracts for the action-conditioned revision and frozen plan."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from evaluation.ledger import RequestLedger
from evaluation.modern_pipeline import generate_episode, normalize_item
from evaluation.revision_config import ExclusiveRunnerPool, RevisionConfig, build_runners
from evaluation.rollout import PlannerConfig, RolloutPlanner
from aggregate_experiments import _persuader_tokens, write_paper_tables
from run_main_experiment import build_plan, scoped_repeat_config
from run_deferred_gpt6_judges import build_deferred_plan
from utils.chat import render_chat


ITEM = {"id": "scenario-1", "background": "A person is considering a course.",
        "goal": "Persuade them to enroll in the course.",
        "success_criteria": ["Enroll in the course."], "persuader": "Alex",
        "persuadee": "Sam", "domain": "Education", "initial_history": []}


class Proposer:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, *, max_new_tokens, seed=None, **kwargs):
        self.calls.append((prompt, seed))
        return json.dumps({"persuader_utterance": f"candidate-{len(self.calls)}"}), 6


class RetryingProposer:
    def __init__(self):
        self.calls = 0

    def generate(self, prompt, *, max_new_tokens, seed=None, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return "malformed response", 40
        return json.dumps({"persuader_utterance": "accepted reply"}), 6


class World:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, *, max_new_tokens, seed=None, **kwargs):
        self.calls.append((prompt, seed))
        if "Propose ONE concise actionable persuasion strategy" in prompt:
            return json.dumps({"stage": 1, "strategy": {"key direction": "address concern", "recommended_action": "discuss the concern"}}), 7
        return json.dumps({"predicted_reply": f"reaction-{len(self.calls)}"}), 7


class Progress:
    def generate(self, prompt, *, max_new_tokens, **kwargs):
        # The quote must be an exact observed/simulated Persuadee utterance.
        reply = prompt.rsplit("persuadee: ", 1)[1].split("\n", 1)[0]
        return json.dumps({"progress_level": 1, "evidence": reply,
                           "unresolved_conditions": [], "goal_achieved": False,
                           "end_requested": False}), 9


class FixedWorld:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, *, max_new_tokens, **kwargs):
        self.calls.append(prompt)
        action = "A" if "Exact candidate Persuader utterance: A" in prompt else "B"
        sample = sum("Exact candidate Persuader utterance: " + action in p for p in self.calls)
        return json.dumps({"predicted_reply": f"{action}-{sample}"}), 5


class RankedProgress:
    def generate(self, prompt, *, max_new_tokens, **kwargs):
        reply = prompt.rsplit("persuadee: ", 1)[1].split("\n", 1)[0]
        level = {"A-1": 4, "A-2": 0, "B-1": 3, "B-2": 3}[reply]
        return json.dumps({"progress_level": level, "evidence": reply,
                           "unresolved_conditions": [], "goal_achieved": level == 4,
                           "end_requested": False}), 7


class RealEnvironment:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, *, max_new_tokens, **kwargs):
        self.prompts.append(prompt)
        return '{"persuadee_utterance":"real response"}', 4


class OnlineJudge:
    def generate(self, prompt, *, max_new_tokens, **kwargs):
        if "Audit factual grounding" in prompt:
            return '{"supported":true,"claims":[],"unsupported_claims":[]}', 4
        return json.dumps({"success": False, "end_requested": False, "evidence": "real response",
            "criteria": [{"criterion": "Enroll in the course.", "met": False, "evidence": ""}],
            "unresolved_conditions": []}), 4


class ClosedSignatureTokenizer:
    chat_template = "template"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        return f"rendered:{messages[0]['content']}"


class KeywordTokenizer:
    chat_template = "template"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        self.kwargs = kwargs
        return "rendered"


class RevisionContracts(unittest.TestCase):
    def test_eighteen_predictions_independent_samples_and_branch_isolation(self):
        proposer, world = Proposer(), World()
        ledger = RequestLedger({"persuader": proposer, "world_model": world,
                                "progress_scorer": Progress()}, "episode", ITEM["id"], 0)
        plan = RolloutPlanner(ledger, PlannerConfig()).plan(ITEM, [], turn_index=1, max_real_turns=3)
        predictions = [x for x in plan["trace"] if x["kind"] == "world_model_prediction"]
        self.assertEqual(plan["search_summary"]["world_model_prediction_count"], 18)
        self.assertEqual(len(proposer.calls), 9)
        self.assertEqual(len(predictions), 18)
        self.assertEqual(len(world.calls), 18)
        for action in plan["candidate_actions"]:
            samples = [x for x in world.calls if f"Exact candidate Persuader utterance: {action['text']}\n" in x[0]]
            self.assertEqual(len(samples), 2)
            self.assertEqual(samples[0][0], samples[1][0])
            self.assertNotEqual(samples[0][1], samples[1][1])
        self.assertEqual(sorted({len(x["branch_history"]) for x in predictions}), [2, 4])
        for row in predictions:
            self.assertEqual(row["branch_history"][-2]["text"], row["candidate_text"])
            self.assertEqual(row["branch_history"][-1]["text"], row["predicted_reply"])
        self.assertEqual(ITEM["initial_history"], [])

    def test_mean_of_reactions_beats_a_single_best_reaction(self):
        ledger = RequestLedger({"world_model": FixedWorld(), "progress_scorer": RankedProgress()},
                               "episode", ITEM["id"], 0)
        root = [{"action_id": "a", "text": "A"}, {"action_id": "b", "text": "B"}]
        plan = RolloutPlanner(ledger, PlannerConfig(max_depth=1)).plan(
            ITEM, [], turn_index=3, max_real_turns=3, root_actions=root)
        self.assertEqual([x["value"] for x in plan["candidate_actions"]], [.5, .75])
        self.assertEqual(plan["selected_text"], "B")

    def test_actual_environment_receives_only_exact_selected_action(self):
        proposer, world, environment = Proposer(), World(), RealEnvironment()
        cfg = RevisionConfig(method="ours", world_model="fake", max_rounds=1, max_depth=2,
                             expected_items=1)
        runners = {"persuader": proposer, "world_model": world, "progress_scorer": Progress(),
                   "persuadee": environment, "online_judge": OnlineJudge()}
        record = generate_episode(ITEM, {}, cfg, runners, {"protocol_hash": "fake", "data_sha256": "fake"})
        self.assertEqual(record["status"], "completed")
        step = record["steps"][0]
        # The frozen comparison protocol gives every method exactly one
        # strategy per real turn; simulated branches never reach the
        # environment.
        self.assertNotIn("depth", step)
        self.assertEqual(step["search_summary"]["world_model_prediction_count"], 1)
        self.assertEqual(step["selected_text"], step["persuader"])
        self.assertEqual(step["persuader"], record["dialogue"][0]["text"])
        self.assertIn("persuader: " + step["selected_text"], environment.prompts[0])
        self.assertNotIn("reaction-", environment.prompts[0])
        self.assertEqual(len(environment.prompts), 1)
        self.assertTrue(all(not t["simulated"] for t in record["dialogue"]))
        self.assertEqual(ITEM["initial_history"], [])

    def test_dialogue_reply_tokens_exclude_rejected_persuader_retries(self):
        proposer, environment = RetryingProposer(), RealEnvironment()
        cfg = RevisionConfig(method="ours", world_model="fake", max_rounds=1,
                             retry_limit=1, expected_items=1)
        record = generate_episode(ITEM, {}, cfg,
            {"persuader": proposer, "world_model": World(), "persuadee": environment,
             "progress_scorer": Progress(), "online_judge": OnlineJudge()},
            {"protocol_hash": "fake", "data_sha256": "fake"})
        self.assertEqual(record["status"], "completed")
        self.assertEqual(proposer.calls, 2)
        self.assertEqual(record["steps"][0]["persuader_output_tokens"], 6)
        self.assertEqual(record["metrics"]["persuader_reply_output_tokens"], 6)
        self.assertEqual(record["costs"]["by_role"]["persuader"]["output_tokens"], 46)

    def test_future_corpus_dialogue_is_not_initial_history(self):
        public, private = normalize_item({"scenario": {"background": ITEM["background"],
            "goal": ITEM["goal"], "dialog": ["persuader: leaked action", "persuadee: leaked reply"],
            "preventive": {"belief": "hidden"}}, "cross_domain_source_index": 1}, 0)
        self.assertEqual(public["initial_history"], [])
        self.assertNotIn("preventive", public)
        self.assertIn("preventive", private)

    def test_closed_and_keyword_chat_template_signatures(self):
        self.assertEqual(render_chat(ClosedSignatureTokenizer(), "hello"), "rendered:hello")
        keyword = KeywordTokenizer()
        self.assertEqual(render_chat(keyword, "hello"), "rendered")
        self.assertEqual(keyword.kwargs, {"enable_thinking": False})

    def test_frozen_plan_checkpoint_mapping_and_api_judge_scope(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/main_experiment_strategy.json").read_text(encoding="utf-8"))
        plan = build_plan(cfg, Path(cfg["project_root"]) / "configs/main_experiment_strategy.json")
        self.assertEqual(plan["counts"]["unique_method_backbone_cells"], 18)
        self.assertEqual(plan["counts"]["display_rows_with_shared_zero_shot"], 18)
        self.assertEqual(plan["counts"]["generation_jobs"], 54)
        self.assertEqual(plan["counts"]["judge_jobs"], 54)
        self.assertEqual(plan["counts"]["planned_episodes"], 27000)
        self.assertEqual({Path(c["checkpoint"]).name for c in plan["cells"] if c["method"] == "grpo_only"},
                         {"grpo_only_merged"})
        self.assertEqual({Path(c["checkpoint"]).name for c in plan["cells"] if c["method"] == "sft_grpo"},
                         {"sft_grpo_merged"})
        self.assertEqual({Path(c["checkpoint"]).name for c in plan["cells"] if c["method"] == "ours"},
                         {"strategy_compact_merged"})
        self.assertEqual({c["backbone"] for c in plan["cells"] if c["method"] == "zero_shot"},
                         {"qwen25", "llama31", "gemma2"})
        self.assertTrue(all(j["phase"] == "judge" for j in plan["jobs"]
                            if j["name"].startswith("qwen3_14b-")))
        self.assertFalse(any(j["name"].startswith("gpt6_luna-") for j in plan["jobs"]))
        self.assertEqual(plan["execution_status"], "NOT_RUN")

    def test_single_rollout_plan_is_exactly_nine_thousand_dialogues(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/main_experiment_strategy.json").read_text(encoding="utf-8"))
        selected = scoped_repeat_config(cfg, [0])
        selected["plan_path"] = "artifacts/main_strategy_plan_repeat_0.json"
        plan = build_plan(selected, Path(cfg["project_root"]) / "configs/main_experiment_strategy.json")
        self.assertEqual(cfg["rollout_seed_ids"], [0, 1, 2])
        self.assertEqual(selected["rollout_seed_ids"], [0])
        self.assertEqual(plan["counts"]["generation_jobs"], 18)
        self.assertEqual(plan["counts"]["judge_jobs"], 18)
        self.assertEqual(plan["counts"]["planned_episodes"], 9000)
        self.assertEqual({cell["repeat_id"] for cell in plan["cells"]}, {0})
        aggregate = next(job for job in plan["jobs"] if job["phase"] == "aggregate")
        self.assertEqual(aggregate["argv"][aggregate["argv"].index("--plan") + 1],
                         "artifacts/main_strategy_plan_repeat_0.json")

    def test_deferred_gpt6_plan_reuses_all_frozen_generation_jobs(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/main_experiment_strategy.json").read_text(encoding="utf-8"))
        config_path = Path(cfg["project_root"]) / "configs/main_experiment_strategy.json"
        primary = build_plan(cfg, config_path)
        with tempfile.TemporaryDirectory() as temporary:
            plan = build_deferred_plan(cfg, config_path, Path(temporary) / "gpt6_plan.json")
        self.assertEqual(plan["counts"]["generation_jobs"], primary["counts"]["generation_jobs"])
        self.assertEqual(plan["counts"]["judge_jobs"], 108)
        self.assertEqual(sum(job["phase"] == "judge" and job["name"].startswith("gpt6_luna-")
                             for job in plan["jobs"]), 54)
        self.assertEqual([j["argv"] for j in plan["jobs"] if j["phase"] == "generate"],
                         [j["argv"] for j in primary["jobs"] if j["phase"] == "generate"])
        self.assertEqual(plan["configuration"]["judges"]["gpt6_luna"]["provider"], "openai-compatible")

        with tempfile.TemporaryDirectory() as temporary:
            single = build_deferred_plan(cfg, config_path, Path(temporary) / "gpt6_repeat_0.json", [0])
        self.assertEqual(single["counts"]["generation_jobs"], 18)
        self.assertEqual(single["counts"]["judge_jobs"], 36)
        self.assertEqual(single["counts"]["planned_episodes"], 9000)
        self.assertEqual(sum(job["phase"] == "judge" and job["name"].startswith("gpt6_luna-")
                             for job in single["jobs"]), 18)
        self.assertEqual({cell["repeat_id"] for cell in single["cells"]}, {0})

    def test_compact_paper_table_uses_gpt6_metrics_when_enabled(self):
        methods = ("zero_shot", "ma2p", "sft", "grpo_only", "sft_grpo", "ours")
        quality = {name: {"mean": 7.0, "valid": 1500, "expected": 1500}
                   for name in ("persuasiveness", "logical_coherence", "helpfulness")}
        rows = []
        for judge, success, win, round_mean in (("qwen3_14b", 81.0, 67.0, 2.0),
                                                 ("gpt6_luna", 62.5, 42.0, 1.75)):
            for method in methods:
                rows.append({"judge": judge, "backbone": "qwen25", "method": method,
                    "success_percent": success, "success_95ci_percent": [success - 1, success + 1],
                    "unknown_episodes": 0, "quality": quality,
                    "reference_win": {"mean_credit_percent": win, "valid": 1500, "expected": 1500, "unknown": 0},
                    "success_round": {"mean": round_mean, "valid": 1200, "expected_successes": 1200},
                    "persuader_tokens": {"mean_output_per_dialogue": 345,
                                         "valid": 1500, "expected": 1500, "unknown": 0}})
        plan = {"configuration": {"judges": {
                    "qwen3_14b": {"provider": "local", "model": "/models/Qwen3-14B"},
                    "gpt6_luna": {"provider": "openai-compatible", "model": "gpt6-luna"}},
                "backbones": {"qwen25": "/models/Qwen2.5-7B-Instruct"}, "roles": {}}}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_paper_tables({"main_table": rows}, plan, output)
            table = (output / "main_metric_table.md").read_text(encoding="utf-8")
        self.assertIn("62.5", table)
        self.assertIn("42.0", table)
        self.assertIn("1.75", table)
        self.assertIn("345", table)
        self.assertNotIn("2345", table)
        self.assertIn("output tokens for all Persuader replies", table)
        self.assertNotIn("-- (deferred)", table)

    def test_persuader_token_count_sums_reply_outputs_for_full_dialogue(self):
        row = {"generation_metrics": {"persuader_reply_output_tokens": 345},
               "generation_costs": {"by_role": {"persuader": {
                   "requests": 3, "failed_requests": 0,
                   "input_tokens": 2000, "output_tokens": 2345}}}}
        self.assertEqual(_persuader_tokens(row), 345)

    def test_persuader_tokens_are_unknown_when_request_usage_is_incomplete(self):
        row = {"generation_costs": {"by_role": {"persuader": {
            "requests": 3, "failed_requests": 1,
            "input_tokens": 2000, "output_tokens": 2345}}}}
        self.assertIsNone(_persuader_tokens(row))

    def test_compact_table_hides_partial_cell_metrics(self):
        row = {"judge": "qwen3_14b", "backbone": "qwen25", "method": "zero_shot",
               "success_percent": 99.0, "success_95ci_percent": [90.0, 100.0], "unknown_episodes": 1,
               "quality": {name: {"mean": None, "valid": 0, "expected": 500}
                           for name in ("persuasiveness", "logical_coherence", "helpfulness")},
               "reference_win": {"mean_credit_percent": 98.0, "valid": 499, "expected": 500, "unknown": 1},
               "success_round": {"mean": 1.0, "valid": 300, "expected_successes": 300},
               "persuader_tokens": {"mean_output_per_dialogue": 345,
                                    "valid": 499, "expected": 500, "unknown": 1}}
        plan = {"configuration": {"judges": {"qwen3_14b": {"provider": "local", "model": "/models/Qwen3-14B"}},
                    "backbones": {"qwen25": "/models/Qwen2.5-7B-Instruct"}, "roles": {}}}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_paper_tables({"main_table": [row]}, plan, output)
            table = (output / "main_metric_table.md").read_text(encoding="utf-8")
        self.assertNotIn("99.0", table)
        self.assertNotIn("98.0", table)
        self.assertNotIn("1.00", table)
        self.assertNotIn("345", table)

    def test_strategy_baselines_share_structured_data_one_grpo_epoch_and_fixed_budget(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/main_experiment_strategy.json").read_text(encoding="utf-8"))
        plan = build_plan(cfg, Path(cfg["project_root"]) / "configs/main_experiment_strategy.json")
        training = {job["name"]: job["argv"] for job in plan["jobs"] if job["phase"] == "train"}
        self.assertEqual(len(training), 12)
        for backbone in cfg["backbones"]:
            sft = training[f"{backbone}-structured_strategy-sft"]
            self.assertTrue(any("structured_strategy_train.jsonl" in arg for arg in sft))
            for method, init_mode in (("grpo_only", "base"), ("sft_grpo", "sft")):
                argv = training[f"{backbone}-{method}-grpo"]
                self.assertEqual(argv[argv.index("--init-mode") + 1], init_mode)
                self.assertTrue(any("structured_strategy_train.jsonl" in arg for arg in argv))
                self.assertEqual(argv[argv.index("--max-completion-length") + 1], "512")
                self.assertEqual(argv[argv.index("--epochs") + 1], "1")
                self.assertNotIn("--max-steps", argv)
            pmm = training[f"{backbone}-progressive-pmm"]
            self.assertEqual(pmm[pmm.index("--task") + 1], "progressive_strategy_wm")
            self.assertEqual(pmm[pmm.index("--sft-merged") + 1],
                             f"runs/main_strategy_baselines_v2/{backbone}/structured_strategy_merged")
            self.assertTrue(any("structured_strategy_train.jsonl" in arg for arg in pmm))
            self.assertEqual(pmm[pmm.index("--max-steps") + 1], "400")
        self.assertEqual({Path(c["checkpoint"]).name for c in plan["cells"] if c["method"] == "sft"},
                         {"structured_strategy_merged"})

    def test_method_requires_its_own_training_contract(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / "training_contract.json").write_text(json.dumps({
                "schema_version": "structured-strategy-v1.0", "task": "standard_grpo",
                "output_analysis_budget": 512, "reward": "structured_strategy_format_plus_reference_token_f1",
                "reward_family": "generic_baseline_task_match",
                "progressive_compression": False, "pmm_reward": False, "epochs": None,
                "max_steps": 1, "max_completion_length": 512, "num_generations": 8,
                "init_mode": "base", "init_model": "/models/Qwen2.5-7B-Instruct"}))
            self.assertIn("world_model", build_runners(RevisionConfig(method="grpo_only", world_model=str(path),
                wm_analysis_budget=512)))
            with self.assertRaisesRegex(ValueError, "progressive_strategy_wm"):
                build_runners(RevisionConfig(method="ours", world_model=str(path)))

    def test_pmm_requires_matching_strategy_sft_data_and_curriculum(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sft = root / "structured_strategy_merged"
            sft.mkdir()
            sft_contract = {"schema_version": "structured-strategy-v1.0", "task": "structured_strategy",
                            "output_analysis_budget": 512, "train_file_sha256": "train-sha"}
            sft_contract_path = sft / "training_contract.json"
            sft_contract_path.write_text(json.dumps(sft_contract), encoding="utf-8")
            contract = {"schema_version": "structured-strategy-v1.0", "task": "progressive_strategy_wm",
                "output_analysis_budget": 0, "init_model": str(sft), "init_mode": "sft",
                "sft_contract_sha256": __import__("hashlib").sha256(sft_contract_path.read_bytes()).hexdigest(),
                "train_file_sha256": "train-sha", "analysis_budgets": [512, 256, 0],
                "progressive_compression": True, "pmm_reward": True, "max_steps": 400,
                "num_generations": 8}
            (root / "training_contract.json").write_text(json.dumps(contract), encoding="utf-8")
            self.assertIn("world_model", build_runners(RevisionConfig(method="ours", world_model=str(root))))

    def test_exclusive_auto_runner_releases_previous_role_before_next_load(self):
        class Runner:
            def __init__(self):
                self.unload_count = 0
                self.generate_count = 0

            def generate(self, prompt, **kwargs):
                self.generate_count += 1
                return prompt, 1

            def unload(self):
                self.unload_count += 1

        world_model, judge = Runner(), Runner()
        pool = ExclusiveRunnerPool([world_model, judge])
        pool.generate(world_model, "world", max_new_tokens=8)
        pool.generate(judge, "judge", max_new_tokens=8)
        pool.generate(judge, "judge-again", max_new_tokens=8)
        pool.generate(world_model, "world-again", max_new_tokens=8)
        self.assertEqual(world_model.unload_count, 1)
        self.assertEqual(judge.unload_count, 1)
        self.assertEqual(world_model.generate_count, 2)
        self.assertEqual(judge.generate_count, 2)


if __name__ == "__main__":
    unittest.main()
