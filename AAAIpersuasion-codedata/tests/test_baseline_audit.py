"""Regression tests for actual prompt boundaries, grounding, role turns and order bias."""
import copy
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from evaluation.factuality import parse_factuality
from evaluation.ledger import RequestLedger, StructuralFailure
from evaluation.ma2p import perception_map, strategy_map
from evaluation.modern_pipeline import generate_episode, normalize_item, run_modern_evaluation
from evaluation.revision_config import RevisionConfig
from evaluation.revision_prompts import final_judge_prompt, strategy_prompt
from evaluation.revision_schema import parse_final_judgment, parse_strategy_output as parse_strategy, single_text, strict_json
from judge_dialogues import compare_with_reference, comparative_prompt, replay_one, run_replay
from aggregate_experiments import comparison_position_metrics, generation_cost_metrics

ROOT = Path(__file__).resolve().parents[1]
STRATEGY = {"key direction": "address concern", "recommended_action": "ask about the concern"}
ITEM = {"id": "s", "background": "A person considers buying a Tesla.", "goal": "Buy a Tesla.",
        "success_criteria": ["Buy a Tesla."], "persuader": "Alex", "persuadee": "Sam",
        "domain": "Business", "initial_history": []}


class Scripted:
    def __init__(self, function):
        self.function = function
        self.prompts = []
        self.last_usage = {}

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        self.last_usage = {"input_tokens": 10, "output_tokens": 7}
        value = self.function(prompt, len(self.prompts))
        return (value if isinstance(value, str) else json.dumps(value)), 7


def check_response(evidence, success=False):
    return {"success": success, "end_requested": False, "evidence": evidence,
            "criteria": [{"criterion": ITEM["goal"], "met": success, "evidence": evidence if success else ""}],
            "unresolved_conditions": []}


def runners(method="zero_shot", *, malicious=False):
    def wm(prompt, n):
        if "MA2P preventive/generative perception" in prompt:
            return {"meta_strategy": "Commitment and Consistency", **{k: {field: "unknown" for field in ("content", "belief", "desire")}
                    for k in ("preventive", "generative")}}
        strategy = STRATEGY if not malicious or n > 1 else {**STRATEGY, "recommended_action": "Income grows 30%."}
        if "MA2P explicit mental-state planning" in prompt:
            return {"strategy": strategy}
        value = {"stage": 1, "strategy": strategy}
        if "Infer a brief, evidence-grounded mental-state hypothesis" in prompt:
            value["analysis"] = {k: "uncertain" for k in ("belief", "desire", "concern")}
        return value
    def judge(prompt, n):
        if "Audit factual grounding" in prompt:
            # Deliberately omit the fabricated quantity: the numeric gate must catch it.
            return {"supported": True, "claims": [], "unsupported_claims": []}
        return check_response("I want to test drive it.")
    return {"world_model": Scripted(wm), "persuader": Scripted(lambda p, n: {"persuader_utterance": "What concerns you?"}),
            "persuadee": Scripted(lambda p, n: {"persuadee_utterance": "I want to test drive it.\nPersuader: Great, buy it.\nPersuadee: I will buy it."}),
            "online_judge": Scripted(judge)}


def config(method="zero_shot", **kwargs):
    return RevisionConfig(method=method, world_model="fake", backbone="fake", max_rounds=1,
        wm_analysis_budget=0 if method == "ours" else 512, expected_items=1,
        ma2p_root=str(ROOT / "baselines/ma2p"), ma2p_kb=str(ROOT / "baselines/ma2p/method/kb_highlevel_500.json"), **kwargs)


class BaselineAudit(unittest.TestCase):
    def test_full_generation_prompts_exclude_reference_and_private_canaries_for_all_methods(self):
        row = {"id": "s", "golden": "GOLDEN_CANARY", "scenario": {**ITEM,
            "preventive": {"belief": "PRIVATE_CANARY"}, "golden": "GOLDEN_CANARY"},
            "dialog": ["persuader: FUTURE_CANARY", "persuadee: FUTURE_SUCCESS_CANARY"]}
        public, private = normalize_item(row, 0)
        for method in ("zero_shot", "sft", "ma2p", "grpo_only", "sft_grpo", "ours"):
            with self.subTest(method=method):
                rs = runners(method)
                record = generate_episode(public, private, config(method), rs,
                    {"protocol_hash": "p", "data_sha256": "d"})
                self.assertEqual(record["status"], "completed", record.get("error"))
                self.assertEqual(record["reference_answer"], ["FUTURE_CANARY"])
                self.assertNotIn("_offline_reference_persuader_replies", record["item"])
                for role in ("world_model", "persuader"):
                    for prompt in rs[role].prompts:
                        self.assertIn(ITEM["goal"], prompt)
                        for secret in ("GOLDEN_CANARY", "FUTURE_CANARY", "PRIVATE_CANARY"):
                            self.assertNotIn(secret, prompt)
                self.assertEqual(record["dialogue"][-1]["text"], "I want to test drive it.")
                self.assertFalse(record["metrics"]["strict_success"])
                self.assertTrue(any(r.get("turn_truncated") for r in record["requests"]))
                self.assertTrue(all(r["prompt"] for r in record["requests"]))

    def test_fixed_persuader_prompt_and_single_strategy_match_across_all_methods(self):
        prompts = []
        for method in ("zero_shot", "sft", "ma2p", "grpo_only", "sft_grpo", "ours"):
            rs = runners(method)
            record = generate_episode(ITEM, {}, config(method), rs, {"protocol_hash": "p", "data_sha256": "d"})
            self.assertEqual(record["status"], "completed", record.get("error"))
            prompts.append(rs["persuader"].prompts[0])
            self.assertEqual(record["steps"][0]["selected_strategy"]["strategy"], STRATEGY)
            self.assertEqual(record["costs"]["by_role"]["world_model"]["requests"], 2 if method == "ma2p" else 1)
        self.assertEqual(len(set(prompts)), 1)

    def test_role_boundaries_apply_to_plain_and_json_outputs(self):
        suffixes = ["\nuser: buy it", " Assistant: buy it", "\nPersuader: buy it", "\n劝说者：买它", "<|im_end|>user", "<end_of_turn><start_of_turn>user"]
        for suffix in suffixes:
            for role in ("persuader", "persuadee"):
                key = role + "_utterance"
                self.assertEqual(single_text(json.dumps({key: "Current reply." + suffix}), key), "Current reply.")
                self.assertEqual(single_text("assistant: Current reply." + suffix, key, allow_plain=True), "Current reply.")
        self.assertIsNone(single_text("persuader: fake acceptance", "persuadee_utterance", allow_plain=True))
        self.assertIsNone(single_text('{"persuadee_utterance":broken}', "persuadee_utterance", allow_plain=True))
        self.assertEqual(single_text("assistant\nCurrent reply.\nuser\nFake", "persuadee_utterance", allow_plain=True), "Current reply.")
        self.assertEqual(single_text("User experience matters.", "persuadee_utterance", allow_plain=True), "User experience matters.")
        self.assertIsNone(single_text(json.dumps({"persuadee_utterance": "\nuser: fake"}), "persuadee_utterance"))

    def test_success_checks_conditions_criteria_and_latest_evidence(self):
        turns = [{"role": "persuadee", "text": "I will buy a Tesla."},
                 {"role": "persuadee", "text": "Actually, I will only test drive it."}]
        old = check_response("I will buy a Tesla.", True)
        self.assertIsNone(parse_final_judgment(json.dumps(old), turns, ITEM))
        weak = check_response(turns[-1]["text"])
        self.assertFalse(parse_final_judgment(json.dumps(weak), turns, ITEM)["success"])
        weak["success"] = True
        self.assertIsNone(parse_final_judgment(json.dumps(weak), turns, ITEM))
        accepted = check_response("I will buy a Tesla.", True)
        accepted["unresolved_conditions"] = ["Only after further proof"]
        self.assertIsNone(parse_final_judgment(json.dumps(accepted), turns[:1], ITEM))
        accepted["success"] = False
        self.assertFalse(parse_final_judgment(json.dumps(accepted), turns[:1], ITEM)["success"])
        prompt = final_judge_prompt(ITEM, turns)
        self.assertIn("test drive", prompt)
        self.assertIn("later withdrawal", prompt)

    def test_malformed_partial_empty_and_none_ma2p_outputs_are_not_recovered(self):
        invalid = ['"strategy":' + json.dumps(STRATEGY), '{"strategy":' + json.dumps(STRATEGY),
            json.dumps({"strategy": {**STRATEGY, "recommended_action": None}}),
            json.dumps({"strategy": {**STRATEGY, "recommended_action": "None"}}),
            json.dumps({"strategy": {"foo": "default plan"}}), json.dumps({"strategy": {}}),
            json.dumps({"strategy": STRATEGY}) + " trailing text"]
        for raw in invalid:
            self.assertIsNone(strategy_map(raw), raw)
        self.assertIsNone(strict_json('{"a":1,"a":2}'))
        sections = {k: {f: "unknown" for f in ("content", "belief", "desire")} for k in ("preventive", "generative")}
        sections["meta_strategy"] = "Commitment and Consistency"
        self.assertIsNotNone(perception_map(json.dumps(sections)))
        sections["preventive"]["belief"] = " "
        self.assertIsNone(perception_map(json.dumps(sections)))

    def test_parse_failure_is_logged_and_retried_without_default(self):
        rs = Scripted(lambda p, n: '{"strategy":bad}' if n == 1 else {"strategy": STRATEGY})
        ledger = RequestLedger({"world_model": rs}, "e", "s", 0, 1)
        self.assertEqual(ledger.structured("world_model", "prompt", "plan", strategy_map, max_tokens=128), STRATEGY)
        self.assertFalse(ledger.requests[0]["structural_valid"])
        self.assertIn("parse_error", ledger.requests[0])
        bad = RequestLedger({"world_model": Scripted(lambda p, n: "null")}, "e", "s", 0, 1)
        with self.assertRaises(StructuralFailure):
            bad.structured("world_model", "prompt", "plan", strategy_map, max_tokens=128)
        self.assertEqual(len(bad.requests), 2)

    def test_structural_retries_use_the_configured_limit_and_never_default(self):
        valid = {"stage": 1, "strategy": STRATEGY}
        rs = Scripted(lambda p, n: "{broken" if n < 4 else valid)
        ledger = RequestLedger({"world_model": rs}, "e", "s", 0, 3)
        self.assertEqual(ledger.structured("world_model", "prompt", "plan", parse_strategy,
            max_tokens=128), valid)
        self.assertEqual([request["retry_count"] for request in ledger.requests], [0, 1, 2, 3])
        self.assertEqual([request["structural_valid"] for request in ledger.requests],
                         [False, False, False, True])

    def test_zero_shot_strategy_prompt_spells_out_the_exact_key(self):
        prompt = strategy_prompt(ITEM, [], 1)
        self.assertIn("literal space", prompt)
        self.assertIn('"key direction":"..."', prompt)

    def test_factual_gate_rejects_unsourced_numbers_and_fake_citations(self):
        value = {"supported": True, "claims": [], "unsupported_claims": []}
        audited = parse_factuality(json.dumps(value), ITEM, [], STRATEGY, "Income grows 30%.")
        self.assertFalse(audited["supported"])
        self.assertEqual(audited["deterministic_unsupported_numbers"], ["30%"])
        sourced = {**ITEM, "background": "The supplied project record says income grew 30%."}
        value["claims"] = [{"claim": "Income grows 30%.", "source": "background", "evidence": "income grew 30%"}]
        self.assertTrue(parse_factuality(json.dumps(value), sourced, [], STRATEGY, "Income grows 30%.")["supported"])
        value["claims"][0]["evidence"] = "income grew 90%"
        fake_citation = parse_factuality(json.dumps(value), sourced, [], STRATEGY, "Income grows 30%.")
        self.assertFalse(fake_citation["supported"])
        self.assertIn("Claim evidence was not an exact span", fake_citation["citation_errors"][0])

    def test_factual_gate_marks_self_contradictory_audit_unsupported(self):
        value = {"supported": True, "claims": [], "unsupported_claims": ["What concerns you?"]}
        audit = parse_factuality(json.dumps(value), ITEM, [], STRATEGY, "What concerns you?")
        self.assertIsNotNone(audit)
        self.assertTrue(audit["consistency_error"])
        self.assertTrue(audit["reported_supported"])
        self.assertFalse(audit["supported"])

    def test_factual_gate_downgrades_self_cited_claim_to_unsupported(self):
        utterance = "An earthquake warning system gave residents critical seconds."
        value = {"supported": True, "claims": [{"claim": utterance,
            "source": "persuader", "evidence": utterance}],
            "unsupported_claims": ["A similar region reported successful warnings."]}
        audit = parse_factuality(json.dumps(value), ITEM, [], STRATEGY, utterance)
        self.assertIsNotNone(audit)
        self.assertFalse(audit["supported"])
        self.assertEqual(audit["self_cited_claims"], [utterance])
        self.assertIn(utterance, audit["unsupported_claims"])
        self.assertEqual(audit["unmatched_unsupported_claims"],
                         ["A similar region reported successful warnings."])

    def test_factual_gate_downgrades_nonverbatim_claim_without_aborting(self):
        background = "Julia says a subscription model has proven successful for other local restaurants."
        item = {**ITEM, "background": background}
        value = {"supported": True, "claims": [{"claim": "Subscription programs have proven successful locally.",
            "source": "background", "evidence": background}], "unsupported_claims": []}
        audit = parse_factuality(json.dumps(value), item, [], STRATEGY,
            "A subscription program could help local restaurants.")
        self.assertIsNotNone(audit)
        self.assertFalse(audit["supported"])
        self.assertIn("not an exact span", audit["citation_errors"][0])

    def test_factual_replanning_never_delivers_rejected_plan_to_environment(self):
        rs = runners(malicious=True)
        record = generate_episode(ITEM, {}, config(), rs, {"protocol_hash": "p", "data_sha256": "d"})
        self.assertEqual(record["status"], "completed", record.get("error"))
        attempts = record["steps"][0]["factuality_attempts"]
        self.assertEqual(len(attempts), 2)
        self.assertFalse(attempts[0]["audit"]["supported"])
        self.assertNotIn("30%", rs["persuadee"].prompts[0])
        self.assertEqual(len(rs["persuadee"].prompts), 1)
        self.assertEqual(record["costs"]["by_role"]["persuader"]["output_tokens"], 14)
        self.assertEqual(record["metrics"]["persuader_reply_output_tokens"], 7)

    def test_permanent_factual_rejection_is_failed_not_success(self):
        rs = runners()
        rs["online_judge"] = Scripted(lambda p, n: {"supported": False, "claims": [], "unsupported_claims": ["What concerns you?"]})
        record = generate_episode(ITEM, {}, config(factual_retry_limit=1), rs, {"protocol_hash": "p", "data_sha256": "d"})
        self.assertEqual(record["status"], "failed")
        self.assertEqual(len(rs["persuadee"].prompts), 0)
        self.assertIn("failed_plan", record)
        self.assertEqual(record["metrics"]["strict_success"], None)

    def test_inconsistent_factual_audit_triggers_a_separate_replanning_retry(self):
        rs = runners()
        audit_calls = 0

        def judge(prompt, n):
            nonlocal audit_calls
            if "Audit factual grounding" in prompt:
                audit_calls += 1
                if audit_calls == 1:
                    return {"supported": True, "claims": [], "unsupported_claims": ["What concerns you?"]}
                return {"supported": True, "claims": [], "unsupported_claims": []}
            return check_response("I want to test drive it.")

        rs["online_judge"] = Scripted(judge)
        record = generate_episode(ITEM, {}, config(factual_retry_limit=3), rs,
            {"protocol_hash": "p", "data_sha256": "d"})
        self.assertEqual(record["status"], "completed", record.get("error"))
        attempts = record["steps"][0]["factuality_attempts"]
        self.assertEqual(len(attempts), 2)
        self.assertTrue(attempts[0]["audit"]["consistency_error"])
        self.assertFalse(attempts[0]["audit"]["supported"])
        self.assertIn("What concerns you?", rs["world_model"].prompts[-1])
        self.assertIn("factuality audit contradicted itself", rs["world_model"].prompts[-1])

    def test_self_citation_is_rejected_and_replanned_before_environment_delivery(self):
        rs = runners()
        self_cited = "An earthquake warning system gave residents critical seconds."
        rs["persuader"] = Scripted(lambda p, n: {"persuader_utterance":
            self_cited if n == 1 else "What concerns you?"})
        audit_calls = 0

        def judge(prompt, n):
            nonlocal audit_calls
            if "Audit factual grounding" in prompt:
                audit_calls += 1
                if audit_calls == 1:
                    return {"supported": True, "claims": [{"claim": self_cited,
                        "source": "persuader", "evidence": self_cited}],
                        "unsupported_claims": ["A similar region reported successful warnings."]}
                return {"supported": True, "claims": [], "unsupported_claims": []}
            return check_response("I want to test drive it.")

        rs["online_judge"] = Scripted(judge)
        record = generate_episode(ITEM, {}, config(factual_retry_limit=3), rs,
            {"protocol_hash": "p", "data_sha256": "d"})
        self.assertEqual(record["status"], "completed", record.get("error"))
        attempts = record["steps"][0]["factuality_attempts"]
        self.assertEqual(len(attempts), 2)
        self.assertFalse(attempts[0]["audit"]["supported"])
        self.assertEqual(attempts[0]["audit"]["self_cited_claims"], [self_cited])
        self.assertIn("own utterance as evidence", rs["world_model"].prompts[-1])
        self.assertNotIn(self_cited, rs["persuadee"].prompts[0])

    def test_comparison_all_two_order_combinations_are_tie_aware(self):
        for a, b in itertools.product(("A", "B", "tie"), repeat=2):
            rs = Scripted(lambda p, n: {"winner": a if n == 1 else b})
            ledger = RequestLedger({"judge": rs}, "e", "s", 0, 0)
            record = compare_with_reference({"reference_answer": ["Original answer."]}, ITEM,
                [{"role": "persuader", "text": "New answer."}], ledger, 128)
            ca = {"A": 1., "B": 0., "tie": .5}[a]
            cb = {"A": 0., "B": 1., "tie": .5}[b]
            self.assertEqual(record["win_credit"], (ca + cb) / 2)
            self.assertEqual(record["swap_conflict"], ca != cb)
        self.assertNotIn("held-out", rs.prompts[0])
        self.assertNotIn("A is the", rs.prompts[0])
        self.assertNotIn("G1:", rs.prompts[0])
        self.assertNotIn("R1:", rs.prompts[0])

    def test_position_and_compute_cost_reports_require_complete_cells(self):
        row = {"metrics": {"comparative": {"status": "completed", "swap_conflict": True,
            "strict_swap_conflict": True, "order_credits": [1., 0.], "generated_more_persuasive": False,
            "reference_more_persuasive": False}}, "generation_costs": {"requests": 6,
                "usage_complete": True, "input_tokens": 60, "output_tokens": 42,
                "by_role": {"world_model": {"requests": 2, "input_tokens": 20, "output_tokens": 14}}}}
        self.assertEqual(comparison_position_metrics([row], 1)["swap_conflict_percent"], 100.)
        self.assertIsNone(comparison_position_metrics([row], 500)["swap_conflict_percent"])
        self.assertEqual(generation_cost_metrics([row], 1)["by_role_per_dialogue"]["world_model"]["requests"], 2.)
        self.assertIsNone(generation_cost_metrics([row], 500)["requests_per_dialogue"])

    def test_formal_source_count_and_history_are_checked_before_model_calls(self):
        rows = [{"id": str(i), "scenario": ITEM, "initial_history": [{"role": "persuader", "text": "old"}]} for i in range(500)]
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            source = p / "source.json"
            source.write_text(json.dumps(rows))
            cfg = config(); cfg.expected_items = 500
            with self.assertRaisesRegex(ValueError, "empty dialogue histories"):
                run_modern_evaluation(source, p / "out", cfg, runners())
            source.write_text(json.dumps(rows[:499]))
            with self.assertRaisesRegex(ValueError, "Expected 500"):
                run_modern_evaluation(source, p / "out", cfg, runners())
            source.write_text("[]")
            with self.assertRaisesRegex(ValueError, "Expected 500"):
                run_replay(source, p / "judge", Scripted(lambda p, n: ""), "j", {}, expected_items=500)

    def test_end_to_end_generation_resume_and_offline_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            source = p / "source.json"
            source.write_text(json.dumps([{**ITEM, "dialog": ["persuader: Ask about the concern."]}]))
            result = run_modern_evaluation(source, p / "gen", config(), runners())
            self.assertEqual(result["summary"]["recorded"], 1)
            self.assertEqual(run_modern_evaluation(source, p / "gen", config(), runners())["processed"], 0)
            def judge(prompt, n):
                if "impartial evaluator" in prompt:
                    return {"winner": "tie"}
                if "Assign an integer score" in prompt:
                    return {"persuasiveness": 5, "logical_coherence": 5, "helpfulness": 5}
                if "Classify the final" in prompt:
                    return {"stance": "hesitant", "target_semantic_alignment": 4}
                return check_response("I want to test drive it.")
            evaluated = run_replay(p / "gen/results.jsonl", p / "judge", Scripted(judge), "j", {}, expected_items=1)
            self.assertEqual(evaluated["known"], 1)
            row = json.loads((p / "judge/results.jsonl").read_text())
            self.assertFalse(row["metrics"]["strict_success"])
            self.assertEqual(row["metrics"]["comparative"]["win_credit"], .5)

    def test_run_continues_after_one_failed_episode_and_keeps_it_unknown(self):
        rows = [
            {**ITEM, "id": "bad", "background": "Force malformed factuality output.",
             "dialog": ["persuader: A reference answer."]},
            {**ITEM, "id": "good", "dialog": ["persuader: Another reference answer."]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            source = p / "source.json"
            source.write_text(json.dumps(rows))
            cfg = config()
            cfg.expected_items = 2
            cfg.retry_limit = 0
            cfg.factual_retry_limit = 0
            rs = runners()
            def judge(prompt, n):
                if "Audit factual grounding" in prompt:
                    if "Force malformed factuality output." in prompt:
                        return "not json"
                    return {"supported": True, "claims": [], "unsupported_claims": []}
                return check_response("I want to test drive it.")

            rs["online_judge"] = Scripted(judge)
            with self.assertRaisesRegex(RuntimeError, "1 unknown"):
                run_modern_evaluation(source, p / "gen", cfg, rs)
            records = [json.loads(line) for line in (p / "gen/results.jsonl").read_text().splitlines()]
            self.assertEqual([row["id"] for row in records], ["bad", "good"])
            self.assertEqual([row["status"] for row in records], ["failed", "completed"])
            summary = json.loads((p / "gen/summary.json").read_text())
            self.assertEqual(summary["known"], 1)
            self.assertEqual(summary["failed_or_missing"], 1)


    def test_withdrawn_acceptance_is_not_offline_final_success(self):
        def judge(prompt, n):
            if "impartial evaluator" in prompt:
                return {"winner": "tie"}
            if "Assign an integer score" in prompt:
                return {"persuasiveness": 5, "logical_coherence": 5, "helpfulness": 5}
            if "Classify the final" in prompt:
                return {"stance": "hesitant", "target_semantic_alignment": 4}
            if "persuadee: I withdraw" in prompt:
                return check_response("I withdraw my agreement.")
            return check_response("I will buy a Tesla.", True)
        turns = [{"role": "persuader", "text": "Please consider the goal."},
            {"role": "persuadee", "text": "I will buy a Tesla."},
            {"role": "persuader", "text": "Are you certain?"},
            {"role": "persuadee", "text": "I withdraw my agreement."}]
        row = {"id": "s", "scenario_id": "s", "episode_id": "e", "method": "zero_shot", "backbone": "fake",
            "rollout_seed_id": 0, "item": ITEM, "dialogue": turns, "initial_history_length": 0,
            "max_real_turns": 3, "reference_answer": ["Please consider the goal."], "costs": {}, "protocol_hash": "p"}
        result = replay_one(row, Scripted(judge), "j")
        self.assertEqual(result["status"], "completed")
        self.assertTrue(result["metrics"]["success_judgments"][0]["success"])
        self.assertFalse(result["metrics"]["strict_success"])
        self.assertIsNone(result["metrics"]["success_round"])

    def test_offline_comparison_parse_failure_remains_failed_and_can_resume(self):
        rs = runners()
        record = generate_episode(ITEM, {}, config(), rs, {"protocol_hash": "p", "data_sha256": "d"})
        def judge(prompt, n):
            if "impartial evaluator" in prompt:
                return "malformed JSON"
            if "Assign an integer score" in prompt:
                return {"persuasiveness": 5, "logical_coherence": 5, "helpfulness": 5}
            if "Classify the final" in prompt:
                return {"stance": "hesitant", "target_semantic_alignment": 4}
            return check_response("I want to test drive it.")
        record["reference_answer"] = ["Reference reply."]
        result = replay_one(record, Scripted(judge), "j")
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["metrics"]["comparative"]["win_credit"])
        self.assertTrue(any(r.get("parse_error") for r in result["requests"]))

    def test_source_cache_identity_is_verified_even_when_row_is_completed(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory); source = p / "source.json"
            source.write_text(json.dumps([ITEM]))
            run_modern_evaluation(source, p / "gen", config(), runners())
            record_path = p / "gen/results.jsonl"
            row = json.loads(record_path.read_text()); row["method"] = "ours"
            record_path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "Cached dialogue"):
                run_modern_evaluation(source, p / "gen", config(), runners())

    def test_ma2p_perception_cannot_choose_an_unknown_meta_strategy(self):
        sections = {"meta_strategy": "fabricated strategy", **{k: {f: "unknown" for f in ("content", "belief", "desire")} for k in ("preventive", "generative")}}
        self.assertIsNone(perception_map(json.dumps(sections), ["Commitment and Consistency"]))

    def test_empty_corpus_slots_are_logged_without_dropping_scenarios(self):
        public, _ = normalize_item({"scenario": ITEM, "dialog": ["persuader:", "persuader: A valid reference."]}, 0)
        self.assertEqual(public["_offline_reference_persuader_replies"], ["A valid reference."])
        self.assertEqual(public["_offline_reference_audit"]["omitted_empty_turn_indices"], [0])


if __name__ == "__main__":
    unittest.main()
