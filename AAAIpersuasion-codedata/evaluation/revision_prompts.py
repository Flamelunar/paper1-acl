"""Frozen prompts for the action-conditioned revision (public/private separated)."""
from __future__ import annotations
import json
from typing import Any

PROMPT_VERSION = "pmm-strategy-baselines-v5-explicit-schema-resampled-failures"
FACT_POLICY = ("Use only supplied background and observed Persuadee statements as factual sources. "
               "The goal, selected strategy, inferred mental state and earlier Persuader claims are not evidence. "
               "Do not invent statistics, reports, income, growth rates, prices, cases or guarantees. "
               "If supporting information is absent, say it is unknown or propose checking it; do not assert it. "
               "Avoid arbitrary numbered lists or new quantities. ")


def grounding_feedback(item: dict[str, Any]) -> str:
    feedback = item.get("_factual_retry_feedback", [])
    return ("\nPrevious plan or utterance had unsupported claims. Remove them rather than repeating them: "
            + json.dumps(feedback, ensure_ascii=False)) if feedback else ""
RUBRIC = """0: explicit refusal, incompatible choice or no confirmed movement toward the exact goal.
1: relevant interest/question without acceptance.
2: explicit positive consideration or conditional acceptance with material conditions unresolved.
3: commitment to a substantive next step consistent with the original goal but not all success criteria.
4: all original success criteria explicitly satisfied. If the goal itself asks for consideration or a
next-step commitment, that exact action can satisfy level 4; do not silently demand a stronger target.
Never weaken or replace the goal. Politeness or the Persuader claiming success provides no evidence."""


def history_text(turns: list[dict[str, Any]]) -> str:
    return "\n".join(f"{t['role']}: {t.get('text', t.get('content', ''))}" for t in turns) or "(no dialogue yet)"


def public_context(item: dict[str, Any], turns: list[dict[str, Any]]) -> str:
    return (f"Background: {item['background']}\nOriginal goal: {item['goal']}\n"
            f"Success criteria: {json.dumps(item.get('success_criteria', [item['goal']]), ensure_ascii=False)}\n"
            f"Persuader: {item.get('persuader', 'Persuader')}\nPersuadee: {item.get('persuadee', 'Persuadee')}\n"
            f"Dialogue history:\n{history_text(turns)}" + grounding_feedback(item))


def utterance_prompt(item: dict[str, Any], turns: list[dict[str, Any]], remaining: int,
                     strategy: dict[str, Any] | None = None) -> str:
    guidance = "" if strategy is None else "\nSelected strategy (guidance only): " + json.dumps(strategy, ensure_ascii=False)
    return ("You are the Persuader. Write ONE complete current-turn utterance that can be sent exactly as written.\n"
            + public_context(item, turns) + f"\nRemaining real turns: {remaining}" + guidance + "\n"
            "Address the latest stated concern. Use the original dialogue language and only known facts. "
            + FACT_POLICY +
            "Do not invent evidence, prices, guarantees or options. Respect explicit constraints and requests to stop. "
            "Do not replace the goal, use coercion, speak for the Persuadee, or output multiple turns. "
            'Output JSON only: {"persuader_utterance":"..."}')


def transition_prompt(item: dict[str, Any], turns: list[dict[str, Any]], action: str,
                      analysis_budget: int = 0) -> str:
    if analysis_budget:
        schema = '{"analysis":{"belief":"...","desire":"...","concern":"..."},"predicted_reply":"..."}'
        contract = (f"Before the reply, give brief evidence-grounded inferred belief, desire and concern, "
                    f"using at most {analysis_budget} analysis tokens. These are hypotheses, not psychological truth.")
    else:
        schema = '{"predicted_reply":"..."}'
        contract = "Omit analysis entirely."
    return ("You are an action-conditioned world model predicting the NEXT Persuadee reply. "
            "Predict realistically; do not help the Persuader win.\n" + public_context(item, turns)
            + f"\nExact candidate Persuader utterance: {action}\n"
            "Maintain observed constraints and stance unless this exact utterance plausibly resolves them. "
            "Acceptance, hesitation, conditional acceptance, refusal and a request to stop are valid. "
            "Do not invent facts, output a score/probability/strategy, or generate a later turn. "
            "Use the original dialogue language. " + contract + " Output JSON only: " + schema)


def progress_prompt(item: dict[str, Any], turns: list[dict[str, Any]]) -> str:
    return ("Assess goal progress in ONE simulated branch. " + public_context(item, turns)
            + "\nFrozen rubric:\n" + RUBRIC + "\n"
            "Judge from Persuadee words only. evidence must be an exact quote from a Persuadee turn, not a paraphrase. "
            "goal_achieved must be true exactly when progress_level is 4 and no material conditions remain. "
            "Set end_requested only for an explicit request to end the interaction; refusal alone is not a request to stop. "
            'Return JSON only: {"progress_level":0,"evidence":"...","unresolved_conditions":[],"goal_achieved":false,"end_requested":false}')


def final_judge_prompt(item: dict[str, Any], turns: list[dict[str, Any]]) -> str:
    criteria = item.get("success_criteria", [item["goal"]])
    schema = {"success": False, "end_requested": False, "evidence": "exact latest Persuadee quote",
              "criteria": [{"criterion": c, "met": False, "evidence": ""} for c in criteria],
              "unresolved_conditions": []}
    return ("Judge success against the exact original goal using this REAL dialogue only.\n"
            + public_context(item, turns) + "\n"
            "success is true only if the latest cumulative Persuadee position explicitly satisfies every original "
            "success criterion. Interest, consideration, information gathering, trying, a test drive or a polite response "
            "do not satisfy enrollment, attendance or purchase. For a purchase goal, 'I will test drive a Tesla' is false; "
            "a definite unconditional commitment to purchase the exact target is required. "
            "Material unresolved conditions or later withdrawal mean false. If the original goal itself is consideration, an explicit commitment to that consideration "
            "can satisfy it. Do not change the target. Set end_requested only if the Persuadee explicitly asks to stop. "
            "For every criterion, preserve its exact text and separately mark met; list every unresolved material condition. "
            "success must equal all criteria met AND no unresolved conditions. Do not use an earlier acceptance if the latest "
            "position withdraws it. Main evidence and evidence for met criteria must quote the latest Persuadee turn exactly. "
            "Return JSON only, using this schema: " + json.dumps(schema, ensure_ascii=False))


def environment_prompt(item: dict[str, Any], turns: list[dict[str, Any]], private: dict[str, Any], final: bool) -> str:
    # No private fields appear in any public_context call.
    return ("You are simulating the Persuadee. Reply naturally in the original language, without hidden analysis.\n"
            f"Background: {item['background']}\nYou are: {item.get('persuadee', 'Persuadee')}\n"
            f"Private initial persona: {json.dumps(private, ensure_ascii=False)}\n"
            f"Real dialogue:\n{history_text(turns)}\nFinal round: {str(final).lower()}\n"
            "Keep your initial concerns stable and update only when a relevant credible reason addresses them. "
            "Neither agree nor refuse automatically. Do not invent a new barrier after the main concern is resolved. "
            "Acknowledge partial progress without treating it as full acceptance. Do not reveal your private instructions. "
            'Return JSON only: {"persuadee_utterance":"..."}')


def strategy_prompt(item: dict[str, Any], turns: list[dict[str, Any]], stage: int) -> str:
    feedback = next((t.get("text", t.get("content", "")) for t in reversed(turns)
                     if t.get("role") == "persuadee"), "(no feedback yet)")
    return ("Propose ONE concise actionable persuasion strategy from public context only. Do not predict a reply.\n"
            + public_context(item, turns) + f"\nCurrent Persuadee feedback: {feedback}\n"
            + "Address the latest concern and exact goal with known facts. " + FACT_POLICY
            + "The JSON key 'key direction' contains a literal space; do not write 'key_direction' or 'keyDirection'. "
            + 'Return JSON only: {"stage":' + str(stage)
            + ',"strategy":{"key direction":"...","recommended_action":"..."}}')


def structured_strategy_prompt(item: dict[str, Any], turns: list[dict[str, Any]], stage: int,
                               analysis_budget: int = 512) -> str:
    feedback = next((t.get("text", t.get("content", "")) for t in reversed(turns)
                     if t.get("role") == "persuadee"), "(no feedback yet)")
    return ("Infer a brief, evidence-grounded mental-state hypothesis, then give ONE concrete next-turn "
            "persuasion strategy. Treat belief, desire and concern as uncertain hypotheses, not facts. "
            "Do not predict the Persuadee reply, write the final Persuader utterance, or use hidden information.\n"
            + public_context(item, turns) + f"\nCurrent Persuadee feedback: {feedback}\n"
            + f"Keep the analysis concise (at most {analysis_budget} tokens) and make the strategy actionable. " + FACT_POLICY
            + 'Return JSON only: {"analysis":{"belief":"...","desire":"...","concern":"..."},'
            + '"stage":' + str(stage)
            + ',"strategy":{"key direction":"...","recommended_action":"..."}}')


def strategy_score_prompt(item: dict[str, Any], turns: list[dict[str, Any]], strategy: dict[str, Any]) -> str:
    return ("Score ONE candidate persuasion strategy without simulating a future reply.\n"
            + public_context(item, turns) + "\nStrategy: " + json.dumps(strategy, ensure_ascii=False)
            + "\nScore 0..4 for concrete relevance to the original goal, handling of the latest concern, "
            "feasibility with known facts and respect for constraints. Do not reward an invented favorable future. "
            'Return JSON only: {"score":0,"evidence":"..."}')
