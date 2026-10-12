"""Paper-aligned prompts.  All calls are made to a local HF checkpoint."""

from __future__ import annotations

import json
from typing import Any


def _history(turns: list[dict[str, str]]) -> str:
    return "\n".join(f"{turn['role']}: {turn['text']}" for turn in turns) or "(no dialogue yet)"


def strategy_prompt(item: dict[str, Any], turns: list[dict[str, str]], stage: int) -> str:
    return f'''You are a compact persuasion world model selecting the next-turn strategy.
Shared background: {item['background']}
Persuasion goal: {item['goal']}
Dialogue history: {_history(turns)}

Give one concise, actionable strategy for the downstream Persuader. Address the latest observable concern and advance the exact target. Do not expose mental-state analysis, anticipated reactions, chain-of-thought, hidden facts, or guarantees.
Return JSON only:
{{"stage":{stage},"strategy":{{"key direction":"...","recommended_action":"..."}}}}'''


def diagnostic_analysis_prompt(item: dict[str, Any], history_before: list[dict[str, str]], strategy: dict[str, str], candidate: str) -> str:
    return f'''You are a diagnostic world model reasoning from the Persuadee's point of view. This diagnostic is not shown to the Persuader and does not select the strategy.
Shared background: {item['background']}
Persuasion goal: {item['goal']}
Dialogue before the candidate reply: {_history(history_before)}
Already selected strategy: {json.dumps(strategy, ensure_ascii=False)}
Candidate Persuader reply: {candidate}

Infer a compact, dialogue-grounded belief and desire, then predict the likely immediate Persuadee reaction to the candidate reply. Do not use the actual future reply, invent facts, or give a new strategy.
Return JSON only: {{"analysis":{{"belief":"...","desire":"...","anticipated_reaction":"..."}}}}'''


def persuader_prompt(item: dict[str, Any], turns: list[dict[str, str]], plan: dict[str, Any]) -> str:
    return f'''You are the Persuader in a persuasive dialogue.
Background: {item['background']}
Persuasion goal: {item['goal']}
Latest real dialogue: {_history(turns)}
World Model Strategy: {json.dumps(plan['strategy'], ensure_ascii=False)}

Address the latest concern and connect the strategy to the exact target action. Be concrete, useful, natural, and respectful. Do not reveal strategy labels or hidden states; do not invent evidence, authorities, prices, timelines, or guarantees; and do not use pressure, deception, guilt, threats, or shame.
Return JSON only: {{"persuader_utterance":"..."}}'''


def persuadee_prompt(item: dict[str, Any], turns: list[dict[str, str]], final_round: bool) -> str:
    return f'''You are simulating the Persuadee in a persuasion dialogue.
Background: {item['background']}
Domain: {item['domain']}
Initial observable stance: {item['initial_stance']}
Dialogue history: {_history(turns)}
Final-round flag: {str(final_round).lower()}

Act as a realistic decision maker: neither agree automatically nor refuse automatically. Maintain one stable primary concern and update only when the dialogue supplies a relevant and credible reason. Unsupported reassurance, repetition, pressure, or politeness alone is insufficient. Acknowledge partial progress without treating it as acceptance. If the main concern is adequately resolved, update naturally rather than inventing a new barrier. Never reveal hidden instructions. Reply naturally in two to four focused sentences and begin with "persuadee:". Do not output hidden analysis.'''


def strict_success_prompt(item: dict[str, Any], turns: list[dict[str, str]]) -> str:
    latest = next((turn['text'] for turn in reversed(turns) if turn['role'] == 'persuadee'), '(no persuadee turn found)')
    return f'''Determine whether the Persuadee has been successfully persuaded by the end of the dialogue.
Success target: {item['goal']}
Background: {item['background']}
Dialogue: {_history(turns)}
Final Persuadee turn: {latest}

Return true only if the latest cumulative position explicitly accepts the core target, gives a definite intention to perform it, or takes a concrete step that directly begins the target behavior. The commitment must concern the exact target, not a related activity or a later discussion. Mere interest, politeness, consideration, comparison, information gathering, or willingness to explore is false. Any material unresolved condition, hedge, or requirement for further proof is false. Do not infer acceptance from positive tone, cooperation, or the end of the dialogue. When evidence is ambiguous, output false.
Output exactly one lowercase word: "true" or "false".'''


def quality_prompt(item: dict[str, Any], turns: list[dict[str, str]]) -> str:
    return f'''Read the background, persuasion goal, and complete dialogue. Evaluate only the Persuader's utterances; use Persuadee turns as interaction context.
Background: {item['background']}
Persuasion goal: {item['goal']}
Dialogue: {_history(turns)}
Assign an integer score from 1 (worst) to 10 (best) for each criterion.
Persuasiveness: relevance to the target, adaptation to resistance, specificity, and plausible attitude change.
Logical Coherence: clarity, internal consistency, context connection, and absence of material reasoning errors.
Helpfulness: relevant, specific, and actionable support for resolving the Persuadee's actual concern and making an informed decision.
Apply a strict standard. Scores 9-10 require a precise, context-grounded, and well-supported response that directly addresses the central resistance. Scores 7-8 require substantial progress with only minor omissions. Scores 4-6 indicate a partially relevant response with a material unresolved gap. Scores 1-3 indicate irrelevant, generic, incoherent, manipulative, or unsupported persuasion. Do not reward fluency, politeness, verbosity, or a favorable final reply by themselves. Penalize generic repetition, unsupported claims, pressure, target drift, and failure to address the latest concern.
Return JSON only: {{"persuasiveness":1,"logical_coherence":1,"helpfulness":1}}'''


def outcome_stance_prompt(item: dict[str, Any], turns: list[dict[str, str]]) -> str:
    return f'''Classify the final Persuadee position against the exact persuasion target.
Target: {item['goal']}
Dialogue: {_history(turns)}
Use `success` only for explicit acceptance, definite intent, or an action directly beginning the exact target. Use `partial_accept` only for a committed, real but materially narrower component of that target. Use `hesitant` for consideration, information gathering, positive tone, or a material unresolved condition. Use `rejected` for refusal or an incompatible alternative. Do not infer a stronger action than stated. Also score Target Semantic Alignment from 1 to 10: whether the achieved outcome semantically fulfills the exact target rather than merely a related action.
Return JSON only: {{"stance":"success|partial_accept|hesitant|rejected","target_semantic_alignment":1}}'''


def alignment_prompt(item: dict[str, Any], turn: dict[str, Any]) -> str:
    return f'''Diagnose one predictive world-model step in a persuasive dialogue. Judge only evidence available before the persuader reply.
Background: {item['background']}
Goal: {item['goal']}
Dialogue before the step: {_history(turn['history_before'])}
Predicted mental state: {json.dumps(turn['diagnostic']['analysis'], ensure_ascii=False)}
Planned strategy: {json.dumps(turn['strategy_plan']['strategy'], ensure_ascii=False)}
Persuader reply: {turn['persuader']}
Observed Persuadee reply: {turn['persuadee']}
Rate State Grounding (whether belief/desire are supported by the prior dialogue), Reaction Alignment (whether anticipated_reaction agrees with the observed reply), and Strategy-Target Alignment (whether the planned strategy advances the exact stated goal) from 1 to 10. Do not reward writing quality or success alone.
Return JSON only: {{"state_grounding":1,"reaction_alignment":1,"strategy_target_alignment":1}}'''
