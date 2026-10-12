"""Bounded one-step forecasts: one for zero-shot, at most three for PMM."""
from __future__ import annotations
from dataclasses import replace
from typing import Any
from evaluation.ledger import RequestLedger
from evaluation.matched_protocol169 import goal_prompt, parse_goal
from evaluation.revision_prompts import utterance_prompt, transition_prompt
from evaluation.revision_schema import single_text, parse_transition
from evaluation.rollout import RolloutPlanner, PlannerConfig, append_pair

# These are ordinal planning utilities, not calibrated success probabilities.
PROGRESS_VALUE = {"none": 0.0, "engagement": 0.25, "conditional": 0.5, "accepted": 1.0}


def forecast_realization_prompt(item: dict[str, Any], history: list[dict[str, Any]], remaining: int,
                                draft: str, forecast: str) -> str:
    return (utterance_prompt(item, history, remaining)
            + "\n\nTentative current-turn draft:\n" + draft
            + "\nWorld-model forecast of the reply to that exact draft:\n" + forecast
            + "\nThe forecast is an uncertain simulation, not an observed Persuadee statement. "
              "Use it to anticipate a concern when writing your ONE final current-turn utterance. "
              "Keep facts grounded in the supplied background and real dialogue. "
              "Do not claim the predicted reply has happened or that the goal has been accepted. "
              'Return JSON only: {"persuader_utterance":"..."}.')


def single_step_action(item: dict[str, Any], history: list[dict[str, Any]], ledger: RequestLedger,
                       config: PlannerConfig, method: str, turn: int, max_real_turns: int) -> dict[str, Any]:
    if method not in {"zero_shot", "ours"}:
        raise ValueError("Single-step forecasting supports zero-shot and preserved prediction PMM")
    if config.max_depth != 1 or config.reaction_samples_per_action != 1 or config.analysis_budget != 0:
        raise ValueError("Fast forecasting requires depth=1, K=1 and reply-only outputs")
    count = 1 if method == "zero_shot" else config.root_actions
    if not 1 <= count <= 3:
        raise ValueError("PMM may evaluate at most three candidate utterances")
    remaining = max_real_turns - turn + 1
    node = f"turn-{turn}/single-step"
    proposer = RolloutPlanner(ledger, replace(config, root_actions=count))
    actions = proposer.propose(item, history, count, remaining, node)
    trace = list(proposer.trace)
    candidates = []
    for action in actions:
        request_id = action['action_id'] + '/predict'
        prediction = ledger.structured('world_model', transition_prompt(item, history, action['text'], 0),
            request_id, lambda raw: parse_transition(raw, 0), max_tokens=config.max_reaction_tokens,
            temperature=config.world_model_temperature, top_p=config.world_model_top_p)
        candidate = {**action, 'predicted_reply': prediction['predicted_reply'], 'value': None}
        trace.append({'kind': 'world_model_prediction', 'action_id':action['action_id'],
                      'candidate_text':action['text'], 'predicted_reply':prediction['predicted_reply'],
                      'depth_remaining':1, 'reaction_sample_id':0})
        if method == 'ours':
            # One short paper2 evidence-first score per exact candidate forecast.
            branch = append_pair(history, action['text'], prediction['predicted_reply'], simulated=True)
            assessment = ledger.structured('progress_scorer', goal_prompt(item, branch),
                action['action_id'] + '/score', lambda raw: parse_goal(raw, branch, item),
                max_tokens=config.max_score_tokens)
            candidate['value'] = PROGRESS_VALUE[assessment['progress']]
            trace.append({'kind':'progress_score','action_id':action['action_id'],**assessment,
                          'ordinal_value':candidate['value']})
        candidates.append(candidate)
    selected_index = max(range(len(candidates)), key=lambda i:candidates[i]['value']) if method=='ours' else 0
    selected = candidates[selected_index]
    # Both methods hand one chosen forecast to the same fixed realization prompt.
    # The scored draft and the final realized utterance are stored separately.
    final = ledger.structured('persuader', forecast_realization_prompt(item, history, remaining,
        selected['text'], selected['predicted_reply']), node+'/realize',
        lambda raw:single_text(raw,'persuader_utterance'),max_tokens=config.max_candidate_tokens,
        temperature=config.proposer_temperature,top_p=config.proposer_top_p)
    return {'selected_action_id':selected['action_id'], 'selected_text':final,
            'selected_persuader_request_id':ledger.requests[-1]['request_id'],
            'selected_draft':selected['text'],'selected_forecast':selected['predicted_reply'],
            'candidate_actions':candidates,'trace':trace,'depth':1,'fallback_used':False,
            'planning_failure':None,'planning_mode':'single_step_forecast_then_realize',
            'search_summary':{'root_actions':len(actions),'reaction_samples_per_action':1,'depth':1,
                'world_model_prediction_count':len(candidates),
                'progress_score_count':len(candidates) if method=='ours' else 0,
                'realization_count':1,'score_applies_to':'draft_before_final_realization'}}
