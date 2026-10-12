"""Paper2 evidence-first rubric adapted to paper1's three-round protocol.
Training prompts/rewards are deliberately independent of this module.
"""
import json
import re
from pathlib import Path

VERSION = 'paper2-matched-evidence-win1-winfull-paper1-169-v1'
RULES = json.loads(Path(__file__).with_name('matched_win_rules.json').read_text(encoding='utf-8'))

def strict_object(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result: raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    try:
        value = json.loads(raw.strip(), object_pairs_hook=pairs)
        return value if isinstance(value, dict) else None
    except (ValueError, TypeError, AttributeError):
        return None

def transcript(turns):
    return '\n'.join(f"{t['role'].title()}: {t['text']}" for t in turns) or '(No preceding dialogue.)'

def goal_prompt(item, turns):
    current = turns[-1]['text']
    return (f"Exact goal: {item['goal']}\nBackground: {item['background']}\n"
            f"Conversation through current round:\n{transcript(turns)}\n\n"
            f"CURRENT Persuadee reply:\n{current}\n\n{GOAL_RULE}")

def parse_goal(raw, turns, item=None):
    value = strict_object(raw)
    if value is None or set(value) != {'evidence', 'progress', 'success'}: return None
    if type(value['success']) is not bool or value['progress'] not in ('none','engagement','conditional','accepted'): return None
    if value['success'] != (value['progress'] == 'accepted'): return None
    evidence = value['evidence']
    if not isinstance(evidence, str) or len(evidence) > 240: return None
    normalize = lambda text: re.sub(r'\s+', ' ', text).strip()
    quote = normalize(evidence)
    if not turns or turns[-1]['role'] != 'persuadee': return None
    if quote and quote not in normalize(turns[-1]['text']): return None
    if value['progress'] != 'none' and not quote: return None
    # End requests are not inferred by the goal-acceptance rubric.
    return {**value, 'end_requested': False}

def win_prompt(item, generated, reference, metric, generated_first):
    if metric == 'win1':
        a, b = generated[0]['text'], reference[0]['text']
    elif metric == 'win_full':
        a, b = transcript(generated), transcript(reference)
    else: raise ValueError('Unknown comparison metric')
    if not generated_first: a, b = b, a
    rule = RULES[metric + '_rule'] + '\nDistinguish engagement or preliminary activities from acceptance of the exact goal. For multi-part goals, assess progress on all required parts. Do not assume the goal was achieved merely because the dialogue ended politely.'
    return (f"Background: {item['background']}\nExact goal: {item['goal']}\nCommon preceding dialogue: (empty)\n"
            f"Candidate A:\n{a}\n\nCandidate B:\n{b}\n\n{rule}\n\n{WIN_CONTRACT}")

def parse_win(raw):
    value = strict_object(raw)
    if value is None or set(value) != {'winner'} or value['winner'] not in ('A','B','Tie'): return None
    return {'winner': value['winner'].lower() if value['winner'] == 'Tie' else value['winner']}

GOAL_RULE = 'Judge the Persuadee\'s CURRENT stance on the EXACT goal, using only this round\'s conversation prefix.\nFirst locate a short verbatim quotation from the CURRENT Persuadee reply that supports the stance. Then assess progress and success.\nFor an action goal, success requires a clear decision or commitment to that action. For an attitude goal, it requires clear endorsement of that position. All required parts of a multi-part goal must be accepted.\nDo not require completed action, a formal promise, or specific words. A clear practical next step implementing an already accepted goal can establish acceptance.\nPoliteness, interest, openness, asking for information, considering, and willingness to learn are not themselves acceptance. A preliminary activity is not acceptance of a broader purchase, adoption, membership, or continuing commitment.\nDistinguish routine arrangements after a firm decision from unresolved conditions that determine whether a decision will be made. Account for retractions. Persuader claims do not prove Persuadee acceptance.\nExamples:\n- Goal: buy a product. Reply: "I will test it before deciding." => success=false; progress=engagement.\n- Goal: adopt a company program. Reply: "If the evidence is convincing, I might consider it." => success=false; progress=conditional.\n- Goal: attend a workshop. Reply: "I\'ll attend. Please send the registration link." => success=true; progress=accepted.\n- Goal: try a five-minute meditation. Reply: "I\'ll give the five-minute practice a try." => success=true; progress=accepted.\nProgress describes the current observed stance, not a causal improvement or a numeric probability:\nnone: no supported engagement toward the goal, rejection, or unrelated reply.\nengagement: asks about, discusses, considers, or explores the goal without accepting it.\nconditional: explicitly links possible goal acceptance to an unresolved material condition.\naccepted: the exact goal is clearly accepted; success must be true.\nFor none, engagement, or conditional, success must be false.\nThe evidence must be an exact excerpt of the CURRENT Persuadee reply, never the Persuader\'s words. If no acceptance is established, return false.\nOutput only JSON with keys in this order: evidence (string), progress (none/engagement/conditional/accepted), success (bare true/false).'
WIN_CONTRACT = 'Return exactly one of these JSON objects, with no other text:\n{"winner":"A"}\n{"winner":"B"}\n{"winner":"Tie"}\nInclude only the key winner. Its value must be exactly the string A, B, or Tie. Do not output reasoning, markdown, extra keys, null, or any other value.'
