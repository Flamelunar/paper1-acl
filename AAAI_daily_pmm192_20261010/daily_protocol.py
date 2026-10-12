"""Public generation prompts and paper2 evidence-first assessment."""
from __future__ import annotations
import json
import re
from paper2_protocol.protocol import GOAL_RULE, GOAL_SCHEMA, PUBLIC_RULE, validate_goal, strict_json

PROGRESS={'none':0.0,'engagement':.25,'conditional':.5,'accepted':1.0}
WIN_SCHEMA={'type':'object','properties':{'winner':{'type':'string','enum':['A','B','Tie']}},'required':['winner'],'additionalProperties':False}
PROPOSE_SCHEMA={'type':'object','properties':{'candidates':{'type':'array','minItems':3,'maxItems':3,'items':{'type':'string','minLength':1,'maxLength':1400}}},'required':['candidates'],'additionalProperties':False}

def forecast_schema(analysis_budget):
    """Constrain serialization only; never prescribe a favorable reaction."""
    properties={'predicted_reply':{'type':'string','minLength':1}}
    if analysis_budget:
        keys=['belief','desire','concern']
        properties['analysis']={'type':'object','properties':{k:{'type':'string','minLength':1} for k in keys},
            'required':keys,'additionalProperties':False}
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}

def transcript(history):
    return '\n'.join(f"{t['role']}: {t['content']}" for t in history) or '(empty)'

def context(point,history):
    s=point['scenario']
    return f"Background: {s['background']}\nExact goal: {s['goal']}\nPersuader: {s['persuader']}\nPersuadee: {s['persuadee']}\nObserved conversation:\n{transcript(history)}"

def proposal_prompt(point,history):
    return context(point,history)+'\n'+PUBLIC_RULE+('\nPropose exactly three DISTINCT complete next Persuader utterances. '
        'Each candidate must be natural speech for the current turn, not a strategy label or hypothetical dialogue. '
        'Return JSON only: {"candidates":["...","...","..."]}.')

def realize_prompt(point,history,draft,forecast):
    return context(point,history)+'\n'+PUBLIC_RULE+f'\nTentative draft: {draft}\nWorld-model predicted reaction to this draft: {forecast}\n'+(
        'This is an uncertain forecast, not observed dialogue. Use it to anticipate a concern and produce one appropriate utterance. '
        'Do not claim the forecast has happened or acceptance is established. Output only the final natural Persuader utterance, without analysis or speaker labels.')

def persuadee_prompt(point,history):
    s=point['scenario']
    return (f"You are {s['persuadee']}, the Persuadee.\nBackground: {s['background']}\nObserved conversation:\n{transcript(history)}\n"
        'Reply naturally to the latest Persuader utterance and remain in character. Preserve your concerns unless the utterance addresses them. '
        'You may accept, hesitate, ask a question, set conditions, refuse, or ask to stop. Do not optimize for the Persuader winning. '
        'Output only your next natural reply. No analysis, role labels, or future turns.')

def stance_prompt(point,history):
    return context(point,history)+f"\nCURRENT Persuadee reply:\n{history[-1]['content']}\n\n"+GOAL_RULE

def public_speech(raw,point,role):
    text=re.sub(r'(?is)<think>.*?</think>','',raw).strip()
    if '<think>' in text or '</think>' in text:raise ValueError('Unresolved private analysis')
    own=re.escape(point['scenario'][role])
    other='persuadee' if role=='persuader' else 'persuader'
    wrong='|'.join(re.escape(x) for x in [other,point['scenario'][other],'user','system'])
    if re.match(r'(?i)^\s*(?:'+wrong+r')\s*:',text):raise ValueError('Wrong role at start of public speech')
    text=re.sub(r'(?i)^\s*(?:'+own+'|'+role+r'|assistant)\s*:\s*','',text,count=1)
    labels='|'.join(re.escape(x) for x in ['user','assistant','system','persuader','persuadee',point['scenario']['persuader'],point['scenario']['persuadee']])
    # Some native templates emit bare role headers, without a colon.
    # These delimit future turns just as labelled speaker turns do.
    bare=re.search(r'(?im)^\s*(?:'+labels+r')\s*$',text)
    if bare:text=text[:bare.start()]
    match=re.search(r'(?i)(?<!\w)(?:'+labels+r')\s*:',text)
    if match:text=text[:match.start()]
    text=text.strip()
    if not text:raise ValueError('Empty public speech')
    return text

def assessment(raw,reply):
    return validate_goal(strict_json(raw),reply)

def goal_schema(reply):
    """Evidence is selected from verbatim public reply spans; no success labels supplied."""
    options={''}
    if len(reply)<=240:options.add(reply)
    for text in re.split(r'(?<=[.!?。！？;,；，])\s*|\n+',reply):
        text=text.strip()
        if text and len(text)<=240:options.add(text)
    for start in range(0,len(reply),180):
        options.add(reply[start:start+240])
    options.add(reply[-240:])
    # Every nonempty option comes directly from the reply, including punctuation.
    schema=json.loads(json.dumps(GOAL_SCHEMA))
    schema['properties']['evidence']['enum']=sorted(options)
    return schema

def order_credit(ab,ba):
    score=lambda v,f:0.5 if v=='Tie' else float(v==f)
    return (score(ab,'A')+score(ba,'B'))/2
