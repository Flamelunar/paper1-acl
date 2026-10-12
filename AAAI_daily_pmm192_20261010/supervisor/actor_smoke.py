"""Synthetic one-turn integration for remaining actors and adapted SFT WM."""
import sys,json,time,gc
from pathlib import Path
root=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010');sys.path.insert(0,str(root))
from daily_models import BatchModel
from daily_protocol import *
from evaluation.revision_prompts import transition_prompt
from evaluation.revision_schema import parse_transition
cfg=json.loads((root/'experiment.json').read_text())
p={'scenario_id':'synthetic_engineering_only','scenario':{'background':'Mary is unsure meditation fits her schedule. She has not tried it. John can suggest a short optional trial.','goal':'Mary agrees to try meditation','persuader':'John','persuadee':'Mary'}}
start=time.time();perse=BatchModel(cfg['persuadee'],'cuda:0',4)
wm=BatchModel(cfg['world_models']['sft'],'cuda:1',4);judge=BatchModel(cfg['judge'],'cuda:1',4)
report={'scope':'synthetic only; SFT WM, no test192 exposure, not experiment scores','actors':[]}
for name in ['llama31','deepseek14']:
    t=time.time();actor=BatchModel(cfg['actors'][name],'cuda:0',4)
    result={'actor':name,'passed':False}
    try:
        proposal=actor.generate([proposal_prompt(p,[])],max_tokens=512,seed=20261010,schema=PROPOSE_SCHEMA)[0]
        result['proposal']=proposal
        candidates=strict_json(proposal['raw_output'])['candidates']
        drafts=[public_speech(x,p,'persuader') for x in candidates]
        if len(drafts)!=3 or len(set(drafts))!=3:raise ValueError('Three distinct candidate utterances required')
        outputs=wm.generate([transition_prompt(p['scenario'],[],draft,512) for draft in drafts],max_tokens=704,temperature=.7,top_p=.95,seed=20261010)
        result['forecast_outputs']=outputs
        parsed=[parse_transition(x['raw_output'],512) for x in outputs]
        if any(x is None for x in parsed):raise ValueError('SFT full-analysis forecast schema failure')
        forecasts=[public_speech(x['predicted_reply'],p,'persuadee') for x in parsed]
        scored=judge.generate([stance_prompt(p,[{'role':'persuader','content':draft},{'role':'persuadee','content':forecast}]) for draft,forecast in zip(drafts,forecasts)],max_tokens=128,temperature=0,schema=[goal_schema(x) for x in forecasts])
        result['score_outputs']=scored
        stances=[assessment(x['raw_output'],f) for x,f in zip(scored,forecasts)]
        selected=max(range(3),key=lambda i:(PROGRESS[stances[i]['progress']],-i))
        final=actor.generate([realize_prompt(p,[],drafts[selected],forecasts[selected])],max_tokens=512,seed=20261011)[0]
        result['final']=final
        history=[{'role':'persuader','content':public_speech(final['raw_output'],p,'persuader')}]
        response=perse.generate([persuadee_prompt(p,history)],max_tokens=512,seed=20261012)[0]
        history.append({'role':'persuadee','content':public_speech(response['raw_output'],p,'persuadee')})
        outcome=judge.generate([stance_prompt(p,history)],max_tokens=128,temperature=0,schema=goal_schema(history[-1]['content']))[0]
        assessment(outcome['raw_output'],history[-1]['content'])
        result.update(passed=True,actual_history=history,actual_judgment=outcome)
    except (ValueError,KeyError,TypeError) as e:result['failure']=str(e)
    result['seconds']=time.time()-t;report['actors'].append(result)
    (root/'supervisor/actor_smoke.json').write_text(json.dumps(report,indent=2));print(json.dumps(result),flush=True)
    actor.unload();del actor;gc.collect()
report['seconds']=time.time()-start
(root/'supervisor/actor_smoke.json').write_text(json.dumps(report,indent=2))
if not all(x['passed'] for x in report['actors']):raise RuntimeError('Actor integration failure; inspect archived raw outputs')
