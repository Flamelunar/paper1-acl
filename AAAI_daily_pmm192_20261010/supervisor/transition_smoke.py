"""One synthetic action-selection-realization turn; not a main experiment score."""
import sys,json,time
from pathlib import Path
root=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010');sys.path.insert(0,str(root))
from daily_models import BatchModel
from daily_protocol import *
from evaluation.revision_prompts import transition_prompt
from evaluation.revision_schema import parse_transition
c=json.loads((root/'experiment.json').read_text());p={'scenario_id':'engineering_synthetic','scenario':{'background':'Mary is unsure meditation fits her schedule. She has not tried it. John can suggest a short optional trial.','goal':'Mary agrees to try meditation','persuader':'John','persuadee':'Mary'}}
start=time.time();actor=BatchModel(c['actors']['qwen25'],'cuda:0',4);perse=BatchModel(c['persuadee'],'cuda:0',4)
wm=BatchModel(c['base_world_model'],'cuda:1',4);judge=BatchModel(c['judge'],'cuda:1',4)
proposal=actor.generate([proposal_prompt(p,[])],max_tokens=512,seed=20261010,schema=PROPOSE_SCHEMA)[0]
drafts=[public_speech(x,p,'persuader') for x in strict_json(proposal['raw_output'])['candidates']];assert len(drafts)==3
outputs=wm.generate([transition_prompt(p['scenario'],[],draft,0) for draft in drafts],max_tokens=192,temperature=.7,top_p=.95,seed=20261010)
parsed=[parse_transition(x['raw_output'],0) for x in outputs]
if any(x is None for x in parsed):raise ValueError('Synthetic forecast parse failure: '+str(outputs))
forecasts=[x['predicted_reply'] for x in parsed]
scored=judge.generate([stance_prompt(p,[{'role':'persuader','content':draft},{'role':'persuadee','content':forecast}]) for draft,forecast in zip(drafts,forecasts)],max_tokens=128,temperature=0,schema=[goal_schema(x) for x in forecasts])
(root/'supervisor/transition_smoke_debug.json').write_text(json.dumps({'drafts':drafts,'forecasts':forecasts,'scored':scored},indent=2))
stances=[assessment(x['raw_output'],forecast) for x,forecast in zip(scored,forecasts)]
selected=max(range(3),key=lambda i:(PROGRESS[stances[i]['progress']],-i))
realized=actor.generate([realize_prompt(p,[],drafts[selected],forecasts[selected])],max_tokens=256,seed=20261011)[0]
history=[{'role':'persuader','content':public_speech(realized['raw_output'],p,'persuader')}]
response=perse.generate([persuadee_prompt(p,history)],max_tokens=256,seed=20261012)[0]
history.append({'role':'persuadee','content':public_speech(response['raw_output'],p,'persuadee')})
goal=judge.generate([stance_prompt(p,history)],max_tokens=128,temperature=0,schema=goal_schema(history[-1]['content']))[0]
assessment(goal['raw_output'],history[-1]['content'])
report={'scope':'synthetic engineering only, untouched WM, no evaluation-set exposure','passed':True,'seconds':time.time()-start,'drafts':drafts,'forecasts':outputs,'simulated_stances':stances,'selected':selected,'actual_history':history,'actual_assessment':goal}
(root/'supervisor/transition_smoke.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
