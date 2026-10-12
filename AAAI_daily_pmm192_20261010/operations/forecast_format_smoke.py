"""Synthetic multi-turn forecasts: structure checks, never benchmark scores."""
import json,sys,time
from pathlib import Path
root=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010')
sys.path.insert(0,str(root))
from daily_models import BatchModel
from daily_protocol import forecast_schema
from evaluation.revision_prompts import transition_prompt
from evaluation.revision_schema import parse_transition
c=json.loads((root/'experiment.json').read_text())
scenario={'background':'Mary is busy this week. John has tried meditation and offers an optional short session, without claiming medical benefits.','goal':'Mary agrees to try meditation','persuader':'John','persuadee':'Mary'}
history=[{'role':'persuader','content':'Would you like to try meditation together?'},{'role':'persuadee','content':'I might, but I am busy this week.'}]
actions=['We can choose a time next week that suits you.','Would a short optional session on Sunday work for you?','If you would rather wait, we can discuss a convenient time later.']
report={'scope':'synthetic multi-turn engineering; no test scenarios or benchmark scores','checks':[]}
for method,budget in [('pmm',0),('sft',512)]:
 model=BatchModel(c['world_models'][method],'cuda:0',3)
 outputs=model.generate([transition_prompt(scenario,history,a,budget) for a in actions],max_tokens=budget+192,temperature=.7,top_p=.95,seed=20261010,schema=forecast_schema(budget))
 parsed=[parse_transition(x['raw_output'],budget) for x in outputs]
 report['checks'].append({'method':method,'use_cache':model.model.config.use_cache,'outputs':outputs,'passed':all(x is not None for x in parsed)})
 model.unload()
 if not report['checks'][-1]['passed']:break
report['passed']=len(report['checks'])==2 and all(x['passed'] for x in report['checks'])
(root/'supervisor/forecast_format_smoke.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report),flush=True)
if not report['passed']:raise SystemExit(1)
