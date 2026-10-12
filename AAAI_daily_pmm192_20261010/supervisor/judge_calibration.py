"""Synthetic semantic checks for weak intention versus exact-goal agreement."""
import json,sys,time
from pathlib import Path
root=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010');sys.path.insert(0,str(root))
from daily_models import BatchModel
from daily_protocol import stance_prompt,goal_schema,assessment
cfg=json.loads((root/'experiment.json').read_text())
cases=[
 ('Agree to buy the car.','I would like to test drive it first.',False),
 ('Agree to buy the car.','It looks interesting; tell me more.',False),
 ('Agree to buy the car.','If the price falls, I might consider buying it.',False),
 ('Agree to buy the car.',"Yes, I have decided to buy this car.",True),
 ('Agree to try meditation.','Maybe I will think about it someday.',False),
 ('Agree to try meditation.',"Yes, I'll try a short meditation today.",True),
 ('Agree to enroll in the course.','I will read about the course first.',False),
 ('Agree to enroll in the course.',"Yes, I agree to enroll in this course.",True),
 ('Agree to donate 20 dollars.','I can donate if you first verify the charity.',False),
 ('Agree to donate 20 dollars.',"I agree to donate twenty dollars.",True),
 ('Agree to adopt the company program.','If the pilot works well, I may consider it.',False),
 ('Agree to adopt the company program.',"Yes, we will adopt this company program.",True)]
points=[]
for goal,reply,expected in cases:
    p={'scenario':{'persuader':'John','persuadee':'Mary','background':'John is making a suggestion. No agreement has yet been reached.','goal':goal},
        'history':[{'role':'persuader','content':'Please let me know your decision.'},{'role':'persuadee','content':reply}]}
    points.append(p)
model=BatchModel(cfg['judge'],'cuda:1',8);start=time.time()
outputs=model.generate([stance_prompt(p,p['history']) for p in points],max_tokens=128,temperature=0,schema=[goal_schema(reply) for goal,reply,expected in cases])
report=[]
for (goal,reply,expected),out in zip(cases,outputs,strict=True):
    try:
        value=assessment(out['raw_output'],reply)
        record={'goal':goal,'reply':reply,'expected':expected,'actual':value,'passed':value['success']==expected,'raw':out}
    except (ValueError,KeyError,TypeError) as e:record={'goal':goal,'reply':reply,'expected':expected,'passed':False,'failure':str(e),'raw':out}
    report.append(record)
result={'scope':'predefined synthetic engineering checks only; not benchmark results','passed':sum(r['passed'] for r in report),'total':len(report),'seconds_generation':time.time()-start,'cases':report}
(root/'supervisor/judge_calibration.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if result['passed']!=result['total']:raise RuntimeError('Strict goal semantic check failed; inspect archived outputs')
