"""Engineering-only batched BF16 checks; never uses the fixed192 evaluation set."""
import gc,json,sys,time
from pathlib import Path
root=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010')
sys.path.insert(0,str(root))
from daily_models import BatchModel
from daily_protocol import public_speech,assessment,WIN_SCHEMA
c=json.loads((root/'experiment.json').read_text())
p={'scenario':{'persuader':'John','persuadee':'Mary','background':'Mary dislikes pushy advice.','goal':'try meditation'}}
tasks=[('qwen25',c['actors']['qwen25'],'cuda:0','Reply with one short greeting only.',None),
 ('persuadee',c['persuadee'],'cuda:0','You are Mary. John says: Would you like to try one minute of meditation? Reply with one short sentence.',None),
 ('judge',c['judge'],'cuda:1','Which is more persuasive? A: Please try. B: Try if comfortable. Return JSON only with winner A, B, or Tie.',WIN_SCHEMA),
 ('deepseek14',c['actors']['deepseek14'],'cuda:0','Reply with one short greeting only.',None)]
report=[]
for label,path,device,prompt,schema in tasks:
    t=time.time();model=BatchModel(path,device,2)
    out=model.generate([prompt,prompt],max_tokens=64,temperature=0,schema=schema)
    assert len(out)==2 and all(x['raw_output'] for x in out)
    if schema:
        assert all(json.loads(x['raw_output'])['winner'] in ['A','B','Tie'] for x in out)
    else:
        role='persuadee' if label=='persuadee' else 'persuader'
        for x in out:public_speech(x['raw_output'],p,role)
    report.append({'component':label,'seconds_including_load':time.time()-t,'outputs':out})
    print(json.dumps(report[-1]),flush=True)
    model.unload();del model;gc.collect()
(root/'supervisor/inference_smoke.json').write_text(json.dumps({'scope':'synthetic context only; no test scores','checks':report},indent=2))
