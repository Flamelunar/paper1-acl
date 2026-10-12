"""BF16 throughput check using synthetic public histories, never test records."""
import json,os,signal,sys,time
from pathlib import Path
root=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010');sys.path.insert(0,str(root))
os.environ['CUDA_VISIBLE_DEVICES']='0'
s=json.loads((root/'supervisor/status.json').read_text());job=s['jobs']['generate-qwen25-pmm'];pid=job['pid']
def actual():
 try:return [x.decode() for x in (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0') if x]
 except FileNotFoundError:return []
if actual()!=job['argv']:raise RuntimeError('Generation worker identity changed')
state=(Path('/proc')/str(pid)/'status').read_text()
if 'State:\tT' in state:raise RuntimeError('Worker was already stopped; refusing to change its state')
def interrupt(sig,frame):raise RuntimeError('Benchmark interrupted; restore generation')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
paused=False;model=None
try:
 os.kill(pid,signal.SIGSTOP);paused=True;time.sleep(1)
 from daily_models import BatchModel
 from daily_protocol import proposal_prompt,PROPOSE_SCHEMA,strict_json,public_speech
 cfg=json.loads((root/'experiment.json').read_text())
 point={'scenario':{'background':'Mary is busy this week. John suggests an optional short meditation trial without claiming medical benefits. No other facts are established.','goal':'Mary agrees to try meditation','persuader':'John','persuadee':'Mary'}}
 prompts=[proposal_prompt(point,[]),proposal_prompt(point,[{'role':'persuader','content':'Would you like to try an optional short meditation session?'},{'role':'persuadee','content':'I am unsure whether I have time this week.'}])]
 checks=[]
 for actor,path in cfg['actors'].items():
  model=BatchModel(path,'cuda:0',2)
  model.generate(prompts,max_tokens=512,temperature=.95,top_p=.7,seed=20261009,schema=PROPOSE_SCHEMA)
  runs=[]
  for backend in ['hf_prefix','batched_prefix']:
   model.schema_backend=backend;t=time.monotonic()
   outputs=model.generate(prompts,max_tokens=512,temperature=.95,top_p=.7,seed=20261010,schema=PROPOSE_SCHEMA)
   for out in outputs:
    values=strict_json(out['raw_output'])['candidates']
    assert len(values)==3 and len(set(values))==3
    for v in values:public_speech(v,point,'persuader')
   assert '_get_logits_processor' not in model.model.__dict__
   runs.append({'backend':backend,'seconds':time.monotonic()-t,'raw_outputs':[o['raw_output'] for o in outputs]})
  checks.append({'actor':actor,'runs':runs,'raw_equal':runs[0]['raw_outputs']==runs[1]['raw_outputs'],'speedup':runs[0]['seconds']/runs[1]['seconds']})
  model.unload();model=None
 report={'scope':'Synthetic two-context native-template BF16 proposal equivalence, all three frozen Persuaders; no test scenarios','checks':checks,'passed':all(c['raw_equal'] for c in checks)}
 (root/'supervisor/batched_actor_benchmark.json').write_text(json.dumps(report,indent=2))
 print(json.dumps({'passed':report['passed'],'checks':[{'actor':c['actor'],'raw_equal':c['raw_equal'],'speedup':c['speedup'],'seconds':[x['seconds'] for x in c['runs']]} for c in checks]}),flush=True)
 if not report['passed']:raise RuntimeError('Actor output equivalence failed; keep default implementation unchanged')
finally:
 if model is not None:model.unload()
 if paused and actual()==job['argv']:os.kill(pid,signal.SIGCONT)
