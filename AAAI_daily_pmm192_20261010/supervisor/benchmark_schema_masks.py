"""BF16 throughput check using synthetic public histories, never test records."""
import json,os,signal,sys,time
from pathlib import Path
root=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010');sys.path.insert(0,str(root))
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
 from daily_models import BatchModel,BatchedSchemaProcessor
 import torch
 from transformers.generation.logits_process import PrefixConstrainedLogitsProcessor
 ids=torch.tensor([[11,12,1],[11,12,2]],dtype=torch.long)
 logits=torch.randn(2,10)
 def full_callback(b,t):return [1,3,5] if t[2:].tolist()==[1] else [2,4,6]
 def suffix_callback(b,t):return [1,3,5] if t.tolist()==[1] else [2,4,6]
 old=PrefixConstrainedLogitsProcessor(full_callback,num_beams=1)(ids,logits)
 new=BatchedSchemaProcessor([suffix_callback,suffix_callback],2,torch)(ids,logits)
 torch.testing.assert_close(old,new,rtol=0,atol=0)
 from daily_protocol import stance_prompt,goal_schema,assessment
 cfg=json.loads((root/'experiment.json').read_text())
 p={'scenario':{'background':'John suggests an optional meditation trial to Mary. Mary is unsure whether she has time. No other facts or conditions are established.','goal':'Mary agrees to try meditation','persuader':'John','persuadee':'Mary'}}
 neutral='We discussed ordinary daily scheduling, including routine work and rest. No agreement or decision about meditation was made. '
 history=[{'role':'persuader' if i%2==0 else 'persuadee','content':neutral*8} for i in range(8)]
 replies=['Yes, I agree to try meditation.','No, I will not try meditation.']*16
 prompts=[stance_prompt(p,history+[{'role':'persuadee','content':reply}]) for reply in replies]
 schemas=[goal_schema(reply) for reply in replies]
 model=BatchModel(cfg['judge'],'cuda:0',8)
 model.generate(prompts[:2],max_tokens=128,temperature=0,schema=schemas[:2])
 checks=[]
 for backend in ['hf_prefix','batched_prefix']:
  model.batch_size=8;model.schema_backend=backend;model.torch.cuda.reset_peak_memory_stats(0);t=time.monotonic()
  outputs=model.generate(prompts,max_tokens=128,temperature=0,schema=schemas)
  elapsed=time.monotonic()-t
  stances=[assessment(out['raw_output'],reply) for out,reply in zip(outputs,replies,strict=True)]
  checks.append({'backend':backend,'batch_size':8,'raw_outputs':[o['raw_output'] for o in outputs],'seconds':elapsed,'valid':len(stances),'items':len(prompts),'output_tokens':sum(o['output_tokens'] for o in outputs),'peak_allocated_mib':model.torch.cuda.max_memory_allocated(0)/1048576,'stances':stances})
 report={'scope':'Synthetic 32-item long-history BF16 judge throughput only; no test-set scores','checks':checks,'speedup_batched_over_hf':checks[0]['seconds']/checks[1]['seconds'],'same_parsed_stances':checks[0]['stances']==checks[1]['stances'],'same_raw_outputs':checks[0]['raw_outputs']==checks[1]['raw_outputs'],'mask_equivalence_checked':True}
 model.unload();model=None
 from daily_protocol import forecast_schema
 from evaluation.revision_prompts import transition_prompt
 from evaluation.revision_schema import parse_transition
 wm_checks=[]
 state=p['scenario'];short_history=history[:2]
 for method,budget in [('pmm',0),('sft',512)]:
  model=BatchModel(cfg['world_models'][method],'cuda:0',3)
  wm_prompts=[transition_prompt(state,short_history,a,budget) for a in ['We could choose a convenient time next week.','Would an optional short trial suit you?','We can wait until you have more time.']]
  model.generate(wm_prompts,max_tokens=budget+192,temperature=.7,top_p=.95,seed=20261009,schema=forecast_schema(budget))
  runs=[]
  for backend in ['hf_prefix','batched_prefix']:
   model.schema_backend=backend;t=time.monotonic()
   outputs=model.generate(wm_prompts,max_tokens=budget+192,temperature=.7,top_p=.95,seed=20261010,schema=forecast_schema(budget))
   assert all(parse_transition(o['raw_output'],budget) is not None for o in outputs)
   runs.append({'backend':backend,'seconds':time.monotonic()-t,'raw_outputs':[o['raw_output'] for o in outputs]})
  wm_checks.append({'method':method,'runs':runs,'same_raw_outputs':runs[0]['raw_outputs']==runs[1]['raw_outputs'],'speedup_batched_over_hf':runs[0]['seconds']/runs[1]['seconds'],'warmed_before_comparison':True})
  model.unload();model=None
 report['wm_checks']=wm_checks
 report['passed']=report['same_raw_outputs'] and report['same_parsed_stances'] and all(x['same_raw_outputs'] for x in wm_checks)
 (root/'supervisor/batched_mask_benchmark.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
 if not report['passed']:raise RuntimeError('Batched mask output equivalence failed; keep default backend unchanged')
finally:
 if model is not None:model.unload()
 if paused and actual()==job['argv']:os.kill(pid,signal.SIGCONT)
