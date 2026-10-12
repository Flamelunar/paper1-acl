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
 from daily_models import BatchModel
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
 for size in [8,16]:
  model.batch_size=size;model.torch.cuda.reset_peak_memory_stats(0);t=time.monotonic()
  outputs=model.generate(prompts,max_tokens=128,temperature=0,schema=schemas)
  elapsed=time.monotonic()-t
  stances=[assessment(out['raw_output'],reply) for out,reply in zip(outputs,replies,strict=True)]
  checks.append({'batch_size':size,'seconds':elapsed,'valid':len(stances),'items':len(prompts),'output_tokens':sum(o['output_tokens'] for o in outputs),'peak_allocated_mib':model.torch.cuda.max_memory_allocated(0)/1048576,'stances':stances})
 report={'scope':'Synthetic 32-item long-history BF16 judge throughput only; no test-set scores','checks':checks,'speedup_16_over_8':checks[0]['seconds']/checks[1]['seconds'],'same_parsed_stances':checks[0]['stances']==checks[1]['stances']}
 (root/'supervisor/batch16_benchmark.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
finally:
 if model is not None:model.unload()
 if paused and actual()==job['argv']:os.kill(pid,signal.SIGCONT)
