"""Read-only experiment observer; report measured batches without partial scores."""
import json,time,os
from pathlib import Path
root=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010')
control=root/'supervisor'
def live(pid):
 try:return bool(Path(f'/proc/{pid}/cmdline').read_bytes())
 except FileNotFoundError:return False
while True:
 state=json.loads((control/'status.json').read_text());cells={}
 for name,job in state['jobs'].items():
  if not name.startswith('generate-'):continue
  _,actor,method=name.split('-');path=root/'results/generation'/actor/method/'results.jsonl'
  records=[]
  if path.exists():
   lines=path.read_bytes().split(b'\n')[:-1]
   records=[json.loads(x) for x in lines if x]
  batches=[]
  for i in range(0,len(records)-15,16):
   batch=records[i:i+16];batches.append({'through_index_count':i+16,'seconds':max(x['seconds'] for x in batch),'valid':sum(x['status']=='completed' for x in batch)})
  events={};log=control/(name+'.log')
  if log.exists():
   for line in log.read_text(errors='replace').splitlines():
    if not line.startswith('{'):continue
    try:event=json.loads(line)
    except json.JSONDecodeError:continue
    if event.get('event')!='inference_batch_done':continue
    model=event['model'];v=events.setdefault(model,{'batches':0,'prompts':0,'seconds':0.,'generated_padded_tokens':0})
    v['batches']+=1;v['prompts']+=event['prompts'];v['seconds']+=event['seconds'];v['generated_padded_tokens']+=event['generated_width']*event['prompts']
  cells[f'{actor}/{method}']={'processed':len(records),'expected':192,'live':live(job['pid']),'batches':batches,'inference_components':events}
 hpath=control/'acceleration_handoff.json';h=json.loads(hpath.read_text()) if hpath.exists() else {}
 report={'time':time.time(),'observer_pid':os.getpid(),'scheduler_live':live(state['pid']),'scheduler_status':state['status'],'cells':cells,'acceleration':h,'note':'Timing only; no formal scores before complete generation+judging192. Batch durations depend on scenarios and exclusions.'}
 target=control/'throughput.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2));tmp.replace(target)
 if not report['scheduler_live'] or state['status'] in ['completed','paused']:break
 time.sleep(30)
