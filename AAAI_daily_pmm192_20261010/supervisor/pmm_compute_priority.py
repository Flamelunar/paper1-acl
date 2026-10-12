"""Interleave existing GRPO training with PMM judging; never restart a worker."""
import fcntl,json,os,signal,time
from pathlib import Path
root=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010')
control=root/'supervisor';lock=(control/'.compute_priority_lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
stop=False;paused=None;events=[]
def halt(sig,frame):
 global stop
 stop=True
signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
def actual(pid):
 try:return [x.decode() for x in (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0') if x]
 except FileNotFoundError:return []
def resume(reason):
 global paused
 if paused is None:return
 if actual(paused['pid'])==paused['argv']:
  os.kill(paused['pid'],signal.SIGCONT)
  events.append({'time':time.time(),'signal':'SIGCONT','pid':paused['pid'],'reason':reason})
 paused=None

def save(state):
 out={'pid':os.getpid(),'time':time.time(),'status':state,'policy':'Suspend existing SFT+ordinary GRPO computation only during live PMM generation; resume during GPU0 judging; preserve VRAM and optimizer/RNG state',
  'paused_training_pid':paused['pid'] if paused else None,'events':events}
 p=control/'compute_priority.json';temp=p.with_suffix('.tmp');temp.write_text(json.dumps(out,indent=2));temp.replace(p)
try:
 while not stop:
  s=json.loads((control/'status.json').read_text())
  if not actual(s['pid']) or 'daily_priority_supervisor.py' not in ' '.join(actual(s['pid'])):
   resume('Scheduler no longer live');save('scheduler_missing_restored');break
  main=[j for n,j in s['jobs'].items() if n.startswith('generate-') and n.endswith('-pmm') and j['status']=='running' and actual(j['pid'])==j['argv']]
  train=s['jobs'].get('sft_grpo')
  if train is None or train['status']!='running' or actual(train['pid'])!=train['argv']:
   resume('Training terminal or missing');save('training_terminal');break
  metrics=root/'training/sft_grpo/trainer_metrics.json'
  if metrics.exists():
   m=json.loads(metrics.read_text())
   if m.get('global_step')==256 and m.get('epoch',0)>=1 and m.get('unique_prompts_generated')==512 and m.get('sampled_completions')==2048:
    resume('One full GRPO epoch finished; allow CPU weight merging to continue')
    save('gradient_training_complete_merge_allowed');break
  steps_path=root/'training/sft_grpo/steps.jsonl'
  if steps_path.exists():
   last=json.loads(steps_path.read_text().splitlines()[-1])
   if last.get('step',0)>=254 and last.get('total')==256:
    import subprocess
    free=int(subprocess.check_output(['nvidia-smi','--id=1','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    if free>=12000:
     resume('Finish final two verified GRPO steps with >=12GiB reserve, then release training VRAM')
     save('final_two_steps_allowed');break
  if main:
   if paused is None:
    os.kill(train['pid'],signal.SIGSTOP);paused={'pid':train['pid'],'argv':train['argv']}
    events.append({'time':time.time(),'signal':'SIGSTOP','pid':train['pid'],'reason':'PMM generation takes compute priority','generation_pids':[j['pid'] for j in main]})
  else:
   resume('PMM generation inactive; overlap training with GPU0 judging')
  save('running')
  if s.get('primary_completed',0)==3:
   resume('All PMM main cells complete');save('complete');break
  time.sleep(2)
finally:
 resume('Guard exit restores existing training');save('exited_restored')
