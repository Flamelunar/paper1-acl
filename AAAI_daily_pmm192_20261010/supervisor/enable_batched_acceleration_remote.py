import json,os,signal,time,subprocess
from pathlib import Path
r=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010');sp=r/'supervisor/status.json'
def argv(pid):
 try:return [x.decode() for x in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if x]
 except FileNotFoundError:return []
s=json.loads(sp.read_text());name='generate-qwen25-pmm';j=s['jobs'][name]
path=r/'results/generation/qwen25/pmm/results.jsonl'
def rows():return [json.loads(x) for x in path.read_text().splitlines() if x]
initial=len(rows());deadline=time.time()+1800
(r/'supervisor/acceleration_handoff.json').write_text(json.dumps({'status':'waiting_chunk_boundary','initial_count':initial,'pid':os.getpid()}))
initial_size=path.stat().st_size
while True:
 if path.stat().st_size!=initial_size:
  try:
   current=rows()
   if len(current)>initial and len(current)%16==0:break
  except json.JSONDecodeError:pass
 if argv(j['pid'])!=j['argv']:raise RuntimeError('Generation exited before boundary')
 if time.time()>deadline:raise RuntimeError('Boundary wait exceeded30min')
 time.sleep(1)
# Stop only at a committed chunk boundary. Any newly-started uncommitted compute is replayed.
s=json.loads(sp.read_text());j=s['jobs'][name];guard=json.loads((r/'supervisor/compute_priority.json').read_text())
if argv(j['pid'])!=j['argv'] or 'daily_priority_supervisor.py' not in ' '.join(argv(s['pid'])):raise RuntimeError('Identity mismatch')
if 'pmm_compute_priority.py' not in ' '.join(argv(guard['pid'])):raise RuntimeError('Guard identity mismatch')
os.kill(guard['pid'],signal.SIGSTOP)
os.kill(s['pid'],signal.SIGSTOP)
os.kill(j['pid'],signal.SIGSTOP)
records=rows()
if len(records)%16:raise RuntimeError('Not complete chunk boundary')
for f in ['batched_mask_benchmark.json','batched_actor_benchmark.json']:
 if not json.loads((r/'supervisor'/f).read_text())['passed']:raise RuntimeError('Benchmark not passed')
os.kill(s['pid'],signal.SIGKILL);os.killpg(j['pid'],signal.SIGCONT);os.killpg(j['pid'],signal.SIGTERM)
for _ in range(200):
 if not argv(j['pid']):break
 time.sleep(.1)
else:raise RuntimeError('Old worker still live')
del s['jobs'][name];sp.write_text(json.dumps(s,indent=2))
log=(r/'supervisor/priority_launcher.log').open('a')
x=subprocess.Popen(['/app/hzj/anaconda3/envs/ljj/bin/python','/app/hzj/liujianjian/ljj-1-paper/acceleration_validation/daily_priority_supervisor.py','--config',str(r/'experiment.json')],cwd=r,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(300):
 state=json.loads(sp.read_text())
 if state['pid']==x.pid:break
 if x.poll() is not None:raise RuntimeError('Replacement controller exited')
 time.sleep(.1)
else:raise RuntimeError('Controller state not updated')
os.kill(guard['pid'],signal.SIGCONT)
(r/'supervisor/acceleration_handoff.json').write_text(json.dumps({'status':'activated','time':time.time(),'preserved_records':len(records),'old_worker':j['pid'],'new_controller':x.pid,'guard':guard['pid'],'seed_resume':'absolute dataset offset','backend':'batched_prefix actor+WM; original scorer+persuadee; BF16 unchanged'},indent=2))
