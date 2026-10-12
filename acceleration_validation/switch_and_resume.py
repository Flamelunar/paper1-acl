import json,os,signal,subprocess,time,sys,shutil,hashlib
from pathlib import Path
from urllib.request import build_opener,ProxyHandler
root=Path('/app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata')
base=Path('/app/hzj/liujianjian/ljj-1-paper/acceleration_validation')
local=Path('/tmp/aaai_acceleration_20261007')
result=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_single_step_priority_v11_20261007_eval169')
config=root/'configs/main_experiment_single_step_priority_v11_20261007_eval169.json';cfg=json.loads(config.read_text())
py=cfg['python'];opener=build_opener(ProxyHandler({}))
bench={n:json.loads((base/(n+'_benchmark.json')).read_text()) for n in ['baseline','baseline_repeat','accelerated','hybrid','stable']}
h=bench['hybrid']
assert h['precision']=='bf16' and all(r['valid'] for r in h['records'])
assert h['mean_seconds']<min(bench[n]['mean_seconds'] for n in ['baseline','baseline_repeat'])
report={'benchmarks':{n:{k:v for k,v in b.items() if k!='package_path'} for n,b in bench.items()},
 'selected_backend':'qwen35_fla_decode_conv_native_prefill_v1','reason':'Lower measured generation time, all eight schemas valid, short warmup; native prefill avoids prompt-length-dependent autotuning',
 'relative_latency_reduction':[1-h['mean_seconds']/bench[n]['mean_seconds'] for n in ['baseline','baseline_repeat']],
 'scope':'Qwen3.5 fixed-model calls only; not whole-dialogue speedup','time':time.time()}
(base/'benchmark_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
# Keep a durable wheel bundle; execution/cache lives on local disk.
for p in (local/'local_wheels').glob('*.whl'):shutil.copy2(p,base/p.name)
with opener.open('http://127.0.0.1:18389/health',timeout=10) as response:old_health=json.load(response)
old_pid=2300626
args=[s.decode() for s in Path(f'/proc/{old_pid}/cmdline').read_bytes().split(b'\0') if s]
assert 'scripts/shared_fixed_service.py' in args and args[args.index('--port')+1]=='18389',args
workers=old_health['worker_pids']
for pid in workers:
 status=Path(f'/proc/{pid}/status').read_text();ppid=int(next(l.split()[1] for l in status.splitlines() if l.startswith('PPid:')))
 assert ppid==old_pid
previous_ids={}
for p in result.glob('generation/*/*/repeat-0/results.jsonl'):
 previous_ids[str(p.relative_to(result))]=[json.loads(l)['id'] for l in p.read_text().splitlines()]
audit={'old_service_pid':old_pid,'old_service_argv':args,'old_worker_pids':workers,'previous_completed_or_excluded_ids':previous_ids,
 'benchmark_report':str(base/'benchmark_comparison.json'),'backend':report['selected_backend'],'versions':{'flash-linear-attention':'0.3.2','fla-core':'0.3.2','causal-conv1d':'1.5.2','torch':'2.6.0+cu118'},
 'implementation_sha256':hashlib.sha256((base/'serve_accelerated.py').read_bytes()).hexdigest(),'precision':'bf16',
 'weights_prompts_and_decoding':'unchanged','note':'Kernel arithmetic can change individual sampled outputs; each subsequent request records its kernel backend.', 'time':time.time()}
(result/'runtime_acceleration_amendment.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
# Stop only this paper's shared service and its verified workers.
os.kill(old_pid,signal.SIGTERM)
for pid in workers:os.kill(pid,signal.SIGTERM)
for _ in range(100):
 if all(not Path(f'/proc/{pid}/cmdline').exists() or not Path(f'/proc/{pid}/cmdline').read_bytes() for pid in workers):break
 time.sleep(.1)
else:raise RuntimeError('Old workers failed to exit')
print('Old service stopped; starting accelerated service',flush=True)
env={**os.environ,'CUDA_VISIBLE_DEVICES':'0,1','PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1',
 'PYTHONPATH':str(local/'packages'),'TRITON_CACHE_DIR':str(local/'cache'),'TMPDIR':str(local/'tmp')}
with (base/'accelerated_service.log').open('a') as log:
 child=subprocess.Popen([py,'-u',str(base/'serve_accelerated.py'),'--config',str(config),'--port','18389'],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
audit['new_service_pid']=child.pid
(result/'runtime_acceleration_amendment.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
health=None
for _ in range(90):
 if child.poll() is not None:break
 try:
  with opener.open('http://127.0.0.1:18389/health',timeout=2) as response:health=json.load(response)
  if health.get('status')=='ready':break
 except (OSError,TimeoutError):pass
 time.sleep(2)
if not health or health.get('status')!='ready' or child.poll() is not None:
 child.terminate()
 print('Accelerated service startup failed; restoring original service',flush=True)
 with (base/'rollback_service.log').open('a') as log:
  fallback=subprocess.Popen(args,cwd=root,env={**os.environ,'CUDA_VISIBLE_DEVICES':'0,1'},stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 raise RuntimeError(f'Acceleration startup failed; original service restarted as PID {fallback.pid}')
assert health['precision']=='bf16'
audit.update(new_worker_pids=health['worker_pids'],ready_at=time.time())
(result/'runtime_acceleration_amendment.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
print('Accelerated service ready',child.pid,health['worker_pids'],flush=True)
# Smoke-test the two frozen Qwen3.5 models plus unchanged Qwen3 judge.
sys.path.insert(0,str(root))
from evaluation.shared_local import SharedLocalRunner
from evaluation.revision_schema import single_text
from evaluation.matched_protocol169 import goal_prompt,parse_goal
record=None
for p in result.glob('generation/*/*/repeat-0/results.jsonl'):
 records=[json.loads(l) for l in p.read_text().splitlines()]
 record=next((r for r in records if r['status']=='completed'),None)
 if record:break
assert record
for role in ['persuader','persuadee']:
 request=next(q for q in record['requests'] if q['role']==role and q.get('structural_valid'))
 runner=SharedLocalRunner(cfg['roles'][role]['path'],'http://127.0.0.1:18389','bf16',4096)
 text,tokens=runner.generate(request['prompt'],max_new_tokens=request['max_new_tokens'],temperature=0,top_p=1,seed=123)
 assert single_text(text,role+'_utterance',allow_plain=role=='persuadee') is not None,(role,text)
 assert runner.last_usage['kernel_backend']==report['selected_backend']
 print('SMOKE',role,'valid',tokens,'tokens',flush=True)
judge=SharedLocalRunner(cfg['roles']['online_judge']['path'],'http://127.0.0.1:18389','bf16',4096)
turns=record['dialogue'][:2]
text,_=judge.generate(goal_prompt(record['item'],turns),max_new_tokens=256,temperature=0,seed=123)
assert parse_goal(text,turns,record['item']) is not None,text
print('SMOKE judge valid',flush=True)
control=result/'supervisor';processes={}
# Gen/WM processes remain in the original environment; only shared Qwen3.5 workers use the overlay.
resume_env={**os.environ,'CUDA_VISIBLE_DEVICES':'0,1','AAAI_PARSE_RETRY_LIMIT':'0','PYTHONUNBUFFERED':'1'}
for name,script in [('generation','scripts/parallel_shared_supervisor.py'),('judges','scripts/follow_priority_judges.py')]:
 with (control/(name+'_launcher.log')).open('a') as log:
  job=subprocess.Popen([py,'-u',script,'--config',str(config),'--poll-seconds','10'],cwd=root,env=resume_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  processes[name]=job.pid
(control/'launchers.json').write_text(json.dumps({'pids':processes,'config':str(config),'started_at':time.time(),'runtime_amendment':str(result/'runtime_acceleration_amendment.json')},indent=2)+'\n')
audit.update(smoke_tests_passed=True,resumed_processes=processes,resumed_at=time.time())
(result/'runtime_acceleration_amendment.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
print('RESUMED',processes,flush=True)
