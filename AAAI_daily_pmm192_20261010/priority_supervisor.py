"""Scheduling-only handoff: adopt live workers and test PMM before ablations finish."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
    config=str(Path(a.config).resolve());c=json.loads(Path(config).read_text());root=Path(c['root'])
    sys.path.insert(0,str(root))
    from daily_run import publish
    from utils.artifacts import write_json
    control=root/'supervisor';lock=(control/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads((control/'status.json').read_text());state.update(pid=os.getpid(),previous_scheduler_pid=state['pid'],
        priority='PMM training and all three PMM192 main cells before ablation generation',status='priority_training')
    own={};stop=[False]
    def halt(sig,frame):stop[0]=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    def save():state['updated']=time.time();write_json(control/'status.json',state);publish(c)
    def actual(pid):
        try:return [x.decode() for x in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if x]
        except FileNotFoundError:return []
    def ready(mode):
        d=Path(c['world_models'][mode])
        return (d/'config.json').is_file() and (d/'training_contract.json').is_file() and bool(list(d.glob('*.safetensors')))
    def finished_cell(name):
        _,actor,method=name.split('-')
        if name.startswith('generate-'):
            p=Path(c['output'])/'generation'/actor/method/'results.jsonl'
            if not p.exists():return False
            rows=[json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            return len(rows)==192 and len({r['index'] for r in rows})==192
        p=Path(c['output'])/'judges/qwen3_14b'/actor/method/'summary.json'
        return p.exists() and json.loads(p.read_text()).get('processed')==192
    def poll():
        for name,j in state['jobs'].items():
            if j['status']!='running':continue
            cmd=actual(j['pid'])
            if cmd:
                if cmd!=j['argv']:raise RuntimeError(f'PID identity changed: {name}')
                continue
            code=own[name].poll() if name in own else None
            complete=code==0 if name in own else ready(name) if name in c['world_models'] else finished_cell(name) if name.startswith(('generate-','judge-')) else name=='warm_start' and (root/'models/warm_start/config.json').exists()
            j.update(status='completed' if complete else 'failed',returncode=code,finished=time.time())
            if not complete:j['failure']='Process exited without verified terminal output' if code is None else f'Exit {code}'
    def spawn(name,argv,gpus):
        if state['jobs'].get(name,{}).get('status') in ['running','completed','failed','budget_stopped']:return
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpus,TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
        log=(control/(name+'.log')).open('a')
        proc=subprocess.Popen([c['python'],*argv],cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        log.close();own[name]=proc;state['jobs'][name]={'pid':proc.pid,'argv':[c['python'],*argv],'gpus':gpus,'status':'running','started':time.time()};save()
    def rl(mode,gpu):
        spawn(mode,['train_daily_grpo.py','--mode',mode,'--init-model',c['base_world_model'] if mode=='grpo_only' else c['world_models']['sft'],
            '--train-file',c['data']+'/rl.jsonl','--output',str(root/'training'/mode),'--merged-output',c['world_models'][mode],
            '--generations','4'],str(gpu))
    def free():
        text=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
        return {int(line.split(',')[0]):int(line.split(',')[1]) for line in text.splitlines()}
    def running(phase=None):
        return [n for n,j in state['jobs'].items() if j['status']=='running' and (phase is None or n.startswith(phase))]
    primary=[(actor,'pmm') for actor in c['actors']]
    secondary=[(actor,method) for method in ['sft','grpo_only','sft_grpo'] for actor in c['actors']]
    for n,j in state['jobs'].items():
        if j['status']=='running' and actual(j['pid'])!=j['argv']:raise RuntimeError(f'Cannot adopt {n}: identity mismatch')
    save()
    try:
        while not stop[0]:
            poll();mem=free()
            elapsed=time.time()-state['started']
            if elapsed>c['training_deadline_hours']*3600:
                for mode in ['sft','grpo_only','sft_grpo','pmm']:
                    j=state['jobs'].get(mode)
                    if j and j['status']=='running':
                        os.killpg(j['pid'],signal.SIGTERM);j.update(status='budget_stopped',failure='Training24h budget exhausted; preserve checkpoints')
            # PMM gets GPU0 immediately after the common Daily SFT is merged.
            if elapsed<=c['training_deadline_hours']*3600 and ready('sft') and not running('generate') and not running('judge') and mem[0]>=36000:
                rl('pmm',0)
            primary_done=all(state['jobs'].get(f'judge-{actor}-{method}',{}).get('status')=='completed' for actor,method in primary)
            # One generation/judging cell at a time, batching many scenarios inside it.
            if not running('generate') and not running('judge'):
                order=primary if not primary_done else secondary
                for actor,method in order:
                    gn,jn=f'generate-{actor}-{method}',f'judge-{actor}-{method}'
                    if state['jobs'].get(jn,{}).get('status')=='completed':continue
                    if not ready(method):break
                    if gn not in state['jobs'] or state['jobs'][gn]['status']=='paused':
                        if mem[0]>=60000 and mem[1]>=56000:
                            spawn(gn,['daily_generate.py','--config',config,'--actor',actor,'--method',method],'0,1')
                        break
                    if state['jobs'][gn]['status']=='completed' and (jn not in state['jobs'] or state['jobs'][jn]['status']=='paused'):
                        if mem[0]>=40000:spawn(jn,['daily_judge.py','--config',config,'--actor',actor,'--method',method],'0')
                    break
            # SFT+ordinary GRPO occupies GPU1 only when it cannot prevent imminent PMM tests.
            # A resident generation worker may need another ~10GiB KV/cache peak; keep ample reserve.
            if elapsed<=c['training_deadline_hours']*3600 and ready('sft') and state['jobs'].get('grpo_only',{}).get('status')=='completed':
                if mem[1]>=45000 and not running('generate'):
                    rl('sft_grpo',1)
            state['primary_completed']=sum(state['jobs'].get(f'judge-{a}-pmm',{}).get('status')=='completed' for a in c['actors'])
            state['failed_jobs']=[n for n,j in state['jobs'].items() if j['status'] in ['failed','budget_stopped']]
            state['status']='PMM_main_tests' if ready('pmm') and not primary_done else 'ablations' if primary_done else 'PMM_training_priority'
            save()
            if all(state['jobs'].get(f'judge-{actor}-{method}',{}).get('status')=='completed' for actor,method in primary+secondary):
                state['status']='completed';save();return
            time.sleep(10)
    finally:
        if stop[0]:
            for name,j in state['jobs'].items():
                if j['status']=='running' and actual(j['pid'])==j['argv']:
                    os.killpg(j['pid'],signal.SIGTERM);j.update(status='paused')
            state['status']='paused'
        save()

if __name__=='__main__':main()
