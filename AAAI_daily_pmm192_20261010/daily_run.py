"""Durable local supervisor: two concurrent training lanes, then batched192 generation/evaluation."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from utils.artifacts import write_json

def publish(c):
    output=Path(c['output']);rows=[];lines=['DailyPersuasion fresh192 — Qwen2.5 world model','',
        '| Persuader | World model variant | Generated /192 | Evaluated /192 | Valid | Success ↑ % | Win@1 ↑ % | Win-Full ↑ % | Successful turns ↓ | Mean turns (fail=5) ↓ | Persuader tokens ↓ |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for actor in c['actors']:
        for method in ['sft','grpo_only','sft_grpo','pmm']:
            gp=output/'generation'/actor/method/'results.jsonl';jp=output/'judges/qwen3_14b'/actor/method/'summary.json'
            count=sum(bool(l.strip()) for l in gp.open()) if gp.exists() else 0
            s=json.loads(jp.read_text()) if jp.exists() else {}
            complete=count==192 and s.get('processed')==192
            def val(k):
                x=s.get(k) if complete else None
                return '—' if x is None else f'{x:.2f}'
            row={'actor':actor,'method':method,'generated':count,'evaluation':s,'complete':complete};rows.append(row)
            lines.append('| '+' | '.join([actor,method,str(count),str(s.get('processed',0)),str(s.get('valid',0)),
                *[val(k) for k in ['success_percent','win1_percent','win_full_percent','successful_mean_turns','mean_turns_failures5','persuader_tokens']]])+' |')
    lines+=['','Only fully processed192 cells receive scores. Parse failures excluded, valid denominators reported. Same B=3,K=1,D=1 planning for all variants.',
        'SFT and SFT-initialized RL reuse the same paper2 Qwen warm start plus Daily reply adaptation; GRPO-only starts from untouched base.',
        'Ordinary controls use JSON-format reward+KL only; PMM uses truthful observed-reply consistency and progressive analysis compression.',
        'GPT-6-Luna is not evaluated in this run.']
    output.mkdir(parents=True,exist_ok=True);(output/'main_table.md').write_text('\n'.join(lines)+'\n');write_json(output/'main_table.json',rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args()
    config=str(Path(a.config).resolve());c=json.loads(Path(config).read_text());root=Path(c['root']);control=root/'supervisor';control.mkdir(exist_ok=True)
    lock=(control/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={'status':'starting','pid':os.getpid(),'started':time.time(),'jobs':{},'config':config};active={};stop=[False]
    def halt(sig,frame):stop[0]=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    def save():state['updated']=time.time();write_json(control/'status.json',state);publish(c)
    def spawn(name,argv,gpus):
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=gpus;env['TOKENIZERS_PARALLELISM']='false';env['PYTHONUNBUFFERED']='1'
        log=(control/(name+'.log')).open('a')
        proc=subprocess.Popen([c['python'],*argv],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        log.close();active[name]=proc;state['jobs'][name]={'pid':proc.pid,'argv':[c['python'],*argv],'gpus':gpus,'status':'running','started':time.time()};save()
    def poll():
        for name,proc in list(active.items()):
            code=proc.poll()
            if code is not None:
                del active[name];state['jobs'][name].update(status='completed' if code==0 else 'failed',returncode=code,finished=time.time())
                if code!=0:raise RuntimeError(f'{name} exited {code}; inspect its log')
    def wait(names):
        while any(n in active for n in names):
            if stop[0]:raise InterruptedError('User paused supervisor')
            if state['status']!='generating_and_judging' and time.time()-state['started']>c['training_deadline_hours']*3600:
                raise TimeoutError('24-hour training budget reached; saved checkpoints preserved, incomplete runs not reported as trained')
            poll();save();time.sleep(10)
    def rl(mode,gpu):
        init=c['base_world_model'] if mode=='grpo_only' else c['world_models']['sft']
        spawn(mode,['train_daily_grpo.py','--mode',mode,'--init-model',init,'--train-file',c['data']+'/rl.jsonl',
            '--output',str(root/'training'/mode),'--merged-output',c['world_models'][mode],'--generations','4'],gpu)
    try:
        rl('grpo_only','1')
        if not (root/'models/warm_start/config.json').exists():
            spawn('warm_start',['prepare_warm_start.py','--config',config],'0');wait(['warm_start'])
        if not Path(c['world_models']['sft']).exists():
            spawn('sft',['train_sft.py','--model',str(root/'models/warm_start'),'--task','structured_wm',
                '--train-file',c['data']+'/sft.jsonl','--output-dir',str(root/'training/sft'),
                '--merged-output',c['world_models']['sft'],'--max-length','4096','--epochs','1','--batch-size','2',
                '--grad-accum','8','--learning-rate','5e-5','--lora-rank','16','--lora-alpha','32',
                '--lora-dropout','0','--precision','bf16','--save-steps','64','--seed',str(c['seed'])],'0');wait(['sft'])
        rl('pmm','0');wait(['grpo_only']);rl('sft_grpo','1');state['status']='training';save();wait(['pmm','sft_grpo'])
        state['status']='generating_and_judging';save()
        # Prioritize the three PMM main experiments, followed by all requested ablations.
        for method in ['pmm','sft','grpo_only','sft_grpo']:
            for actor in c['actors']:
                name=f'generate-{actor}-{method}';spawn(name,['daily_generate.py','--config',config,'--actor',actor,'--method',method],'0,1');wait([name])
                name=f'judge-{actor}-{method}';spawn(name,['daily_judge.py','--config',config,'--actor',actor,'--method',method],'0');wait([name])
        state['status']='completed';save()
    except (Exception,KeyboardInterrupt) as e:
        state.update(status='paused' if stop[0] else 'failed',error=str(e));save()
        # Stop only exact child process groups created by this supervisor.
        for proc in active.values():
            if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
        if not stop[0]:raise
    finally:save()

if __name__=='__main__':main()
