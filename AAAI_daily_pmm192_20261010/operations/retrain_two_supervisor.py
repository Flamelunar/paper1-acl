"""Run two epoch-wise PMM curricula on GPUs0/1, then resume old experiments."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.artifacts import write_json

def main():
    config=json.loads((ROOT/'experiment.json').read_text())
    control=ROOT/'supervisor/retrain_two';control.mkdir(exist_ok=True)
    lock=(control/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={'pid':os.getpid(),'status':'waiting_for_memory','started':time.time(),'jobs':{}}
    stop=[False];children={}
    def halt(sig,frame):stop[0]=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    def save():state['updated']=time.time();write_json(control/'status.json',state)
    def actual(pid):
        p=Path(f'/proc/{pid}/cmdline')
        return [v.decode() for v in p.read_bytes().split(b'\0') if v] if p.exists() else []
    def verify(name):
        p=ROOT/'training'/name;m=ROOT/'models'/name
        contract=json.loads((p/'training_contract.json').read_text())
        metrics=json.loads((p/'trainer_metrics.json').read_text())
        assert contract['epochs']==3 and contract['scenarios']==1000 and contract['rows']==2000
        assert contract['precision']=='bf16' and metrics['epoch']==3 and metrics['global_step']==3000
        assert metrics['unique_prompts_generated']==2000 and metrics['sampled_completions']==24000
        for i in range(3):
            e=metrics['epoch_coverage'][str(i)]
            assert e['unique_prompts']==2000 and e['sampled_completions']==8000 and set(e['counts'].values())=={4}
        assert json.loads((m/'training_contract.json').read_text())==contract
        assert (m/'config.json').exists() and len(list(m.glob('*.safetensors')))>0
        return {'passed':True,'global_step':3000,'epochs':3,'completions':24000,'merged_model':str(m)}
    specifications=[('pmm_epoch3_zero',0,[512,256,0]),('pmm_epoch3_128',1,[512,256,128])]
    save()
    try:
        while not stop[0]:
            for name,proc in list(children.items()):
                code=proc.poll()
                if code is None:continue
                del children[name];j=state['jobs'][name];j.update(returncode=code,finished=time.time())
                if code==0:
                    try:j.update(status='completed',verification=verify(name))
                    except Exception as exc:j.update(status='failed_verification',error=repr(exc))
                else:j.update(status='failed',error=f'Exit {code}; checkpoints retained')
            free={int(l.split(',')[0]):int(l.split(',')[1]) for l in subprocess.check_output(
                ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()}
            for name,gpu,budgets in specifications:
                if name in state['jobs'] or free[gpu]<45000:continue
                output=ROOT/'training'/name
                if output.exists() and any(output.iterdir()):raise FileExistsError(output)
                argv=[config['python'],'train_daily_grpo.py','--mode','pmm','--init-model',config['world_models']['sft'],
                    '--train-file',str(ROOT/'data/rl1000/rl.jsonl'),'--output',str(output),
                    '--merged-output',str(ROOT/'models'/name),'--epochs','3','--expected-scenarios','1000',
                    '--curriculum','per_epoch','--analysis-budgets',*[str(b) for b in budgets],
                    '--generations','4','--save-steps','128','--seed',str(config['seed'])]
                env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
                with (control/(name+'.log')).open('a') as log:
                    proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                children[name]=proc;state['jobs'][name]={'pid':proc.pid,'argv':argv,'physical_gpu':gpu,
                    'status':'running','started':time.time(),'analysis_budgets':budgets}
            state['status']='training' if children else 'waiting_for_memory'
            state['gpu_free_mib']=free;save()
            if len(state['jobs'])==2 and not children:
                if all(j['status']=='completed' for j in state['jobs'].values()):
                    # Re-launch only the paused original queue, preserving its committed prefix.
                    old=json.loads((ROOT/'supervisor/status.json').read_text())
                    if actual(old['pid']):raise RuntimeError('Original scheduler unexpectedly live')
                    with (ROOT/'supervisor/priority_launcher.log').open('a') as log:
                        proc=subprocess.Popen([config['python'],str(ROOT/'priority_supervisor.py'),'--config',str(ROOT/'experiment.json')],
                            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    state.update(status='completed',resumed_original_scheduler_pid=proc.pid)
                else:state['status']='failed_check_logs'
                save();return
            time.sleep(10)
    finally:
        if stop[0]:
            for name,proc in children.items():
                if proc.poll() is None and actual(proc.pid)==state['jobs'][name]['argv']:
                    os.killpg(proc.pid,signal.SIGTERM);state['jobs'][name]['status']='paused'
            state['status']='paused'
        save()

if __name__=='__main__':main()
