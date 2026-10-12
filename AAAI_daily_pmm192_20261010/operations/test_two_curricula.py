"""Run six isolated A/B cells after the existing queue releases GPUs0/1."""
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
    control=ROOT/'supervisor/test_two';control.mkdir(parents=True,exist_ok=True)
    lock=(control/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={'pid':os.getpid(),'status':'waiting_for_existing_queue','cells':{}}
    child=None
    def save():
        state['updated']=time.time();write_json(control/'status.json',state)
    def halt(sig,frame):
        if child is not None and child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
        state['status']='paused';save();raise SystemExit(0)
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    save()
    while True:
        training=json.loads((ROOT/'supervisor/retrain_two/status.json').read_text())
        original=json.loads((ROOT/'supervisor/status.json').read_text())
        if training['status']=='completed' and original['status']=='completed':
            if not Path(f"/proc/{original['pid']}/cmdline").exists():break
        time.sleep(30)
    try:
        for name in ['pmm_epoch3_zero','pmm_epoch3_128']:
            job=training['jobs'][name]
            if job['status']!='completed' or not job['verification']['passed']:raise RuntimeError('Training verification missing')
            config=ROOT/'configs'/f'{name}.json';cfg=json.loads(config.read_text())
            from safetensors import safe_open
            files=list(Path(cfg['world_models']['pmm']).glob('*.safetensors'))
            if not files:raise RuntimeError('No merged tensors')
            for path in files:
                with safe_open(path,framework='pt',device='cpu') as f:
                    for key in f.keys():
                        if f.get_slice(key).get_dtype()!='BF16':raise RuntimeError(f'Non-BF16 tensor: {key}')
            for actor in cfg['actors']:
                cell=f'{name}-{actor}';state['cells'][cell]={}
                for phase,script,gpus in [('generate','daily_generate.py','0,1'),('judge','daily_judge.py','0')]:
                    state.update(status='running',current_cell=cell,current_phase=phase)
                    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=gpus,TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
                    argv=[cfg['python'],script,'--config',str(config),'--actor',actor,'--method','pmm']
                    with (control/f'{cell}-{phase}.log').open('a') as log:
                        child=subprocess.Popen(argv,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    state['worker_pid']=child.pid;save()
                    code=child.wait();child=None
                    if code:raise RuntimeError(f'{cell} {phase} exit {code}')
                    state['cells'][cell][phase]='completed';save()
                summary=json.loads((Path(cfg['output'])/'judges/qwen3_14b'/actor/'pmm/summary.json').read_text())
                if summary['processed']!=192 or not summary['complete']:raise RuntimeError('Incomplete evaluation')
                state['cells'][cell]['summary']=summary;save()
        state['status']='completed';save()
    except Exception as exc:
        state.update(status='failed',error=repr(exc));save();raise

if __name__=='__main__':main()
