"""Published adapters are read only. New training always uses a separate experiment."""
import argparse
import os
from pathlib import Path
import random
import re
import torch
from transformers import AutoTokenizer

from corpus import HERE, MODEL, RUNS, freeze, read, save, sha
from data import check, datasets, grpo_schedule, DIGESTS, SEED, LR_HORIZON
from policy import GROUP, grpo_step
from supervision import sft_step
from retain_checkpoints import prune
from train import load, update, checkpoint, lr_at, finished, summarize

STAGES={'sft':'sft','grpo':'sft+grpo'}
FINAL={'sft':1375,'grpo':1000}
def code():
    from Baseline1_Direct import direct
    return {**{p.name:sha(p) for p in sorted(HERE.glob('*.py'))}, 'direct.py':sha(direct.BASE/'direct.py')}


def root(name):
    if name is None:
        return RUNS/'q35'
    check(re.fullmatch(r'[A-Za-z0-9_-]+',name),'bad experiment name')
    dest=RUNS/name
    check(dest.resolve()==dest,'unexpected experiment symlink')
    return dest


def adapter(stage,base=RUNS):
    directory=base/STAGES[stage]
    path=finished(base,STAGES[stage])
    check(path.name==f'step-{FINAL[stage]:06d}' and sha(path/'adapter_model.safetensors')==
          read(directory/'complete.json')['sha256'],'wrong adapter')
    cfg=read(directory/'config.json')
    fp=base/'logs'/('plan.json' if stage=='sft' else 'grpo_plan.json')
    plan=read(fp)
    check(cfg['plan']==sha(fp) and cfg['stage']==stage and cfg['steps']==FINAL[stage],'wrong plan')
    backbone=read(path/'adapter_config.json')['base_model_name_or_path']
    # A published adapter records its portable ID. Native runs retain the absolute path.
    portable=(backbone==plan['model']=='Qwen/Qwen3.5-9B' and Path(MODEL).name=='Qwen3.5-9B')
    check(backbone==MODEL or portable,'wrong backbone')
    if stage=='sft':
        check(plan['files']['sft']==DIGESTS['sft'] and plan['sft_epochs']==1 and
              plan['sft_precision']=='bf16' and plan['sft_batch']==8,'wrong SFT')
    else:
        parent=adapter('sft',root(plan.get('sft_run')) if plan.get('sft_run') else base)
        check(plan['reference']==cfg['reference']==sha(parent/'adapter_model.safetensors') and
              plan['reference_config']==sha(parent/'adapter_config.json') and
              plan['group']==8 and plan['budgets']==[[64,1000]] and plan['precision']=='bf16'
              and all(plan[k]==v for k,v in DIGESTS.items()),'wrong GRPO source or configuration')
    return path


def schedule(stage):
    s,g,bias=datasets()
    if stage=='sft':
        random.Random(SEED).shuffle(s)
        return [s[i:i+8] for i in range(0,len(s),8)],bias
    return grpo_schedule(g),bias


def fit(stage,name,until,variant='full',sft_run=None):
    check(stage=='grpo' or (variant=='full' and not sft_run),'GRPO options only')
    check(variant=='full' or (sft_run and name!=sft_run),'use an independent ablation directory')
    base=root(name)
    check(base!=RUNS,'choose --run to protect published weights')
    out=base/STAGES[stage]
    check(out.resolve()==out,'unexpected output path')
    jobs,bias=schedule(stage)
    length=len(jobs)
    stop=length if until is None else until
    check(1<=stop<=length==FINAL[stage],'invalid step')
    plan=dict(stage=stage,model=MODEL,seed=SEED,steps=length,code=code(),train_offsets=bias)
    initial=None
    if stage=='sft' and os.getenv('PMM_CH1_REPLAY')=='1':
        plan['gradient_checkpointing']=False
    if stage=='sft':
        plan.update(sft_epochs=1,sft_precision='bf16',sft_batch=8,lr=5e-5,lr_horizon=length,files=DIGESTS)
    else:
        initial=adapter('sft',root(sft_run) if sft_run else base)
        plan.update(variant=variant,sft_run=sft_run)
        plan.update(**DIGESTS,precision='bf16',group=GROUP,budgets=[[64,1000]],lr=5e-6,
                    lr_horizon=LR_HORIZON,reference=sha(initial/'adapter_model.safetensors'),
                    reference_config=sha(initial/'adapter_config.json'),source=str(initial))
    fp=base/'logs'/('plan.json' if stage=='sft' else 'grpo_plan.json')
    freeze(fp,plan)
    freeze(out/'config.json',dict(stage=stage,steps=length,plan=sha(fp),reference=plan.get('reference')))
    if (out/'complete.json').is_file():
        return print(adapter(stage,base))
    last=max(out.glob('step-*'),default=None)
    start=int(last.name.split('-')[1]) if last else 0
    check(0<=start<=length,'unexpected step')
    updates=0
    if last:
        state=torch.load(last/'optimizer.pt',weights_only=True,map_location='cpu')
        check(state['step']==start,'optimizer step')
        updates=state['updates']
    if start<stop:
        tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,padding_side='left')
        torch.manual_seed(SEED)
        model=load(stage,last,initial)
        if stage=='sft' and os.getenv('PMM_CH1_REPLAY')=='1':
            model.gradient_checkpointing_disable()
        from Baseline1_Direct.direct import configure_stops
        configure_stops(model,tok)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=plan['lr'],weight_decay=0)
        if last:
            opt.load_state_dict(state['optimizer'])
            del state
        for step in range(start+1,stop+1):
            torch.manual_seed(101000+step)
            for group in opt.param_groups:
                group['lr']=lr_at(plan['lr'],step,plan['lr_horizon'])
            job=jobs[step-1]
            if stage=='sft':
                opt.zero_grad(set_to_none=True)
                info=sft_step(model,tok,job,bias)
                info['epoch']=1
                update(model,opt)
            else:
                info=grpo_step(model,tok,job[0],job[1],opt,bias,variant)
            updates+=info['updates']
            info.update(lr=opt.param_groups[0]['lr'],global_step=step,
                        peak_GiB=round(torch.cuda.max_memory_allocated()/2**30,3))
            save(out/'metrics'/f'{step:06}.json',info)
            print(stage,step,length,updates,flush=True)
            if step in (1,stop) or step%50==0:
                checkpoint(out,step,model,opt,updates)
                prune(out)
    if max(start,stop)<length:
        return
    if stage=='grpo':
        summarize(out,length,length)
    final=out/f'step-{length:06}'
    freeze(out/'complete.json',dict(adapter=final.name,updates=updates,sha256=sha(final/'adapter_model.safetensors')))
    print(adapter(stage,base))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=STAGES)
    parser.add_argument('--run',required=True)
    parser.add_argument('--until',type=int)
    parser.add_argument('--variant',choices=['full','no-analysis','no-anchor'],default='full')
    parser.add_argument('--sft-run')
    args=parser.parse_args()
    from common.locks import gpu_lock
    with gpu_lock(root(args.run)/STAGES[args.stage]):
        fit(args.stage,args.run,args.until,args.variant,args.sft_run)
