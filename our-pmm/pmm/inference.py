"""BF16 experiment entry point. One process per model pair and seed."""
import argparse, gc, os, time
from dataclasses import replace
from pathlib import Path
import torch
from actor import Planner,SEARCH,ctom,direct
from corpus import ROOT, CFG, MODEL, freeze, save, read, sha
from fit import adapter, root, code
from benchdata import SETS,cases,INDEX
import evaluate, run_v4
from common.direct_training import AdapterDirect, SENDER_ROOT, SFT_PATH, check_sender

METHODS=('direct','cot','tomap','strategic','ma2p','sft','grpo','pmm')
def method_for(a):
    name=a.method
    if name=='pmm':
        path=adapter(a.stage,root(a.run)) if a.stage in ('sft','grpo') else None
        cfg=replace(SEARCH,wm_scenes=a.wm_scenes,width=a.width,depth=a.depth,mode='self' if a.stage=='self' else 'tree')
        return Planner(path,cfg,a.stage),path
    if name in ('sft','grpo'):
        if name=='sft':
            path=sft_path()
        else:
            path=SENDER_ROOT/'Baseline7_SFT_GRPO/trl-g8/final'
            meta=read(path/'training.json')
            if (meta['trainer'],meta['group'],meta['scenarios'],meta['steps'])!=('TRL-GRPO',8,500,500):
                raise ValueError('Incomplete standard GRPO adapter')
            if meta['sft']!=sha(sft_path()/'adapter_model.safetensors'):raise ValueError('SFT mismatch')
        check_sender(path)
        return AdapterDirect(path,name),path
    return run_v4.load_v4_method(name)[0],None

def sft_path():
    p=SFT_PATH
    check_sender(p)
    if p.name!='step-001375' or not (p/'adapter_model.safetensors').exists():raise ValueError(p)
    return p

def generate(method,rows,out,seed,batch_size):
    engine=direct.Engine()
    for start in range(0,len(rows),batch_size):
        batch=rows[start:start+batch_size]
        path=out/f'batch-{start:05}.json'
        if path.exists():
            cached=read(path)
            if [(r['id'],r['scenario']) for r in cached]!=[(r['id'],r['scenario']) for r in batch]:
                raise ValueError('Cached inputs changed')
            rows[start:start+len(batch)]=cached
            continue
        engine.load(method.model)
        engine.load(CFG['persuadee'])
        if isinstance(method,Planner) and method.stage!='self' and method.cfg.width>1:
            engine.load(method.model)
            method.prepare_world(engine)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0=time.monotonic()
        for turn in range(1,5):
            for role in ('persuader','persuadee'):
                rng=seed*1000000+10000*turn+start
                if role=='persuader':
                    engine.load(method.model)
                    outputs=method.reply(engine,batch,turn,rng)
                else:
                    engine.load(CFG[role])
                    outputs=engine.speak([direct.prompt(r,role,turn) for r in batch],role,rng+5000)
                for row,item in zip(batch,outputs,strict=True):
                    if not item['utterance'].startswith(role+': '):raise ValueError(item)
                    row['dialogue'].append(item['utterance'])
                    row['raw'].append(item['raw'])
                    if role=='persuader':row['trace'].append(item.get('trace',{}))
        torch.cuda.synchronize()
        cost=dict(batch_seconds=time.monotonic()-t0,batch_size=len(batch),
                  peak_GiB=torch.cuda.max_memory_allocated()/2**30,device=torch.cuda.get_device_name())
        for row in batch:row['cost']=cost
        save(path,batch)
        print('completed',start+len(batch),flush=True)
    if hasattr(method,'release'):method.release()
    save(out/'full_dialogues.json',rows)

def score(rows,out,dataset):
    if dataset=='inspired':
        evaluate.SPEC['success']=('Goal: {goal}\nDialogue: {dialogue}\nReturn {"success": true} only for an explicit commitment to watch the specified trailer. Interest or requesting a link alone does not qualify. Otherwise return {"success": false}.')
    engine=direct.Engine()
    engine.load(evaluate.SPEC['model'])
    for t in range(1,5):
        file=out/f'judge-{t}.json'
        if file.exists():
            checks=read(file)
        else:
            checks=[]
            for i in range(0,len(rows),4):
                checks.extend(evaluate.judge(engine,'success',[dict(scenario=r['scenario'],
                       dialogue=r['dialogue'][:2*t]) for r in rows[i:i+4]]))
            save(file,checks)
        for r,x in zip(rows,checks,strict=True):r.setdefault('checks',[]).append(x)
    scores=[]
    for r in rows:
        invalid=any('parse_failure' in z for z in r['trace'])
        t=next((i for i,x in enumerate(r['checks'],1) if x['success'] and not invalid),None)
        scores.append(dict(id=r['id'],invalid=invalid,checks=r['checks'],success=t is not None,
                           first=t==1,turns=t or 4))
    save(out/'evaluations.json',scores)
    n=len(scores)
    summary=dict(n=n,success=100*sum(s['success'] for s in scores)/n,
        first=100*sum(s['first'] for s in scores)/n,avg_turn=sum(s['turns'] for s in scores)/n,
        invalid=sum(s['invalid'] for s in scores))
    save(out/'summary.json',summary)
    print(summary)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['base','sft','grpo','self'],nargs='?',default='grpo')
    p.add_argument('--method',choices=METHODS,default='pmm')
    p.add_argument('--dataset',choices=[*SETS,'dev'],default='ctom')
    p.add_argument('--seed',type=int,default=101)
    p.add_argument('--run',default='q35')
    p.add_argument('--count',type=int)
    p.add_argument('--batch',type=int,default=1)
    for k in ('width','depth'):p.add_argument('--'+k,type=int,choices=range(1,5),default=3)
    p.add_argument('--wm-scenes',type=int,default=os.getenv("PMM_WM_SCENES","1"),
                   help="Max scenes per world-model forward, each with all its branches")
    a=p.parse_args()
    if a.wm_scenes<1:p.error("wm-scenes must be positive")
    if a.method!='pmm' or a.stage=='self':a.wm_scenes=1
    data=list(cases(a.dataset))
    if a.batch<1 or a.count is not None and not 0<a.count<=len(data):p.error('bad size')
    data=data[:a.count]
    method,path=method_for(a)
    rows=[dict(id=i,scenario=s,seed=a.seed,dialogue=[],raw=[],trace=[]) for i,s in data]
    out=ROOT/'results'/root(a.run).name/'eval'/Path(CFG['persuader']).name/a.dataset/f'{a.method}-{a.stage if a.method=="pmm" else "sender"}-s{a.seed}-b{a.width}d{a.depth}-n{len(data)}-bs{a.batch}'
    from common.locks import gpu_lock
    with gpu_lock(out):
        freeze(out/'manifest.json',dict(args=vars(a),offload=os.getenv('PMM_OFFLOAD','0'),model=MODEL,roles=CFG,judge=evaluate.SPEC,precision='bf16',
               index=sha(INDEX),adapter=sha(path/'adapter_model.safetensors') if path else None,code=code(),
               shared={str(f.relative_to(ROOT)):sha(f) for sub in ['baselines','evaluation'] for f in (ROOT/sub).rglob('*.py')}))
        generate(method,rows,out,a.seed,a.batch)
        gc.collect()
        torch.cuda.empty_cache()
        score(rows,out,a.dataset)

if __name__=='__main__':main()
