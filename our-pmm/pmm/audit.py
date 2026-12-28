"""Offline validation using only records, tokenizer and stored model files."""
from dataclasses import asdict
from statistics import mean
from collections import Counter
from math import isclose
import json
import torch
from transformers import AutoTokenizer
from safetensors import safe_open
from actor import SEARCH
from planning import choose
from fit import adapter, STAGES
from corpus import MODEL, RUNS, records, read, sha, PROJECT
from data import check, datasets, grpo_schedule, SEED, normalize, SFT, GRPO, read_rows
from policy import request, parse_sample
from supervision import encode, views, sft_instruction
from transition import EVIDENCE, PROMPT_ID, instruction
from train import lr_at


def main():
    s,g,bias=datasets()
    print('SFT',len(s),'GRPO',len(g),'turns',dict(Counter(x['original_turn'] for x in g)))
    test=[r['scenario'] for r in records('Eval')[:200]]
    bg={' '.join(x['background'].lower().split()) for x in test}
    check(all(normalize(x) not in bg for f in (SFT,GRPO) for x in read_rows(f)),'Eval overlap')
    if not (RUNS/'logs/plan.json').exists():
        from collections import Counter as Counts
        totals=Counts(kind for r in s for kind,*_ in views(None,r))
        check(sum(totals.values())==20000 and len(grpo_schedule(g))==1000,'training schedule')
        print('Training data PASS',totals)
        return
    plan=read(RUNS/'logs/grpo_plan.json')
    check(bias==plan['train_offsets']==read(RUNS/'logs/plan.json')['train_offsets'],'offset mismatch')
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,padding_side='left')
    counts=Counter()
    for row in s:
        for kind,x,b,w in views(tok,row):
            if counts[kind]<3:
                encode(tok,x,b)
            counts[kind]+=1
    check(counts==dict(direct=11000,static=3000,history=3000,simulation=1500,local=1500),'SFT views')
    print('SFT views',counts)
    for i,(x,b) in enumerate(grpo_schedule(g),1):
        m=read(RUNS/'sft+grpo/metrics'/f'{i:06}.json')
        check(m['key']==x['key'] and b==m['budget']==64 and len(m['components'])==8 and
              m['lr']==lr_at(5e-6,i,3000) and m['reference_state']==x['state'],'GRPO schedule')
        check(request(x,b)==instruction(x,b),'rollout prompt')
        if i<20:
            encode(tok,x,0,instruction)
            text=('Previous: 1\nConcern: cost' if x['history'] else 'Belief: costly\nDesire: save money')
            check(parse_sample(tok,x,text+'\nState: 1\nReply: Too expensive.',64,True)['valid'],'parser')
    ids=[f'ctom-{i:04d}' for i in range(1,201)]
    for stage,sub in STAGES.items():
        final=adapter(stage)
        steps=sorted((RUNS/sub).glob('step-*'))
        check([p.name for p in steps]==(['step-001300','step-001350','step-001375'] if stage=='sft'
              else ['step-000900','step-000950','step-001000']),'checkpoint list')
        for p in steps:
            with safe_open(str(p/'adapter_model.safetensors'),framework='pt',device='cpu') as f:
                check(len(f.keys())>0 and all('lora_' in k for k in f.keys()),'adapter tensors')
            check(read(p/'adapter_config.json')['r']==16 and
                  torch.load(p/'optimizer.pt',weights_only=True,map_location='cpu')['step']==int(p.name[5:]),'step mismatch')
        folder=RUNS/'eval'/f'{stage}_200'
        m=read(folder/'manifest.json')
        check(m['adapter']==sha(final/'adapter_model.safetensors') and m['search']==asdict(SEARCH) and
              m['seed']==SEED and m['forecast']==PROMPT_ID and m['instruction']==EVIDENCE,'protocol')
        fp=folder/'full_dialogues.json'
        check(sha(fp)==read(folder/'generation_complete.json')['sha256']==read(folder/'evaluation_manifest.json')['dialogue'],'dialogues')
        rows=read(fp)
        scores=read(folder/'evaluations.json')
        check([r['id'] for r in rows]==ids==[r['id'] for r in scores] and
              [r['scenario'] for r in rows]==test,'Eval cohort')
        for r in rows:
            check(len(r['trace'])==4 and r['seed']==101,'incomplete dialogue')
            for i,t in enumerate(r['trace']):
                paths=[[b]+b['continuation'] for b in t['branches']]
                layers=[[v['p'] for v in group] for group in zip(*paths,strict=True)]
                best,greedy,values=choose(layers,SEARCH)
                check(best==t['selected'] and greedy==t['greedy'] and r['dialogue'][2*i]==paths[best][0]['action']
                      and all(isclose(v,b['value']) for v,b in zip(values,t['branches'],strict=True)), 'search replay')
        wins=sum(x['success'] for x in scores)
        avg=mean(x['turns'] for x in scores)
        cs=read(folder/'persuader_only_cspe.json')['scores']
        cspe=100*mean(cs[k]['cspe'] for k in ids if k!='ctom-0131')
        ref=read(folder/'comparison.json')[-1]
        check(ref['reported']['wins']==wins and ref['reported']['avg_turn']==avg and ref['paired']['n']==199
              and isclose(ref['cspe_x100'],cspe),'metrics')
        print(stage,final.name,wins,avg,cspe,'800 tree decisions verified')
    print('PASS')


if __name__=='__main__':
    main()
