"""DailyPersuasion action/reaction records, preserving paper2 scenario identities."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil

from evaluation.revision_prompts import transition_prompt
from utils.artifacts import sha256_file, write_json

def read(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.suffix == '.json' else [json.loads(l) for l in p.open() if l.strip()]

def identity(s):
    text = json.dumps({k:s.get(k) for k in ('tag','background','persuadee','persuader','goal','domain')}, ensure_ascii=False, sort_keys=True, separators=(',',':'))
    return 'dp_' + hashlib.sha256(text.encode()).hexdigest()[:20]

def ordered(ids, seed):
    return sorted(ids, key=lambda i:hashlib.sha256(f'{seed}:{i}'.encode()).hexdigest())

def balanced(ids, raw, count, seed):
    buckets = defaultdict(list)
    for i in ordered(ids, seed):
        domains = raw[i]['scenario'].get('domain', [])
        label = '/'.join(sorted({d for entry in domains for d in entry.get('domain',[])})) or 'unknown'
        buckets[label].append(i)
    chosen=[]
    while len(chosen)<count:
        progressed=False
        for label in sorted(buckets):
            if buckets[label] and len(chosen)<count:
                chosen.append(buckets[label].pop(0));progressed=True
        if not progressed:raise ValueError('Insufficient eligible scenarios')
    return chosen

def transitions(source, identifier):
    """One deterministic complete source session; retain actual rejection as well as acceptance."""
    for session, turns in sorted(source['dialog'].items()):
        if len(turns)<4 or len(turns)%2:continue
        if any(t.get('role') != ('persuader' if i%2==0 else 'persuadee') or not isinstance(t.get('response'),str) or not t['response'].strip() for i,t in enumerate(turns)):continue
        # First and middle decisions provide early/late context without a success filter.
        positions = [0, (len(turns)//2)//2]
        records=[]
        for turn in positions:
            history=[{'role':t['role'],'text':t['response']} for t in turns[:2*turn]]
            s=source['scenario'];state={'id':identifier,**s,'success_criteria':[s['goal']]}
            prior=history[-1]['text'] if history else s['background']
            # Weak, prefix-only supervision, explicitly not mental-state ground truth.
            evidence=' '.join(prior.split()[:90])
            analysis={'belief':'Observed context: '+evidence,
                      'desire':'No additional private desire is established; infer cautiously from the public context.',
                      'concern':'Prior feedback to consider: '+evidence}
            records.append({'id':f'{identifier}/{session}/turn-{turn+1}', 'group_id':identifier,
                'source_id':source['id'],'session_id':session,'stage':turn+1,'state':state,'history':history,
                'action':turns[2*turn]['response'],'observed_reply':turns[2*turn+1]['response'],
                'reference_analysis':analysis})
        return records
    return []

def prepare(paper2, output, sft_scenarios=2000, rl_scenarios=256, seed=20261010):
    paper2,output=Path(paper2),Path(output)
    raw_path=paper2/'0-paper-2024DailyPersuasion/data/DailyPersuasion_full_version.json'
    raw_rows=read(raw_path);raw={identity(x['scenario']):x for x in raw_rows}
    if len(raw)!=len(raw_rows):raise ValueError('Duplicate public scenario fingerprints')
    sft_source=paper2/'exp_code_ljj/data/user_model_sft.jsonl'
    rl_source=paper2/'eclp_runs_gpu4/prepared/rl_train.jsonl'
    dev_source=paper2/'eclp_runs_gpu4/prepared/dev.jsonl'
    test_source=paper2/'exp_code_ljj/data/evaluation_points_from_start192.jsonl'
    pools={'sft':{x['metadata']['scenario_id'] for x in read(sft_source)},
           'rl':{x['scenario_id'] for x in read(rl_source)},
           'dev':{x['scenario_id'] for x in read(dev_source)},
           'test':{x['scenario_id'] for x in read(test_source)}}
    for a,b in [('sft','rl'),('sft','dev'),('sft','test'),('rl','dev'),('rl','test'),('dev','test')]:
        if pools[a]&pools[b]:raise ValueError(f'Scenario leakage: {a}, {b}')
    tests=read(test_source)
    if len(tests)!=192 or any(t['history'] or t['target_turn']!=1 for t in tests):raise ValueError('Not the fixed fresh192 subset')
    if len({t['index'] for t in tests})!=192:raise ValueError('Duplicate test index')
    for t in tests:
        if identity(t['scenario'])!=t['scenario_id']:raise ValueError('Test identity mismatch')
    eligible={k:{i for i in v if i in raw and len(transitions(raw[i],i))==2} for k,v in pools.items() if k!='test'}
    chosen={'sft':balanced(eligible['sft'],raw,sft_scenarios,seed),
            'rl':balanced(eligible['rl'],raw,rl_scenarios,seed),'dev':ordered(eligible['dev'],seed)[:32]}
    output.mkdir(parents=True,exist_ok=True)
    manifest={'dataset':'DailyPersuasion','seed':seed,'raw_sha256':sha256_file(raw_path),
        'paper2_source_hashes':{p.name:sha256_file(p) for p in [sft_source,rl_source,dev_source,test_source]},
        'source_scenario_counts':{k:len(v) for k,v in pools.items()},'selected_scenario_ids':chosen,
        'analysis_provenance':'deterministic prefix-only evidence proxies; no future reply used; not mental-state ground truth',
        'selection':'domain round-robin from SHA256 seeded order; no reward/success-based selection',
        'training_exposure':'adaptation subset of paper2 SFT pool; shared warm start saw full disjoint paper2 SFT pool',
        'files':{}}
    for split in ['sft','rl','dev']:
        rows=[]
        for i in chosen[split]:
            for row in transitions(raw[i],i):
                if split in ['sft','dev']:
                    row.update(task='structured_wm',prompt=transition_prompt(row['state'],row['history'],row['action'],512),
                        completion=json.dumps({'analysis':row['reference_analysis'],'predicted_reply':row['observed_reply']},ensure_ascii=False))
                else:row.update(task='transition_grpo')
                rows.append(row)
        path=output/f'{split}.jsonl'
        text=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)
        if path.exists() and path.read_text()!=text:raise FileExistsError(path)
        path.write_text(text)
        manifest['files'][path.name]={'rows':len(rows),'scenarios':len(chosen[split]),'sha256':sha256_file(path)}
    dest=output/test_source.name
    if dest.exists() and sha256_file(dest)!=sha256_file(test_source):raise FileExistsError(dest)
    shutil.copy2(test_source,dest)
    selection=paper2/'exp_code_ljj/data/test_selection_192.json';shutil.copy2(selection,output/selection.name)
    # Frozen offline golden; never send reference or original strategies to any generation role.
    golden=paper2/'eclp_runs_gpu4/evaluation_v2/golden/golden.jsonl'
    gold=[x for x in read(golden) if x['index'] in {t['index'] for t in tests}]
    if len(gold)!=192:raise ValueError('Missing matched golden records')
    for g in gold:
        t=next(t for t in tests if t['index']==g['index'])
        if g['scenario_id']!=t['scenario_id'] or g['initial_history']!=[] or g['scenario']!=t['scenario']:raise ValueError('Golden identity mismatch')
    gp=output/'golden192.jsonl';gp.write_text(''.join(json.dumps(g,ensure_ascii=False)+'\n' for g in gold))
    manifest['files'][dest.name]={'rows':192,'scenarios':192,'sha256':sha256_file(dest)}
    manifest['files'][gp.name]={'rows':192,'sha256':sha256_file(gp)}
    write_json(output/'manifest.json',manifest)
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--paper2',required=True);p.add_argument('--output',required=True)
    p.add_argument('--sft-scenarios',type=int,default=2000);p.add_argument('--rl-scenarios',type=int,default=256)
    a=p.parse_args();m=prepare(a.paper2,a.output,a.sft_scenarios,a.rl_scenarios);print(json.dumps(m['files'],indent=2))
