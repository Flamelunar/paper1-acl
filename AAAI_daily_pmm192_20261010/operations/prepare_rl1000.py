"""Prepare a shared larger RL split without touching the original experiment data."""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from daily_data import read,identity,balanced,transitions
from utils.artifacts import sha256_file,write_json

def fingerprint(s):
    v={k:re.sub(r'\s+',' ',s[k]).strip().casefold() for k in ['background','goal','persuader','persuadee']}
    return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def valid_public_context(s):
    return all(isinstance(s.get(k),str) and s[k].strip() for k in ['background','goal','persuader','persuadee'])

def main():
    c=read(ROOT/'experiment.json');p=Path(c['paper2'])
    original=read(ROOT/'data/manifest.json')
    raw_file=p/'0-paper-2024DailyPersuasion/data/DailyPersuasion_full_version.json'
    if sha256_file(raw_file)!=original['raw_sha256']:raise ValueError('Raw source changed')
    raw={identity(x['scenario']):x for x in read(raw_file)}
    paths={'sft':p/'exp_code_ljj/data/user_model_sft.jsonl',
           'rl':p/'eclp_runs_gpu4/prepared/rl_train.jsonl',
           'dev':p/'eclp_runs_gpu4/prepared/dev.jsonl',
           'test':p/'exp_code_ljj/data/evaluation_points_from_start192.jsonl'}
    for f in paths.values():
        if sha256_file(f)!=original['paper2_source_hashes'][f.name]:raise ValueError('Paper2 split changed')
    pools={k:{r['metadata']['scenario_id'] if k=='sft' else r['scenario_id'] for r in read(f)} for k,f in paths.items()}
    excluded=set().union(*(pools[k] for k in ['sft','dev','test']))
    if not all(valid_public_context(raw[i]['scenario']) for i in excluded):raise ValueError('Invalid reference public context')
    excluded_fp={fingerprint(raw[i]['scenario']) for i in excluded}
    eligible={i for i in pools['rl'] if i not in excluded and i in raw and valid_public_context(raw[i]['scenario']) and fingerprint(raw[i]['scenario']) not in excluded_fp and len(transitions(raw[i],i))==2}
    chosen=balanced(eligible,raw,1000,c['seed'])
    rows=[r for i in chosen for r in transitions(raw[i],i)]
    if len(rows)!=2000 or len({r['id'] for r in rows})!=2000:raise ValueError('Decision coverage failed')
    for row in rows:row['task']='transition_grpo'
    dest=ROOT/'data/rl1000';dest.mkdir(exist_ok=True)
    f=dest/'rl.jsonl';body=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
    if f.exists() and f.read_text(encoding='utf-8')!=body:raise FileExistsError(f)
    f.write_text(body,encoding='utf-8')
    report={'dataset':'DailyPersuasion','scenarios':1000,'rows':2000,'seed':c['seed'],
        'source_sha256':sha256_file(raw_file),'train_file_sha256':sha256_file(f),
        'selected_scenario_ids':chosen,'eligible_scenarios':len(eligible),
        'selection':'domain round-robin, seeded SHA256 order; no success filtering',
        'source_scenario_counts':{k:len(v) for k,v in pools.items()},
        'invalid_rl_public_contexts':sum(not valid_public_context(raw[i]['scenario']) for i in pools['rl'] if i in raw),
        'overlap_with_full_sft_dev_test':{k:len(set(chosen)&pools[k]) for k in ['sft','dev','test']},
        'normalized_context_overlap':0,'observed_reply_source':'actual source persuadee response',
        'analysis_provenance':original['analysis_provenance'],'passed':True}
    write_json(dest/'manifest.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='selected_scenario_ids'},ensure_ascii=False))

if __name__=='__main__':main()
