#!/usr/bin/env python3
"""Judge completed prediction-WM dialogues immediately and publish partial tables."""
from __future__ import annotations
import argparse,csv,fcntl,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_main_experiment import schedule
from judge_dialogues import replay_one
from evaluation.shared_local import SharedLocalRunner
from evaluation.status_policy import parse_failure,excluded_record,terminal
from evaluation.modern_pipeline import summarize
from evaluation.matched_protocol169 import VERSION
from utils.artifacts import check_lock,hash_object,sha256_file,code_fingerprint,write_json
from utils.evaluation_io import append_jsonl

def read_complete(path):
    if not path.exists(): return []
    lines=path.read_text(encoding='utf-8').splitlines(keepends=True)
    latest={}
    for line in lines:
        if not line.endswith('\n'): break
        r=json.loads(line);latest[r['id']]=r
    return list(latest.values())

def partial_table(cfg,cells):
    rows=[]
    for cell in cells:
        generation=read_complete(Path(cell['generation_dir'])/'results.jsonl')
        judged=read_complete(Path(cell['judge_dirs']['qwen3_14b'])/'results.jsonl')
        valid=[r for r in judged if r['status']=='completed' and not parse_failure(r)]
        n=len(valid)
        def mean(values): return sum(values)/len(values) if values else None
        rounds=[r['metrics']['success_round'] for r in valid if r['metrics']['strict_success']]
        tokens=[r['generation_metrics']['persuader_total_output_tokens'] for r in valid]
        rows.append({'backbone':cell['backbone'],'method':cell['method'],'planned':cfg['data']['expected_eval_items'],
          'generated':len(generation),'generation_valid':sum(r['status']=='completed' and not parse_failure(r) for r in generation),
          'judged':len(judged),'valid_denominator':n,'excluded':sum(parse_failure(r) for r in judged),
          'success_percent':100*sum(r['metrics']['strict_success'] for r in valid)/n if n else None,
          'win1_percent':100*mean([r['metrics']['win1']['win_credit'] for r in valid]) if n else None,
          'win_full_percent':100*mean([r['metrics']['win_full']['win_credit'] for r in valid]) if n else None,
          'success_average_round':mean(rounds),'persuader_total_output_tokens_per_dialogue':mean(tokens),
          'win_full_swap_conflict_percent':100*mean([r['metrics']['win_full']['swap_conflict'] for r in valid]) if n else None,
          'status':'complete' if len(generation)==len(judged)==cfg['data']['expected_eval_items'] and all(terminal(r) for r in generation+judged) else 'partial'})
    out=Path(cfg['outputs_root'])/'tables';out.mkdir(parents=True,exist_ok=True)
    write_json(out/'live_metrics.json',{'updated_at':time.time(),'judge':'Qwen3-14B','evaluation_version':VERSION,'rows':rows,
      'note':'Partial values use valid judged dialogues only; not final 169-scenario results. Parse exclusions reported separately. Token cost includes all Persuader proposals and simulated continuation utterances.'})
    tmp=out/'live_metrics.csv.tmp'
    with tmp.open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,out/'live_metrics.csv')
    text=['# Prediction-WM priority comparison','', 'Qwen3-14B; partial results are provisional. Parse failures are excluded, never counted as failures or successes.','',
      '| Backbone | Method | Generated / 169 | Judged valid | Excluded | Success % | Win@1 % | Win-Full % | Success rounds | Persuader tokens/dialogue | Status |',
      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    fmt=lambda x:'—' if x is None else f'{x:.2f}'
    for r in rows:text.append('| '+ ' | '.join([r['backbone'],r['method'],str(r['generated']),str(r['valid_denominator']),str(r['excluded']),fmt(r['success_percent']),fmt(r['win1_percent']),fmt(r['win_full_percent']),fmt(r['success_average_round']),fmt(r['persuader_total_output_tokens_per_dialogue']),r['status']])+' |')
    (out/'live_metrics.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--poll-seconds',type=int,default=10)
    a=p.parse_args();cfg=json.loads(a.config.read_text());cells=schedule(cfg)
    control=Path(cfg['outputs_root'])/'supervisor';control.mkdir(parents=True,exist_ok=True)
    lock=(control/'streaming_judges.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    spec={'provider':'local','model':cfg['judges']['qwen3_14b']['model'],'precision':'bf16','shared_local_endpoint':cfg['shared_local_endpoint']}
    runner=SharedLocalRunner(spec['model'],spec['shared_local_endpoint'],'bf16',cfg['inference']['max_input_tokens'])
    code=code_fingerprint(ROOT)
    checked=set()
    while True:
        changed=False
        for cell in cells:
            source=Path(cell['generation_dir'])/'results.jsonl';generation_contract=source.parent/'evaluation_config.json'
            if not source.exists() or not generation_contract.exists(): continue
            frozen=json.loads(generation_contract.read_text())
            output=Path(cell['judge_dirs']['qwen3_14b']);output.mkdir(parents=True,exist_ok=True)
            result=output/'results.jsonl'
            if str(output) not in checked:
                check_lock(output/'judge_config.json',{'streaming':True,'generation_contract_sha256':sha256_file(generation_contract),
                  'judge':'qwen3_14b','runner':spec,'code_sha256':code,'matched_evaluation_version':VERSION,'retry_limit':0,
                  'expected_items':cfg['data']['expected_eval_items'],'max_tokens':256,'core_metrics_only':True})
                checked.add(str(output))
            previous=read_complete(result);done={r['id'] for r in previous if terminal(r)}
            pending=[r for r in read_complete(source) if r['id'] not in done]
            for record in pending[:5]:
                if (record['scenario_id'] not in frozen['scenario_ids'] or record['protocol_hash']!=frozen['protocol_hash']
                    or record['data_manifest_hash']!=frozen['data_sha256'] or record['method']!=cell['method'] or record['backbone']!=cell['backbone']):
                    raise ValueError('Streaming source identity mismatch')
                if parse_failure(record):
                    judged=excluded_record({'id':record['id'],'scenario_id':record['scenario_id'],'episode_id':record['episode_id'],
                       'method':record['method'],'backbone':record['backbone'],'rollout_seed_id':record['rollout_seed_id'],
                       'judge_id':'qwen3_14b','item':record['item'],'metrics':{},'requests':[],'costs':{},
                       'generation_protocol_hash':record['protocol_hash']})
                elif record['status']=='completed':
                    judged=replay_one(record,runner,'qwen3_14b',max_tokens=256,retry_limit=0,core_metrics_only=True)
                else:
                    write_json(control/'streaming_judge_status.json',{'status':'generation_technical_failure','cell':cell,'scenario':record['id'],'time':time.time()})
                    continue
                append_jsonl(result,judged);changed=True
                write_json(output/'summary.json',summarize(read_complete(result),expected=cfg['data']['expected_eval_items'],judge='qwen3_14b'))
                partial_table(cfg,cells)
                print('JUDGED',cell['backbone'],cell['method'],record['id'],judged['status'],flush=True)
                if not terminal(judged): raise RuntimeError('Technical judge failure requires inspection')
        rows=partial_table(cfg,cells)
        complete=all(r['status']=='complete' for r in rows)
        write_json(control/'streaming_judge_status.json',{'status':'completed' if complete else 'following','time':time.time(),'rows':rows})
        if complete:return
        time.sleep(1 if changed else a.poll_seconds)

if __name__=='__main__':main()
