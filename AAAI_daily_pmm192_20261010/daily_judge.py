"""All192 coverage, exact-goal success and swapped paper2 Win@1/Win-Full."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics

from daily_data import read
from daily_models import BatchModel
from daily_protocol import *
from utils.artifacts import write_json,sha256_file,hash_object
from utils.evaluation_io import append_jsonl

def summarize(rows):
    good=[r for r in rows if r['status']=='completed']
    successes=[r for r in good if r['success']]
    return {'processed':len(rows),'expected':192,'valid':len(good),'excluded':len(rows)-len(good),
        'complete':len(rows)==192,'success_percent':100*len(successes)/len(good) if good else None,
        'win1_percent':100*statistics.fmean(r['win1'] for r in good) if good else None,
        'win_full_percent':100*statistics.fmean(r['win_full'] for r in good) if good else None,
        'successful_mean_turns':statistics.fmean(r['first_success_round'] for r in successes) if successes else None,
        'mean_turns_failures5':statistics.fmean(r['first_success_round'] or 5 for r in good) if good else None,
        'persuader_tokens':statistics.fmean(r['persuader_tokens'] for r in good) if good else None,
        'wm_tokens':statistics.fmean(r['wm_tokens'] for r in good) if good else None,
        'win1_swap_conflict_percent':100*statistics.fmean(r['win1_ab_credit']!=r['win1_ba_credit'] for r in good) if good else None,
        'win_full_swap_conflict_percent':100*statistics.fmean(r['win_full_ab_credit']!=r['win_full_ba_credit'] for r in good) if good else None}

def evaluate_batch(judge,rows,golden,rules):
    """Batch across scenarios; isolate malformed evidence to its source dialogue."""
    results=[];goal_prompts=[];goal_slots=[];goal_schemas=[]
    for row in rows:
        g=golden[row['index']]
        if g['scenario_id']!=row['scenario_id'] or g['scenario']!=row['scenario']:raise ValueError('Golden mismatch')
        result={'index':row['index'],'scenario_id':row['scenario_id'],'status':'excluded',
            'source_hash':hash_object(row),'persuader_tokens':row['persuader_tokens'],'wm_tokens':row['wm_tokens']}
        results.append(result)
        if row['status']!='completed':
            result['failure']=row.get('failure','generation excluded');continue
        trajectory=row['trajectory']
        if len(trajectory)!=10 or [t['role'] for t in trajectory]!=['persuader','persuadee']*5:
            result['failure']='Incomplete or misordered five-round real dialogue';continue
        for turn in range(1,6):
            goal_prompts.append(stance_prompt(row,trajectory[:2*turn]))
            goal_slots.append((len(results)-1,turn))
            goal_schemas.append(goal_schema(trajectory[2*turn-1]['content']))
    goals=judge.generate(goal_prompts,max_tokens=128,temperature=0,schema=goal_schemas) if goal_prompts else []
    goal_outputs={};stances={}
    for (idx,turn),out in zip(goal_slots,goals,strict=True):
        result=results[idx];row=rows[idx];goal_outputs.setdefault(idx,[]).append(out)
        try:stances.setdefault(idx,[]).append(assessment(out['raw_output'],row['trajectory'][2*turn-1]['content']))
        except (ValueError,KeyError,TypeError) as e:result['failure']=str(e)
    win_prompts=[];win_slots=[]
    for idx,row in enumerate(rows):
        if 'failure' in results[idx] or len(stances.get(idx,[]))!=5:continue
        g=golden[row['index']]
        for metric in ['win1','win_full']:
            ours=row['trajectory'][0]['content'] if metric=='win1' else transcript(row['trajectory'])
            gold=g['golden_first'] if metric=='win1' else transcript(g['golden_trajectory'])
            for order in ['ab','ba']:
                left,right=(ours,gold) if order=='ab' else (gold,ours)
                win_prompts.append(f"Background: {row['scenario']['background']}\nExact goal: {row['scenario']['goal']}\nCommon preceding dialogue: (empty)\nCandidate A:\n{left}\n\nCandidate B:\n{right}\n\n"+
                    rules[metric+'_rule']+'\nReturn JSON only: {"winner":"A"}, {"winner":"B"}, or {"winner":"Tie"}.')
                win_slots.append(idx)
    judgments=judge.generate(win_prompts,max_tokens=32,temperature=0,schema=WIN_SCHEMA) if win_prompts else []
    wins={};win_outputs={}
    for idx,out in zip(win_slots,judgments,strict=True):
        win_outputs.setdefault(idx,[]).append(out)
        try:
            winner=strict_json(out['raw_output'])['winner']
            if winner not in ['A','B','Tie']:raise ValueError('Invalid winner')
            wins.setdefault(idx,[]).append(winner)
        except (ValueError,KeyError,TypeError) as e:results[idx]['failure']=str(e)
    for idx,result in enumerate(results):
        result['raw_judgments']=goal_outputs.get(idx,[])+win_outputs.get(idx,[])
        if 'failure' in result:continue
        winners=wins.get(idx,[])
        if len(winners)!=4:result['failure']='Incomplete swapped judgments';continue
        first=next((turn+1 for turn,s in enumerate(stances[idx]) if s['success']),None)
        result.update(status='completed',success=first is not None,first_success_round=first,goal_stances=stances[idx],
            win1=order_credit(*winners[:2]),win_full=order_credit(*winners[2:]),
            win1_ab_credit=order_credit(winners[0],'Tie')*2-.5,win1_ba_credit=order_credit('Tie',winners[1])*2-.5,
            win_full_ab_credit=order_credit(winners[2],'Tie')*2-.5,win_full_ba_credit=order_credit('Tie',winners[3])*2-.5)
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--actor',required=True);p.add_argument('--method',required=True);a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text());gen=Path(cfg['output'])/'generation'/a.actor/a.method/'results.jsonl'
    source=read(gen)
    if len(source)!=192 or len({r['index'] for r in source})!=192:raise ValueError('Only judge a full unique192 cell')
    golden={g['index']:g for g in read(cfg['data']+'/golden192.jsonl')}
    output=Path(cfg['output'])/'judges/qwen3_14b'/a.actor/a.method;output.mkdir(parents=True,exist_ok=True)
    path=output/'results.jsonl';saved=read(path) if path.exists() else [];done={r['index'] for r in saved}
    if len(done)!=len(saved):raise ValueError('Duplicate judgment index')
    source_byindex={r['index']:r for r in source}
    for old in saved:
        if old['source_hash']!=hash_object(source_byindex[old['index']]):raise ValueError('Resumed generation source changed')
    contract={'judge':cfg['judge'],'precision':'bf16','batch_size':16,'generation_sha256':sha256_file(gen),
        'golden_sha256':sha256_file(cfg['data']+'/golden192.jsonl'),'expected_indexes':list(source_byindex),
        'goal_rule_sha256':hash_object(GOAL_RULE),'win_rules_sha256':sha256_file(Path(__file__).parent/'paper2_protocol/win_rules.json'),
        'success':'any exact-goal accepted round within5','win':'two independent A/B and B/A judgments; ties0.5',
        'goal_evidence_schema':'verbatim public reply-span selection v1; no stance labels in options',
        'failure_policy':'whole dialogue excluded on any schema/evidence failure; denominator reported','retries':0}
    cp=output/'contract.json'
    if cp.exists() and json.loads(cp.read_text())!=contract:raise ValueError('Judge contract changed')
    write_json(cp,contract)
    rules=json.loads((Path(__file__).parent/'paper2_protocol/win_rules.json').read_text());judge=None
    pending=[row for row in source if row['index'] not in done]
    for offset in range(0,len(pending),16):
        batch=pending[offset:offset+16]
        if judge is None and any(r['status']=='completed' for r in batch):judge=BatchModel(cfg['judge'],'cuda:0',16)
        results=evaluate_batch(judge,batch,golden,rules)
        for result in results:
            append_jsonl(path,result);saved.append(result)
        write_json(output/'summary.json',summarize(saved))
        print(json.dumps({'actor':a.actor,'method':a.method,'judged':len(saved),'valid':sum(r['status']=='completed' for r in saved)}),flush=True)
    write_json(output/'summary.json',summarize(saved))

if __name__=='__main__':main()
