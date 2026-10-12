"""Same 3-action forecasting protocol for all four WM training variants, fresh192."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

from daily_data import read
from daily_models import BatchModel
from daily_protocol import *
from evaluation.revision_prompts import transition_prompt
from evaluation.revision_schema import parse_transition
from utils.artifacts import write_json,sha256_file,hash_object
from utils.evaluation_io import append_jsonl

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--actor',required=True)
    p.add_argument('--method',choices=['sft','grpo_only','sft_grpo','pmm'],required=True);a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text());root=Path(cfg['output'])/'generation'/a.actor/a.method
    root.mkdir(parents=True,exist_ok=True);path=root/'results.jsonl'
    points=read(cfg['data']+'/evaluation_points_from_start192.jsonl')
    if len(points)!=192 or any(t['history'] or t['target_turn']!=1 for t in points):raise ValueError('Not the fixed192 set')
    # Deliberately whitelist public fields: golden/reference/strategies never reach generation roles.
    public=[{'index':p['index'],'scenario_id':p['scenario_id'],'scenario':p['scenario']} for p in points]
    completed=read(path) if path.exists() else []
    if len({r['index'] for r in completed})!=len(completed):raise ValueError('Duplicate generated index')
    if [r['index'] for r in completed]!=[p['index'] for p in public[:len(completed)]]:raise ValueError('Resume records must be original dataset prefix')
    if len(completed)%16:raise ValueError('Resume requires complete16-case chunk')
    done={r['index'] for r in completed};public=[p for p in public if p['index'] not in done]
    actor_path=cfg['actors'][a.actor];wm_path=cfg['world_models'][a.method]
    budget=cfg.get('wm_analysis_budgets',{}).get(a.method,0 if a.method=='pmm' else 512)
    if type(budget) is not int or budget<0:
        raise ValueError('World-model analysis budget must be a nonnegative integer')
    contract={'actor':a.actor,'actor_model':actor_path,'world_model':wm_path,'method':a.method,
        'dataset_sha256':sha256_file(cfg['data']+'/evaluation_points_from_start192.jsonl'),
        'expected_indexes':[p['index'] for p in points],'rounds':5,'B':3,'K':1,'D':1,
        'wm_analysis_budget':budget,'public_prompts':'same for every WM variant','precision':'bf16',
        'format_retries':0,'golden_visibility':'offline judge only','selection':'fixed Qwen3-14B evidence-based ordinal progress',
        'wm_serialization':'JSON schema constrained v1; free reply content; identical enforcement across variants',
        'goal_evidence_schema':'verbatim public reply-span selection v1; no stance labels in options',
        'public_speech_boundary':'single role turn; reject wrong role prefix and cut any subsequent role marker v2',
        'failure_archive':'first failure retained; stage, turn and raw component outputs archived without retries',
        'decoded_tokens':'all candidate proposals and final utterances included in persuader totals',
        'config_sha256':sha256_file(a.config)}
    contract['role_boundary_protocol']='v2: colon labels and standalone bare role headers'
    cp=root/'contract.json'
    if cp.exists() and json.loads(cp.read_text())!=contract:raise ValueError('Generation contract changed')
    write_json(cp,contract)
    if not public:return
    actor=BatchModel(actor_path,'cuda:0',8,schema_backend='batched_prefix');persuadee=BatchModel(cfg['persuadee'],'cuda:0',8)
    wm=BatchModel(wm_path,'cuda:1',8,schema_backend='batched_prefix');scorer=BatchModel(cfg['judge'],'cuda:1',8)
    for offset in range(0,len(public),16):
        global_offset=len(done)+offset
        cases=[{**p,'initial_history':[],'trajectory':[],'trace':[],'status':'completed',
                'persuader_tokens':0,'wm_tokens':0,'all_output_tokens':0,'model_calls':0,'started':time.time()} for p in public[offset:offset+16]]
        def fail(c,exc,phase,raw=None):
            c.update(status='excluded',failure_type='parse_or_schema')
            c.setdefault('failure',str(exc))
            c.setdefault('failure_records',[]).append({'turn':turn,'phase':phase,'failure':str(exc),'raw_component':raw})
        def bill(c,out,role):
            c['model_calls']+=1;c['all_output_tokens']+=out['output_tokens']
            if role=='persuader':c['persuader_tokens']+=out['output_tokens']
            if role=='wm':c['wm_tokens']+=out['output_tokens']
        for turn in range(1,6):
            active=[c for c in cases if c['status']=='completed']
            if not active:break
            proposals=actor.generate([proposal_prompt(c,c['trajectory']) for c in active],max_tokens=512,seed=cfg['seed']+100*turn+global_offset,schema=PROPOSE_SCHEMA)
            branches=[]
            for c,out in zip(active,proposals,strict=True):
                bill(c,out,'persuader')
                try:
                    v=strict_json(out['raw_output']);candidates=v['candidates']
                    if len(candidates)!=3 or len(set(candidates))!=3:raise ValueError('Need3 distinct candidates')
                    drafts=[public_speech(t,c,'persuader') for t in candidates]
                except (ValueError,KeyError,TypeError) as e:fail(c,e,'proposal',out);continue
                for i,draft in enumerate(drafts):branches.append({'case':c,'candidate':i,'draft':draft})
            forecasts=wm.generate([transition_prompt({'id':b['case']['scenario_id'],**b['case']['scenario']},b['case']['trajectory'],b['draft'],budget) for b in branches],
                max_tokens=budget+192,temperature=.7,top_p=.95,seed=cfg['seed']+200*turn+global_offset,schema=forecast_schema(budget))
            valid=[]
            for b,out in zip(branches,forecasts,strict=True):
                c=b['case'];bill(c,out,'wm');v=parse_transition(out['raw_output'],budget)
                if v is None:fail(c,'Invalid action-conditioned WM reply schema','forecast',{'candidate':b['candidate'],'output':out});continue
                try:v['predicted_reply']=public_speech(v['predicted_reply'],c,'persuadee')
                except ValueError as e:fail(c,e,'simulated_reply',out);continue
                b.update(forecast=v['predicted_reply'],wm_output=out)
                b['imagined']=c['trajectory']+[{'role':'persuader','content':b['draft']},{'role':'persuadee','content':b['forecast']}]
                valid.append(b)
            scores=scorer.generate([stance_prompt(b['case'],b['imagined']) for b in valid],max_tokens=128,temperature=0,schema=[goal_schema(b['forecast']) for b in valid])
            bycase={}
            for b,out in zip(valid,scores,strict=True):
                c=b['case'];bill(c,out,'scorer')
                try:s=assessment(out['raw_output'],b['forecast'])
                except (ValueError,TypeError,KeyError) as e:fail(c,e,'forecast_scoring',out);continue
                b.update(assessment=s,value=PROGRESS[s['progress']],score_output=out)
                bycase.setdefault(c['index'],[]).append(b)
            selected=[]
            for c in active:
                if c['status']!='completed':continue
                bs=bycase.get(c['index'],[])
                if len(bs)!=3:fail(c,'Incomplete three-action planning','planning_coverage');continue
                best=max(bs,key=lambda b:(b['value'],-b['candidate']))
                c['trace'].append({'turn':turn,'candidates':[{k:v for k,v in b.items() if k not in ['case','imagined']} for b in bs],
                    'selected_candidate':best['candidate'],'simulation_is_not_observation':True})
                selected.append((c,best))
            final=actor.generate([realize_prompt(c,c['trajectory'],b['draft'],b['forecast']) for c,b in selected],max_tokens=512,seed=cfg['seed']+300*turn+global_offset)
            speaking=[]
            for (c,b),out in zip(selected,final,strict=True):
                bill(c,out,'persuader')
                try:speech=public_speech(out['raw_output'],c,'persuader')
                except ValueError as e:fail(c,e,'persuader_realization',out);continue
                c['trajectory'].append({'role':'persuader','content':speech,'raw_output':out['raw_output']});speaking.append(c)
            responses=persuadee.generate([persuadee_prompt(c,c['trajectory']) for c in speaking],max_tokens=512,seed=cfg['seed']+400*turn+global_offset)
            for c,out in zip(speaking,responses,strict=True):
                bill(c,out,'persuadee')
                try:speech=public_speech(out['raw_output'],c,'persuadee')
                except ValueError as e:fail(c,e,'persuadee_reply',out);continue
                c['trajectory'].append({'role':'persuadee','content':speech,'raw_output':out['raw_output']})
        for c in cases:
            c.update(actor=a.actor,method=a.method,seconds=time.time()-c.pop('started'),contract_hash=hash_object(contract))
            append_jsonl(path,c)
        print(json.dumps({'actor':a.actor,'method':a.method,'processed':len(done)+offset+len(cases),'valid_batch':sum(c['status']=='completed' for c in cases)}),flush=True)

if __name__=='__main__':main()
