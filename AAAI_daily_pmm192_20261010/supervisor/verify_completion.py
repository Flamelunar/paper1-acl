"""Independent evidence audit. Missing artifacts mean pending, never success."""
from pathlib import Path
from collections import Counter
import argparse,hashlib,json,math,re,statistics,time
from safetensors import safe_open

ROOT=Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_daily_pmm192_20261010')
def read(path):return [json.loads(line) for line in path.open() if line.strip()]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def object_hash(value):
    # Match archive hashes only for integrity; metrics below are independently recomputed.
    import sys
    sys.path.insert(0,str(ROOT));from utils.artifacts import hash_object
    return hash_object(value)
def close(a,b):return a==b if a is None or b is None else math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9)
def average(values):return statistics.fmean(values) if values else None

def audit():
    cfg=json.loads((ROOT/'experiment.json').read_text());manifest=json.loads((ROOT/'data/manifest.json').read_text())
    report={'time':time.time(),'complete':False,'pending':[],'models':{},'cells':[]}
    for name,m in manifest['files'].items():assert digest(ROOT/'data'/name)==m['sha256'],f'Frozen data changed: {name}'
    warm_audit=json.loads((ROOT/'data/warm_start_public_context_audit.json').read_text())
    assert warm_audit['source_sha256']==manifest['paper2_source_hashes']['user_model_sft.jsonl']
    assert warm_audit['scenario_counts']=={'warm_start':10000,'rl':256,'dev':32,'test':192}
    assert warm_audit['fields']==['background','goal','persuader','persuadee']
    assert set(warm_audit['overlaps'])=={mode+'/'+split for mode in ['exact','whitespace_case_normalized'] for split in ['rl','dev','test']}
    assert all(v['count']==0 and v['matches']==[] for v in warm_audit['overlaps'].values())
    points=read(ROOT/'data/evaluation_points_from_start192.jsonl');expected={p['index']:p for p in points}
    assert len(expected)==192 and all(p['target_turn']==1 and p['history']==[] for p in points)
    groups={s:{r['group_id'] for r in read(ROOT/'data'/(s+'.jsonl'))} for s in ['sft','rl','dev']};groups['test']={p['scenario_id'] for p in points}
    for i,a in enumerate(groups):
        for b in list(groups)[i+1:]:assert not groups[a]&groups[b],f'Scenario overlap: {a}/{b}'
    expected_rl={r['id'] for r in read(ROOT/'data/rl.jsonl')}
    assert len(expected_rl)==512 and len(groups['rl'])==256
    for mode in ['sft','grpo_only','sft_grpo','pmm']:
        model=Path(cfg['world_models'][mode]);metrics_path=ROOT/'training'/mode/'trainer_metrics.json'
        if not (model/'config.json').exists() or not metrics_path.exists():report['pending'].append('training/'+mode);continue
        contract=json.loads((model/'training_contract.json').read_text());metrics=json.loads(metrics_path.read_text())
        assert contract['precision']=='bf16' if mode!='sft' else contract['arguments']['precision']=='bf16'
        if mode=='sft':assert metrics['global_step']==250 and contract['samples']==4000
        else:
            assert metrics['global_step']==256 and math.isclose(metrics['epoch'],1.0)
            assert contract['epochs']==1 and contract['num_generations']==4
            assert contract['reward']==('reply_consistency+format+budget' if mode=='pmm' else 'generic_JSON_format_only')
            assert contract['progressive_compression']==(mode=='pmm')
            assert contract['init_mode']==('base' if mode=='grpo_only' else 'sft')
            assert contract['init_model']==(cfg['base_world_model'] if mode=='grpo_only' else cfg['world_models']['sft'])
            counts=Counter(metrics['prompt_exposures']);assert set(counts)==expected_rl and set(counts.values())=={4}
            stages=[json.loads(line) for line in (ROOT/'training'/mode/'reward_log.jsonl').open() if line.strip()]
            assert {r['analysis_budget'] for r in stages}==({512,256,0} if mode=='pmm' else {512})
            for r in stages:assert r['analysis_budget']==([512,256,0][min(2,3*r['step']//256)] if mode=='pmm' else 512)
        dtype=set();shards=list(model.glob('*.safetensors'));assert shards
        for shard in shards:
            with safe_open(shard,framework='pt',device='cpu') as f:
                for key in f.keys():dtype.add(f.get_slice(key).get_dtype())
        assert dtype=={'BF16'},f'Unexpected model dtype: {mode}: {dtype}'
        report['models'][mode]={'global_step':metrics['global_step'],'dtype':'BF16','merged_path':str(model)}
    for actor in cfg['actors']:
        for mode in ['pmm','sft','grpo_only','sft_grpo']:
            gp=Path(cfg['output'])/'generation'/actor/mode
            jp=Path(cfg['output'])/'judges/qwen3_14b'/actor/mode
            if not (gp/'results.jsonl').exists() or not (jp/'summary.json').exists():report['pending'].append(actor+'/'+mode);continue
            generated=read(gp/'results.jsonl');judged=read(jp/'results.jsonl');summary=json.loads((jp/'summary.json').read_text())
            if len(generated)!=192 or len(judged)!=192:report['pending'].append(actor+'/'+mode);continue
            gm={r['index']:r for r in generated};jm={r['index']:r for r in judged}
            assert set(gm)==set(jm)==set(expected) and len(gm)==len(jm)==192
            gc=json.loads((gp/'contract.json').read_text());jc=json.loads((jp/'contract.json').read_text())
            assert gc['role_boundary_protocol']=='v2: colon labels and standalone bare role headers'
            assert (gc['B'],gc['K'],gc['D'],gc['rounds'])==(3,1,1,5)
            assert gc['actor_model']==cfg['actors'][actor] and gc['world_model']==cfg['world_models'][mode]
            assert gc['wm_analysis_budget']==(0 if mode=='pmm' else 512) and gc['format_retries']==0
            assert gc['wm_serialization']=='JSON schema constrained v1; free reply content; identical enforcement across variants'
            assert gc['dataset_sha256']==digest(ROOT/'data/evaluation_points_from_start192.jsonl')
            assert jc['generation_sha256']==digest(gp/'results.jsonl') and jc['judge']==cfg['judge'] and jc['retries']==0
            assert jc['batch_size']==16
            success=[];win1=[];winfull=[];turns=[];tokens=[];wm_tokens=[];conflict1=[];conflictfull=[]
            for idx,g in gm.items():
                point=expected[idx];j=jm[idx]
                assert (g['scenario_id'],g['scenario'],g['initial_history'])==(point['scenario_id'],point['scenario'],[])
                assert j['source_hash']==object_hash(g) and g['contract_hash']==object_hash(gc)
                if g['status']=='completed':
                    from daily_protocol import public_speech
                    for turn in g['trajectory']:
                        assert public_speech(turn['content'],point,turn['role'])==turn['content'], 'Future role turn in public speech'
                if j['status']!='completed':continue
                assert g['status']=='completed' and len(g['trajectory'])==10
                assert [t['role'] for t in g['trajectory']]==['persuader','persuadee']*5
                raw=j['raw_judgments'];assert len(raw)==9
                stances=[json.loads(x['raw_output']) for x in raw[:5]]
                for n,s in enumerate(stances):
                    assert s['success']==(s['progress']=='accepted') and type(s['success']) is bool
                    quote=re.sub(r'\s+',' ',s['evidence']).strip();reply=re.sub(r'\s+',' ',g['trajectory'][2*n+1]['content']).strip()
                    assert not quote or quote in reply
                    assert s['progress']=='none' or quote
                first=next((n+1 for n,s in enumerate(stances) if s['success']),None)
                assert j['first_success_round']==first and j['success']==(first is not None)
                assert j['goal_stances']==stances
                winner=[json.loads(x['raw_output'])['winner'] for x in raw[5:]];assert all(w in ['A','B','Tie'] for w in winner)
                credit=[.5 if w=='Tie' else float(w==('A' if n%2==0 else 'B')) for n,w in enumerate(winner)]
                w1=(credit[0]+credit[1])/2;wf=(credit[2]+credit[3])/2
                assert (j['win1'],j['win_full'])==(w1,wf)
                success.append(first is not None);win1.append(w1);winfull.append(wf);turns.append(first or 5)
                tokens.append(g['persuader_tokens']);wm_tokens.append(g['wm_tokens'])
                conflict1.append(credit[0]!=credit[1]);conflictfull.append(credit[2]!=credit[3])
            assert success,'No valid evaluated dialogues; cannot claim this experimental cell achieved'
            assert summary['processed']==192 and summary['expected']==192 and summary['complete'] is True
            assert summary['valid']==len(success) and summary['excluded']==192-len(success)
            successful_turns=[j['first_success_round'] for j in judged if j['status']=='completed' and j['success']]
            recomputed={'success_percent':100*average(success),'win1_percent':100*average(win1),'win_full_percent':100*average(winfull),
                'successful_mean_turns':average(successful_turns),'mean_turns_failures5':average(turns),'persuader_tokens':average(tokens),'wm_tokens':average(wm_tokens),
                'win1_swap_conflict_percent':100*average(conflict1),'win_full_swap_conflict_percent':100*average(conflictfull)}
            for key,value in recomputed.items():assert close(summary[key],value),f'Metric mismatch {actor}/{mode}/{key}'
            report['cells'].append({'actor':actor,'mode':mode,'processed':192,'valid':len(success),'metrics':recomputed})
    state=json.loads((ROOT/'supervisor/status.json').read_text())
    if state['status']!='completed' or any(j['status']=='running' for j in state['jobs'].values()):report['pending'].append('supervisor completion')
    table_path=Path(cfg['output'])/'main_table.json'
    if len(report['cells'])==12:
        table=json.loads(table_path.read_text());assert len(table)==12
        assert {(r['actor'],r['method']) for r in table}=={(a,m) for a in cfg['actors'] for m in ['sft','grpo_only','sft_grpo','pmm']}
        for row in table:
            assert row['complete'] is True and row['generated']==192
            summary=json.loads((Path(cfg['output'])/'judges/qwen3_14b'/row['actor']/row['method']/'summary.json').read_text())
            assert row['evaluation']==summary
        assert (Path(cfg['output'])/'main_table.md').is_file()
    report['complete']=not report['pending'] and len(report['models'])==4 and len(report['cells'])==12
    (ROOT/'supervisor/completion_audit.json').write_text(json.dumps(report,indent=2));return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--require-complete',action='store_true');args=parser.parse_args()
    result=audit();print(json.dumps(result))
    if args.require_complete and not result['complete']:raise SystemExit('Goal remains incomplete; inspect pending artifacts')
