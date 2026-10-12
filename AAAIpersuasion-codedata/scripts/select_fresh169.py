"""Seeded independent scenarios; never select by model scores or outcomes."""
import hashlib
import json
from collections import defaultdict, Counter
from copy import deepcopy
from pathlib import Path
import random
import sys

ROOT = Path('/app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata')
sys.path.insert(0, str(ROOT))
from utils.build_trajectory_data import _scenario_id

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    source = Path('/app/hzj/liujianjian/ljj-1-paper/persuasion_old/data/raw/CToMPersu.json')
    training = ROOT / 'data/revision_strategy_baselines_v3_20261007'
    excluded_groups = set()
    audits = {}
    for split in ('train', 'validation', 'test'):
        path = training / f'structured_strategy_{split}.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        groups = {r['group_id'] for r in rows}
        excluded_groups.update(groups)
        audits[split] = {'sha256': digest(path), 'turn_records': len(rows), 'dialogue_groups': len(groups), 'overlap': 0}
    old_paths = sorted((ROOT / 'data/eval').glob('CToMPersu_top5_balanced_*.json'))
    old_audit = []
    for path in old_paths:
        if '.manifest.' in path.name or '_169_' in path.name: continue
        rows = json.loads(path.read_text())
        if not isinstance(rows, list): continue
        excluded_groups.update(_scenario_id(r['scenario']) for r in rows)
        old_audit.append({'path': str(path), 'sha256': digest(path), 'count': len(rows), 'overlap': 0})
    pools = defaultdict(list)
    domains = ['Business', 'Career', 'Education', 'Lifestyle', 'Technology']
    seen = set()
    for index, original in enumerate(json.loads(source.read_text())):
        scenario = original.get('scenario', {})
        if not all(isinstance(scenario.get(k), str) and scenario[k].strip() for k in ('background','goal','persuader','persuadee')): continue
        group = _scenario_id(scenario)
        if group in excluded_groups or group in seen: continue
        dialog = original.get('dialog')
        if not isinstance(dialog, list) or len(dialog) not in (6,8): continue
        valid = all(isinstance(t, str) and ':' in t and t.split(':',1)[0].strip().lower() == ('persuader' if i % 2 == 0 else 'persuadee') and t.split(':',1)[1].strip() for i,t in enumerate(dialog))
        if not valid: continue
        domain = next((d for d in scenario.get('domain', []) if d in domains), None)
        if domain is None: continue
        seen.add(group)
        row = deepcopy(original)
        row.update(id=f'ctompersu_{index:05d}', cross_domain_source_index=index, cross_domain_primary_domain=domain, initial_history=[])
        pools[domain].append(row)
    seed = 20261007169
    rng = random.Random(seed)
    remainder = domains[:]
    rng.shuffle(remainder)
    quotas = {d: 33 + int(d in remainder[:4]) for d in domains}
    selected = []
    for domain in domains:
        selected.extend(rng.sample(pools[domain], quotas[domain]))
    rng.shuffle(selected)
    assert len(selected) == 169
    assert len({_scenario_id(r['scenario']) for r in selected}) == 169
    assert not ({_scenario_id(r['scenario']) for r in selected} & excluded_groups)
    output = ROOT / 'data/eval/CToMPersu_top5_balanced_169_fresh_independent_seed20261007169.json'
    text = json.dumps(selected, ensure_ascii=False, indent=2) + '\n'
    if output.exists() and output.read_text() != text: raise ValueError('Frozen dataset differs')
    output.write_text(text, encoding='utf-8')
    manifest = dict(count=169, seed=seed, source=str(source), source_sha256=digest(source), output_sha256=digest(output),
                    domain_quotas=quotas, candidate_counts={d:len(pools[d]) for d in domains},
                    training_split_audit=audits, previous_evaluation_exclusions=old_audit,
                    sampling='uniform seeded sampling by domain, no outcome-based filtering',
                    initial_history_policy='empty, generate from scratch', reference_policy='complete original 3/4-round dialogue offline only',
                    ordered_scenario_ids=[r['id'] for r in selected])
    output.with_suffix('.manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k != 'ordered_scenario_ids'}, ensure_ascii=False,indent=2))

if __name__ == '__main__': main()
