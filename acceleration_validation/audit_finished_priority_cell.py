"""Audit and summarize one completed priority cell without editing frozen code."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--backbone', required=True, choices=['qwen25', 'llama31', 'gemma2'])
parser.add_argument('--method', required=True, choices=['zero_shot', 'ours'])
args = parser.parse_args()
ROOT = Path('/app/hzj/liujianjian/ljj-1-paper')
PROJECT = ROOT / 'AAAIpersuasion-codedata'
OUT = ROOT / 'AAAI_single_step_priority_v11_20261007_eval169'
SOURCE = PROJECT / 'data/eval/CToMPersu_top5_balanced_169_fresh_independent_seed20261007169.json'
source_bytes = SOURCE.read_bytes()
source = json.loads(source_bytes)
expected = {str(row['id']) for row in source}
assert len(source) == len(expected) == 169
assert all(row['initial_history'] == [] for row in source)
paths = [OUT / parent / args.backbone / args.method / 'repeat-0/results.jsonl' for parent in ['generation', 'judges/qwen3_14b']]
ledgers = []
for path in paths:
    raw = path.read_bytes()
    assert raw.endswith(b'\n'), ('unfinished ledger write', str(path))
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(rows) == 169, ('cell is not complete', str(path), len(rows))
    assert {str(row['scenario_id']) for row in rows} == expected
    assert len({row['episode_id'] for row in rows}) == 169
    assert all(row['status'] in ['completed', 'excluded'] for row in rows)
    ledgers.append(rows)
generation, judgments = ledgers
assert all(row['initial_history_length'] == 0 for row in generation)
assert {row['episode_id'] for row in judgments} == {row['episode_id'] for row in generation}
gen_by_id = {row['episode_id']: row for row in generation}
assert all(row['status'] == 'excluded' for row in judgments if gen_by_id[row['episode_id']]['status'] == 'excluded')
manifest = json.loads((OUT / 'supervisor/cell_manifests' / f'{args.backbone}-{args.method}-r0.json').read_text())
wm = manifest['models']['world_model']
bases = {'qwen25': '/app/hzj/models/Qwen2.5-7B-Instruct', 'llama31': '/app/hzj/models/Meta-Llama-3.1-8B-Instruct', 'gemma2': '/app/hzj/models/gemma-2-9b'}
expected_model = Path(bases[args.backbone]) if args.method == 'zero_shot' else PROJECT / 'runs/main_v1' / args.backbone / 'compact_merged'
actual_model = Path(wm['path'])
if not actual_model.is_absolute():
    actual_model = PROJECT / actual_model
assert actual_model.resolve() == expected_model.resolve(), ('wrong world model', wm['path'])
assert wm['dtype'] == 'bf16'
valid = [row for row in judgments if row['status'] == 'completed']
# Zero valid judgments is an auditable coverage outcome, not a zero score.
successes = sum(bool(row['metrics']['strict_success']) for row in valid)
report = {'audit_passed': True, 'backbone': args.backbone, 'method': args.method, 'source_count': 169, 'source_sha256': hashlib.sha256(source_bytes).hexdigest(), 'source_ids_complete': True, 'initial_history_empty': True, 'world_model': str(actual_model), 'precision': wm['dtype'], 'generation_status': dict(collections.Counter(row['status'] for row in generation)), 'judge_status': dict(collections.Counter(row['status'] for row in judgments)), 'successes': successes, 'valid_denominator': len(valid), 'success_percent': 100 * successes / len(valid) if valid else None, 'ledger_sha256': {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
target = ROOT / 'acceleration_validation' / f'{args.backbone}_{args.method}169_completion_audit.json'
target.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
