"""Audit a finished cell without changing the running experiment."""
import collections
import hashlib
import json
from pathlib import Path

BASE = Path('/app/hzj/liujianjian/ljj-1-paper')
OUT = BASE / 'AAAI_single_step_priority_v11_20261007_eval169'
SOURCE = BASE / 'AAAIpersuasion-codedata/data/eval/CToMPersu_top5_balanced_169_fresh_independent_seed20261007169.json'

def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

data = json.loads(SOURCE.read_text())
expected = {str(item['id']) for item in data}
assert len(data) == len(expected) == 169
assert all(item['initial_history'] == [] for item in data)
gen_path = OUT / 'generation/llama31/zero_shot/repeat-0/results.jsonl'
judge_path = OUT / 'judges/qwen3_14b/llama31/zero_shot/repeat-0/results.jsonl'
generation, judgments = records(gen_path), records(judge_path)
for rows in (generation, judgments):
    assert len(rows) == 169
    assert {row['scenario_id'] for row in rows} == expected
    assert len({row['episode_id'] for row in rows}) == 169
    assert all(row['status'] in ('completed', 'excluded') for row in rows)
assert all(row['initial_history_length'] == 0 for row in generation)
manifest = json.loads((OUT / 'supervisor/cell_manifests/llama31-zero_shot-r0.json').read_text())
wm = manifest['models']['world_model']
assert wm['path'] == '/app/hzj/models/Meta-Llama-3.1-8B-Instruct'
assert wm['dtype'] == 'bf16'
valid = [row for row in judgments if row['status'] == 'completed']
successes = sum(bool(row['metrics']['strict_success']) for row in valid)
report = {
    'cell': 'llama31/zero_shot', 'audit_passed': True,
    'scenario_count': 169, 'unique_ids_match_source': True,
    'initial_history_empty': True, 'world_model': wm['path'],
    'precision': wm['dtype'],
    'generation_status': dict(collections.Counter(row['status'] for row in generation)),
    'evaluation_status': dict(collections.Counter(row['status'] for row in judgments)),
    'successes': successes, 'valid_denominator': len(valid),
    'success_percent': 100 * successes / len(valid),
    'sha256': {str(path.relative_to(OUT)): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in (gen_path, judge_path)},
    'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
}
target = BASE / 'acceleration_validation/llama_zero_shot169_completion_audit.json'
target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(report, ensure_ascii=False, indent=2))
