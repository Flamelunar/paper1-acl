"""Record denominator losses separately from inference failures."""
import collections
import json
import time
from pathlib import Path

root = Path('/app/hzj/liujianjian/ljj-1-paper/AAAI_single_step_priority_v11_20261007_eval169')
report = {'updated_at': time.time(), 'cells': []}
for path in sorted(root.glob('generation/*/*/repeat-0/results.jsonl')):
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    rows = [json.loads(line) for line in lines if line.endswith(b'\n')]
    excluded = [row for row in rows if row['status'] == 'excluded']
    stages = collections.Counter()
    reasons = collections.Counter()
    for row in excluded:
        reason = row.get('error') or row.get('exclusion_reason', 'unrecorded')
        reasons[reason] += 1
        role = next((role for role in ('persuader', 'persuadee', 'world_model', 'judge', 'scorer')
                     if f'Invalid {role} output' in reason), 'other')
        stages[role] += 1
    report['cells'].append({
        'backbone': path.parents[2].name, 'method': path.parents[1].name,
        'processed': len(rows), 'statuses': dict(collections.Counter(row['status'] for row in rows)),
        'exclusion_percent': 100 * len(excluded) / len(rows) if rows else None,
        'excluded_output_role': dict(stages), 'exclusion_reasons': dict(reasons),
        'technical_failure_count': sum(row['status'] not in ('completed', 'excluded') for row in rows),
    })
target = root.parent / 'acceleration_validation/exclusion_summary_v11.json'
target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
for row in report['cells']:
    print(json.dumps({k: v for k, v in row.items() if k != 'exclusion_reasons'}, ensure_ascii=False))
