"""Verify current raw ledgers against the frozen fresh 169-scenario source."""
from pathlib import Path
import json
import hashlib
import time

ROOT = Path('/app/hzj/liujianjian/ljj-1-paper')
SOURCE = ROOT / 'AAAIpersuasion-codedata/data/eval/CToMPersu_top5_balanced_169_fresh_independent_seed20261007169.json'
raw = SOURCE.read_bytes()
source = json.loads(raw)
expected = {str(row['id']) for row in source}
assert len(source) == len(expected) == 169
assert all(row['initial_history'] == [] for row in source)
report = {'checked_at': time.time(), 'source_sha256': hashlib.sha256(raw).hexdigest(), 'source_count': 169, 'cells': []}
for profile, methods in [('AAAI_single_step_priority_v11_20261007_eval169', ['zero_shot', 'ours']), ('AAAI_remaining_baselines_v12_20261007_eval169', ['sft', 'ma2p', 'grpo_only', 'sft_grpo'])]:
    for backbone in ['qwen25', 'llama31', 'gemma2']:
        for method in methods:
            cell = {'backbone': backbone, 'method': method}
            generation_ids = set()
            for kind, parent in [('generation', 'generation'), ('judge', 'judges/qwen3_14b')]:
                path = ROOT / profile / parent / backbone / method / 'repeat-0/results.jsonl'
                if not path.is_file():
                    cell[kind] = {'count': 0, 'exists': False}
                    continue
                snapshot = path.read_bytes()
                lines = snapshot.splitlines(keepends=True)
                trailing_partial = bool(lines and not lines[-1].endswith(b'\n'))
                if trailing_partial:
                    lines = lines[:-1]
                rows = [json.loads(line) for line in lines if line.strip()]
                ids = [str(row['scenario_id']) for row in rows]
                assert len(ids) == len(set(ids)), (backbone, method, kind, 'duplicate scenario')
                assert set(ids) <= expected, (backbone, method, kind, 'foreign scenario')
                assert len({row['episode_id'] for row in rows}) == len(rows), (backbone, method, kind, 'duplicate episode')
                if kind == 'generation':
                    assert all(row['initial_history_length'] == 0 for row in rows)
                    generation_ids = set(ids)
                else:
                    assert set(ids) <= generation_ids, (backbone, method, 'judge without generation')
                cell[kind] = {'count': len(rows), 'exists': True, 'complete_source_coverage': set(ids) == expected, 'trailing_partial_line': trailing_partial, 'snapshot_sha256': hashlib.sha256(snapshot).hexdigest()}
            report['cells'].append(cell)
report['audit_passed'] = True
target = ROOT / 'acceleration_validation/live169_coverage_audit.json'
target.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
