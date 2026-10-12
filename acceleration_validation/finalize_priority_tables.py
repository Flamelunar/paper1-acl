"""Verify and render the six priority cells after their supervisor finishes.

Lives outside the frozen project; does not change inference or evaluation.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

def read_json_retry(path):
    for attempt in range(10):
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            if attempt == 9:
                raise
            time.sleep(0.2)

BASE = Path('/app/hzj/liujianjian/ljj-1-paper')
PROJECT = BASE / 'AAAIpersuasion-codedata'
OUT = BASE / 'AAAI_single_step_priority_v11_20261007_eval169'
CONFIG = PROJECT / 'configs/main_experiment_single_step_priority_v11_20261007_eval169.json'
AUDIT = BASE / 'acceleration_validation/priority_finalization_status.json'

def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def publish(**fields):
    payload = {'time': time.time(), 'scope': 'six priority cells; Qwen3-14B judge', **fields}
    temporary = AUDIT.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(AUDIT)

def audit_completed():
    cfg = json.loads(CONFIG.read_text())
    source = PROJECT / cfg['data']['eval']
    data = json.loads(source.read_text())
    ids = {str(item['id']) for item in data}
    assert len(data) == len(ids) == cfg['data']['expected_eval_items'] == 169
    assert all(item['initial_history'] == [] for item in data)
    main = json.loads((OUT / 'tables/main_tables.json').read_text())
    assert main['status'] in ('complete', 'incomplete')
    for row in main['main_table']:
        assert row['metric_complete'] or (row['valid_denominator'] == 0 and row['excluded_parse_failures'] == 169 and row['unknown_episodes'] == 0 and row['success_percent'] is None)
    index = {(row['judge'], row['backbone'], row['method']): row for row in main['main_table']}
    expected = {(judge, backbone, method) for judge in cfg['judges']
                for backbone in cfg['backbones'] for method in cfg['methods']}
    assert set(index) == expected and len(expected) == 6
    cells = []
    for judge, backbone, method in sorted(expected):
        genpath = OUT / f'generation/{backbone}/{method}/repeat-0/results.jsonl'
        judpath = OUT / f'judges/{judge}/{backbone}/{method}/repeat-0/results.jsonl'
        generated, judged = read_rows(genpath), read_rows(judpath)
        for rows in (generated, judged):
            assert len(rows) == 169
            assert {row['scenario_id'] for row in rows} == ids
            assert len({row['episode_id'] for row in rows}) == 169
            assert all(row['status'] in ('completed', 'excluded') for row in rows)
        assert all(row['initial_history_length'] == 0 for row in generated)
        valid = [row for row in judged if row['status'] == 'completed']
        excluded = len(judged) - len(valid)
        successes = sum(bool(row['metrics']['strict_success']) for row in valid)
        table = index[judge, backbone, method]
        assert table['valid_denominator'] == len(valid)
        assert table['excluded_parse_failures'] == excluded
        assert table['unknown_episodes'] == 0
        rate = 100 * successes / len(valid) if valid else None
        assert rate is None and table['success_percent'] is None or (
            rate is not None and abs(rate - table['success_percent']) < 1e-8)
        cells.append({'judge': judge, 'backbone': backbone, 'method': method,
                      'valid': len(valid), 'excluded': excluded, 'successes': successes,
                      'source_hashes': {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in (genpath, judpath)}})
    return cfg, main, cells

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    status_path = OUT / 'supervisor/parallel_status.json'
    state = read_json_retry(status_path)
    if args.check_only:
        print(json.dumps({'supervisor_status': state['status'],
                          'failed_jobs': state.get('failed_jobs'),
                          'ready_to_finalize': state['status'] == 'completed'}))
        return
    while state['status'] != 'completed':
        amendment_path = OUT / 'supervisor/bf16_scheduler_amendment.json'
        handles = read_json_retry(amendment_path) if amendment_path.exists() else {}
        supervisor_pid = handles.get('supervisor_pid', 4138756)
        command_path = Path(f'/proc/{supervisor_pid}/cmdline')
        if not command_path.exists():
            raise RuntimeError('Generation supervisor ended before recording successful completion')
        command = command_path.read_bytes().split(b'\0')
        allowed = [b'scripts/parallel_shared_supervisor.py',
                   str(BASE / 'acceleration_validation/supervise_bf16_memory.py').encode(),
                   str(BASE / 'acceleration_validation/priority_backfill_supervisor.py').encode()]
        assert any(script in command for script in allowed)
        assert str(CONFIG).encode() in command
        if state.get('failed_jobs'):
            raise RuntimeError(f"Supervisor reports failed jobs: {state['failed_jobs']}")
        publish(status='waiting_for_six_cells', supervisor_pid=supervisor_pid)
        time.sleep(60)
        state = read_json_retry(status_path)
    cfg, report, cells = audit_completed()
    sys.path.insert(0, str(PROJECT))
    import paper_table_figures
    paper_table_figures.METHODS = tuple(cfg['methods'])
    plan = json.loads((PROJECT / cfg['plan_path']).read_text())
    paper_table_figures.render_paper_figures(report, plan, OUT / 'tables')
    for extension in ('png', 'pdf', 'svg'):
        source = OUT / f'tables/main_metric_table.{extension}'
        (OUT / f'tables/main_results.{extension}').write_bytes(source.read_bytes())
    publish(status='complete', verified_cells=cells, methods=list(cfg['methods']),
            metrics_unchanged=True, deferred_judges=list(cfg.get('deferred_judges', {})))
    print('Six priority cells verified; configured-method table artifacts ready.', flush=True)

if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        publish(status='failed', error=f'{type(error).__name__}: {error}')
        raise
