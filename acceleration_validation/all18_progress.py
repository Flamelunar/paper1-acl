"""Publish all eighteen cells from raw ledgers, without changing experiments."""
import argparse
import collections
import csv
import fcntl
import hashlib
import io
import json
from pathlib import Path
import time

BASE = Path('/app/hzj/liujianjian/ljj-1-paper')
PROJECT = BASE / 'AAAIpersuasion-codedata'
ROOTS = [BASE / 'AAAI_single_step_priority_v11_20261007_eval169',
         BASE / 'AAAI_remaining_baselines_v12_20261007_eval169']
OUT = BASE / 'AAAI_all18_progress_20261007'
METHODS = ['zero_shot', 'sft', 'ma2p', 'grpo_only', 'sft_grpo', 'ours']
BACKBONES = ['qwen25', 'llama31', 'gemma2']
LABELS = {'zero_shot': 'Zero-shot', 'sft': 'SFT', 'ma2p': 'MA²P',
          'grpo_only': 'GRPO-only', 'sft_grpo': 'SFT+GRPO', 'ours': 'PMM'}

def atomic(path, content):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(content, encoding='utf-8')
    temporary.replace(path)

def ledger(path):
    if not path.exists():
        return []
    rows = []
    with path.open('rb') as handle:
        for line in handle:
            if not line.endswith(b'\n'):
                break
            row = json.loads(line)
            rows.append({key: row.get(key) for key in (
                'episode_id', 'scenario_id', 'status', 'metrics',
                'initial_history_length', 'generation_metrics')})
    return rows

def process_live(state):
    pid = state.get('pid')
    if not pid:
        return False
    path = Path(f'/proc/{pid}/cmdline')
    try:
        command = [part.decode() for part in path.read_bytes().split(b'\0') if part]
    except FileNotFoundError:
        return False
    return command == state.get('argv')

def training_status(backbone, method):
    if method in ('zero_shot', 'ma2p'):
        return 'not_required'
    if method == 'ours':
        checkpoint = PROJECT / f'runs/main_v1/{backbone}/compact_merged'
    else:
        variant = 'structured_strategy' if method == 'sft' else method
        checkpoint = PROJECT / f'runs/main_strategy_baselines_v4_20261007/{backbone}/{variant}_merged'
    if (checkpoint / 'training_contract.json').exists() and any(checkpoint.glob('*.safetensors')):
        return 'weights_ready'
    name = f'{backbone}-{method}-grpo'
    paths = [ROOTS[1] / 'supervisor/train_status.json',
             BASE / 'AAAI_training_grpo_scene1000_20261007/supervisor/train_status.json']
    for path in paths:
        if path.exists():
            state = json.loads(path.read_text()).get('jobs', {}).get(name)
            if state and process_live(state):
                return 'running'
    return 'pending'

def publish():
    source = PROJECT / 'data/eval/CToMPersu_top5_balanced_169_fresh_independent_seed20261007169.json'
    data = json.loads(source.read_text())
    ids = {str(item['id']) for item in data}
    assert len(ids) == len(data) == 169
    assert all(item['initial_history'] == [] for item in data)
    rows = []
    for backbone in BACKBONES:
        for method in METHODS:
            root = ROOTS[0 if method in ('zero_shot', 'ours') else 1]
            generated = ledger(root / f'generation/{backbone}/{method}/repeat-0/results.jsonl')
            judged = ledger(root / f'judges/qwen3_14b/{backbone}/{method}/repeat-0/results.jsonl')
            for records in (generated, judged):
                observed = [row['scenario_id'] for row in records]
                assert len(observed) == len(set(observed))
                assert set(observed) <= ids
            assert all(row['initial_history_length'] == 0 for row in generated)
            assert {row['scenario_id'] for row in judged} <= {row['scenario_id'] for row in generated}
            valid = [row for row in judged if row['status'] == 'completed']
            failures = sum(row['status'] not in ('completed', 'excluded') for row in generated + judged)
            success = [row for row in valid if row['metrics']['strict_success']]
            def percent(metric):
                return 100 * sum(row['metrics'][metric]['win_credit'] for row in valid) / len(valid) if valid else None
            tokens = [row['generation_metrics'].get('persuader_total_output_tokens') for row in valid]
            if valid:
                assert all(token is not None for token in tokens), 'Missing total Persuader token cost'
            complete = len(generated) == len(judged) == 169 and failures == 0
            rows.append({
                'backbone': backbone, 'method': LABELS[method], 'method_id': method,
                'training': training_status(backbone, method),
                'generated': len(generated), 'generation_valid': sum(row['status'] == 'completed' for row in generated),
                'generation_excluded': sum(row['status'] == 'excluded' for row in generated),
                'judged': len(judged), 'valid_denominator': len(valid),
                'judge_excluded': sum(row['status'] == 'excluded' for row in judged),
                'technical_failure_records': failures,
                'qwen_success_percent': 100 * len(success) / len(valid) if valid else None,
                'qwen_win1_percent': percent('win1'), 'qwen_win_full_percent': percent('win_full'),
                'qwen_success_average_round': sum(row['metrics']['success_round'] for row in success) / len(success) if success else None,
                'gpt_success_percent': None, 'gpt_win1_percent': None,
                'gpt_win_full_percent': None, 'gpt_success_average_round': None,
                'persuader_total_output_tokens_per_dialogue': sum(tokens) / len(tokens) if tokens else None,
                'evaluation_status': 'complete' if complete else 'partial' if judged else 'pending',
                'wm_interface': 'reply_forecast' if method in ('zero_shot', 'ours') else 'strategy',
                'results_root': str(root),
            })
    report = {
        'updated_at': time.time(), 'status': 'qwen_complete_gpt_deferred' if all(row['evaluation_status'] == 'complete' for row in rows) else 'partial',
        'scenarios_per_cell': 169, 'planned_cells': 18, 'planned_dialogues': 3042,
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'rows': rows,
        'notes': ['Partial metrics use valid judged dialogues only. Parse failures are excluded without retries.',
                  'GPT-6-Luna evaluation is deferred; empty fields are unknown, not zero.',
                  'v11 forecast methods and v12 strategy baselines differ in interface and call budgets; not a compression-only ablation.',
                  'Persuader tokens include all proposals and final utterances, averaged over valid judged dialogues.'],
    }
    atomic(OUT / 'all18_progress.json', json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(OUT / 'all18_progress.csv', '\ufeff' + buffer.getvalue())
    def display(value):
        return '—' if value is None else f'{value:.2f}'
    lines = ['All 18 experiments — partial results', '',
             '| Backbone | Method | Training | Generated /169 | Valid judged | Success % | Win@1 % | Win-Full % | Success rounds | Persuader output tokens |',
             '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        values = [row['backbone'], row['method'], row['training'], str(row['generated']), str(row['valid_denominator'])]
        values += [display(row[key]) for key in ('qwen_success_percent', 'qwen_win1_percent', 'qwen_win_full_percent',
                                                 'qwen_success_average_round', 'persuader_total_output_tokens_per_dialogue')]
        lines.append('| ' + ' | '.join(values) + ' |')
    lines += ['', *report['notes'], '']
    atomic(OUT / 'all18_progress.md', '\n'.join(lines))
    print(json.dumps({'status': report['status'], 'generated': sum(row['generated'] for row in rows),
                      'complete_cells': sum(row['evaluation_status'] == 'complete' for row in rows)}), flush=True)
    return report['status'] != 'partial'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--follow', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'publisher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            done = publish()
            if done or not args.follow:
                break
            time.sleep(60)

if __name__ == '__main__':
    main()
