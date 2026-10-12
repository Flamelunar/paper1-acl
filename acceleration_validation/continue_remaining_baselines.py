"""Queue the remaining twelve cells after the six priority cells finish.

Preserves existing weights and processes. Does not retrain prediction PMM.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import fcntl

BASE = Path('/app/hzj/liujianjian/ljj-1-paper')
PROJECT = BASE / 'AAAIpersuasion-codedata'
sys.path.insert(0, str(PROJECT))
from run_main_experiment import build_plan
from scripts.train_parallel_supervisor import finished_checkpoint, process_argv
from utils.artifacts import hash_object, write_json

CONFIG = PROJECT / 'configs/main_experiment_remaining_baselines_v12_20261007_eval169.json'
OUT = BASE / 'AAAI_remaining_baselines_v12_20261007_eval169'
CONTROL = OUT / 'continuation'
OLD_TRAIN = BASE / 'AAAI_training_grpo_scene1000_20261007/supervisor/train_status.json'

def prepare():
    cfg = copy.deepcopy(json.loads((PROJECT / 'configs/main_experiment_strategy_v7_20261007_eval169shared.json').read_text()))
    cfg.update(protocol_version='remaining_strategy_baselines_v12_eval169_no_retry',
               methods=['sft', 'ma2p', 'grpo_only', 'sft_grpo'],
               outputs_root=str(OUT), world_model_mode='strategy', streaming_judges=True,
               model_manifest='artifacts/models_remaining_baselines_v12_eval169.json',
               plan_path='artifacts/remaining_baselines_v12_eval169.json',
               training_supervisor_root=str(OUT))
    cfg['training'].update(skip_pmm_training=True, grpo_units='epochs', grpo_epochs=1,
                           grpo_output_suffix='_scene1000_20261007')
    cfg['data'].update(grpo_train_file='data/revision_strategy_baselines_v3_20261007/structured_strategy_grpo_train_scene1000_seed20261007.jsonl',
                       grpo_subset_manifest='data/revision_strategy_baselines_v3_20261007/structured_strategy_grpo_train_scene1000_seed20261007.manifest.json')
    cfg['inference'].update(structural_retry_limit=0, factual_retry_limit=0,
                            episode_failure_retries=0, parse_retry_limit=0)
    cfg['evaluation']['scope'] = 'core_success_win1_winfull_success_round_tokens'
    cfg['priority_generation_order'] = [f'{backbone}-{method}-r0'
        for method in cfg['methods'] for backbone in cfg['backbones']]
    if CONFIG.exists():
        assert json.loads(CONFIG.read_text()) == cfg, 'Existing continuation configuration changed'
    else:
        write_json(CONFIG, cfg)
    plan = build_plan(cfg, CONFIG, PROJECT / cfg['plan_path'])
    assert len(plan['cells']) == 12
    training = {job['name']: job for job in plan['jobs'] if job['phase'] == 'train'}
    assert len(training) == 9
    assert not any('pmm' in name for name in training)
    for name, job in training.items():
        if name.endswith('-grpo'):
            argv = job['argv']
            assert argv[argv.index('--epochs') + 1] == '1'
            assert argv[argv.index('--max-completion-length') + 1] == '512'
            assert argv[argv.index('--num-generations') + 1] == '8'
            assert argv[argv.index('--precision') + 1] == 'bf16'
            assert 'scene1000' in argv[argv.index('--train-file') + 1]
    source = json.loads((PROJECT / cfg['data']['eval']).read_text())
    assert len(source) == 169 and all(item['initial_history'] == [] for item in source)
    old = json.loads(OLD_TRAIN.read_text())
    for name, state in old['jobs'].items():
        if state['status'] == 'running':
            assert name in training and state['argv'] == training[name]['argv']
    write_json(PROJECT / cfg['plan_path'], plan)
    CONTROL.mkdir(parents=True, exist_ok=True)
    write_json(CONTROL / 'plan_validation.json', {
        'passed': True, 'cells': 12, 'training_jobs': 9, 'pmm_retraining': False,
        'scenario_count': 169, 'methods': cfg['methods'], 'precision': 'bf16',
        'configuration_hash': hash_object(cfg),
        'comparison_note': 'Remaining baselines use their original strategy interface; v11 Zero-shot/PMM use reply forecasts. Budgets differ; this is not a compression-only ablation.'})
    return cfg, training

def start(name, argv):
    with (CONTROL / (name + '.log')).open('a') as log:
        child = subprocess.Popen(argv, cwd=PROJECT, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0,1', 'PYTHONUNBUFFERED': '1'})
    return {'pid': child.pid, 'argv': argv}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    cfg, training = prepare()
    if args.prepare_only:
        print('Validated: 12 remaining cells; no PMM retraining; 169 scenarios; BF16.', flush=True)
        return
    lock = (CONTROL / 'driver.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    driver_path = CONTROL / 'driver_status.json'
    if driver_path.exists():
        previous = json.loads(driver_path.read_text())
        if previous.get('children'):
            raise RuntimeError('Continuation children already launched; inspect their handles before restarting')
    while True:
        amendment_path = BASE / 'AAAI_single_step_priority_v11_20261007_eval169/supervisor/bf16_scheduler_amendment.json'
        handles = json.loads(amendment_path.read_text()) if amendment_path.exists() else {}
        priority = json.loads((BASE / 'AAAI_single_step_priority_v11_20261007_eval169/supervisor/parallel_status.json').read_text())
        if priority['status'] == 'completed':
            final = json.loads((BASE / 'acceleration_validation/priority_finalization_status.json').read_text())
            if final['status'] == 'complete':
                break
            if final['status'] == 'failed':
                raise RuntimeError(final['error'])
            finalizer = process_argv(handles.get('finalizer_pid', 644443))
            assert finalizer and str(BASE / 'acceleration_validation/finalize_priority_tables.py') in finalizer, 'Priority finalizer disappeared before completion'
        else:
            supervisor = process_argv(handles.get('supervisor_pid', 4138756))
            allowed = ['scripts/parallel_shared_supervisor.py', str(BASE / 'acceleration_validation/supervise_bf16_memory.py'),
                       str(BASE / 'acceleration_validation/priority_backfill_supervisor.py')]
            assert supervisor and any(script in supervisor for script in allowed), 'Priority supervisor disappeared before completion'
            if priority.get('failed_jobs'):
                raise RuntimeError(str(priority['failed_jobs']))
        write_json(driver_path, {'status': 'waiting_for_priority_cells', 'time': time.time()})
        time.sleep(60)
    # Adopt the two still-running training children, never launch duplicate jobs.
    old = json.loads(OLD_TRAIN.read_text())
    jobs = {}
    for name, state in old['jobs'].items():
        if name not in training or state.get('status') != 'running':
            continue
        actual = process_argv(state['pid'])
        if actual:
            assert actual == state['argv'] == training[name]['argv']
            jobs[name] = state
        else:
            assert finished_checkpoint(PROJECT, name, training[name]['argv']), f'Interrupted training: {name}'
    train_status = OUT / 'supervisor/train_status.json'
    assert not train_status.exists(), 'Training state already exists; inspect before launching'
    write_json(train_status, {'config_hash': hash_object(cfg), 'project_root': str(PROJECT),
                             'status': 'running', 'started_at': time.time(), 'jobs': jobs})
    children = {}
    for name, script in [('training', 'scripts/train_scene1000_supervisor.py'),
                         ('generation', 'scripts/parallel_shared_supervisor.py'),
                         ('judging', 'scripts/follow_priority_judges.py')]:
        owner_path = CONTROL / 'opportunistic_generation.json'
        if name == 'generation' and owner_path.exists():
            owner = json.loads(owner_path.read_text())
            actual = process_argv(owner['pid'])
            if actual:
                assert actual == owner['argv'], 'Backfill generation owner PID identity changed'
            else:
                status = json.loads((OUT / 'supervisor/parallel_status.json').read_text())
                assert status['status'] == 'completed', 'Backfill generation owner ended unexpectedly'
                owner['status'] = 'completed'
            children[name] = owner
            continue
        if name == 'generation':
            script = str(BASE / 'acceleration_validation/supervise_bf16_memory.py')
        children[name] = start(name, [cfg['python'], script, '--config', str(CONFIG), '--poll-seconds', '10'])
    write_json(driver_path, {'status': 'launched', 'time': time.time(), 'children': children})
    print(json.dumps(children), flush=True)

if __name__ == '__main__':
    main()
