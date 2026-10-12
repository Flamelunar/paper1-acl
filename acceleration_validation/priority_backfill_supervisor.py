"""One owner for both generation queues; priority first, backfill free lanes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler

PROJECT = Path('/app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata')
sys.path.insert(0, str(PROJECT))
from run_main_experiment import build_plan
from scripts.parallel_shared_supervisor import available_checkpoint, process_argv
from scripts.main_supervisor import complete_results
from utils.artifacts import hash_object, write_json
from utils.model_manifest import verify_manifest
from supervise_bf16_memory import bf16_memory_mib
from terminal_coverage import terminal_coverage

def cell_name(cell):
    return f"{cell['backbone']}-{cell['method']}-r{cell['repeat_id']}"

def select_next(entries, active, free, ready=available_checkpoint, memory=bf16_memory_mib):
    for profile, cell in entries:
        prior = profile['state']['jobs'].get(cell_name(cell), {})
        if prior.get('status') in {'running', 'completed', 'failed', 'starting'}:
            continue
        if any(job['backbone'] == cell['backbone'] for job in active.values()) or not ready(cell):
            continue
        preferences = {'qwen25': [0, 1], 'llama31': [1, 0], 'gemma2': [0, 1]}[cell['backbone']]
        needed = memory(cell['checkpoint'])
        gpu = next((gpu for gpu in preferences if gpu not in active and free.get(gpu, 0) >= needed), None)
        if gpu is not None:
            return profile, cell, gpu
    return None

def load_profile(path):
    cfg = json.loads(path.read_text())
    plan = build_plan(cfg, path, PROJECT / cfg['plan_path'])
    out = Path(cfg['outputs_root'])
    state_path = out / 'supervisor/parallel_status.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        'config_hash': hash_object(cfg), 'jobs': {}, 'started_at': time.time()}
    assert state['config_hash'] == hash_object(cfg)
    order = {name: index for index, name in enumerate(cfg['priority_generation_order'])}
    cells = sorted(plan['cells'], key=lambda cell: order.get(cell_name(cell), 999))
    return {'config_path': path, 'cfg': cfg, 'plan': plan, 'out': out,
            'state_path': state_path, 'state': state, 'cells': cells,
            'jobs': {job['name']: job for job in plan['jobs']}}

def done(profile, cell, phase):
    path = cell['generation_dir'] if phase == 'generate' else cell['judge_dirs']['qwen3_14b']
    return complete_results(Path(path), profile['cfg']['data']['expected_eval_items'])

def main():
    os.chdir(PROJECT)
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--remaining-config', type=Path, required=True)
    parser.add_argument('--poll-seconds', type=int, default=10)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    profiles = [load_profile(args.config), load_profile(args.remaining_config)]
    primary, remaining = profiles
    for profile in profiles:
        assert profile['cfg']['inference']['precision'] == 'bf16'
        assert profile['cfg']['data']['eval'] == primary['cfg']['data']['eval']
        assert profile['cfg']['roles'] == primary['cfg']['roles']
    entries = [(profile, cell) for profile in profiles for cell in profile['cells']]
    assert len(entries) == 18 and len({cell_name(cell) for _, cell in entries}) == 18
    if args.check_only:
        active = {0: {'backbone': 'qwen25'}, 1: {'backbone': 'llama31'}}
        assert select_next(entries, active, {0: 80000, 1: 80000}) is None
        # A ready priority cell wins when its lane becomes free.
        selected = select_next(entries, {}, {0: 24000, 1: 24000})
        assert selected and selected[0] is primary
        # After Qwen's two priority cells finish, Gemma cannot fit lane 0;
        # ready Qwen SFT should backfill it while LLaMA occupies lane 1.
        copied = json.loads(json.dumps(primary['state']))
        for cell in primary['cells']:
            if cell['backbone'] == 'qwen25':
                primary['state']['jobs'][cell_name(cell)] = {'status': 'completed'}
        selected = select_next(entries, {1: {'backbone': 'llama31'}}, {0: 24000, 1: 16449})
        assert selected and selected[0] is remaining and selected[1]['method'] == 'sft' and selected[2] == 0
        primary['state'] = copied
        print('Validated: shared 18-cell owner, priority ordering, occupied-lane exclusion, SFT backfill, BF16 memory gates.', flush=True)
        return
    locks = []
    for profile in profiles:
        profile['state_path'].parent.mkdir(parents=True, exist_ok=True)
        lock = (profile['state_path'].parent / 'parallel.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
        write_json(PROJECT / profile['cfg']['plan_path'], profile['plan'])
    children, verified = {}, set()
    opener = build_opener(ProxyHandler({}))
    while True:
        with opener.open(primary['cfg']['shared_local_endpoint'] + '/health', timeout=10) as response:
            health = json.load(response)
        assert health.get('status') == 'ready' and health.get('precision') == 'bf16'
        active = {}
        for profile, cell in entries:
            name = cell_name(cell)
            prior = profile['state']['jobs'].get(name, {})
            if prior.get('status') == 'running':
                actual = process_argv(prior['pid'])
                if actual:
                    assert actual == prior['argv'], f'PID identity changed: {name}'
                    assert prior['gpu'] not in active, 'Two generation processes reserve the same GPU'
                    active[prior['gpu']] = prior
                elif done(profile, cell, 'generate'):
                    prior.update(status='completed', finished_at=time.time())
                else:
                    prior.update(status='failed', finished_at=time.time())
                    write_json(profile['state_path'], profile['state'])
                    raise RuntimeError(f'Generation process ended without complete results: {name}; inspect {prior["log"]}')
            elif not prior and done(profile, cell, 'generate'):
                profile['state']['jobs'][name] = {'status': 'completed', 'verified_at': time.time()}
            if done(profile, cell, 'judge'):
                profile['state']['jobs']['qwen3_14b-' + name] = {'status': 'completed', 'verified_at': time.time()}
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
        free = {int(index): int(size) for index, size in (line.split(',') for line in raw.splitlines())}
        while True:
            candidate = select_next(entries, active, free)
            if candidate is None:
                break
            profile, cell, gpu = candidate
            name = cell_name(cell)
            cfg = profile['cfg']
            models = {role: spec['path'] for role, spec in cfg['roles'].items() if 'path' in spec}
            models['world_model'] = str((PROJECT / cell['checkpoint']).resolve())
            manifest = profile['out'] / 'supervisor/cell_manifests' / (name + '.json')
            if str(manifest) not in verified:
                if not manifest.exists():
                    command = [cfg['python'], 'make_model_manifest.py', '--output', str(manifest)]
                    for role, path in models.items():
                        command += ['--model', role + '=' + path]
                    subprocess.run(command, cwd=PROJECT, check=True)
                verify_manifest(manifest, models.values())
                verified.add(str(manifest))
            # Model hashing may take time: recheck free memory immediately before launch.
            current = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
            free = {int(index): int(size) for index, size in (line.split(',') for line in current.splitlines())}
            if free[gpu] < bf16_memory_mib(cell['checkpoint']):
                break
            argv = profile['jobs'][name]['argv'] + ['--model-manifest', str(manifest), '--role-device', f'world_model=cuda:{gpu}']
            log_path = profile['out'] / 'supervisor/logs/parallel' / (name + '.log')
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open('a') as log:
                child = subprocess.Popen(argv, cwd=PROJECT, stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True,
                    env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0,1', 'PYTHONUNBUFFERED': '1', 'AAAI_PARSE_RETRY_LIMIT': '0'})
            children[name] = child
            job = {'status': 'running', 'pid': child.pid, 'argv': argv, 'phase': 'generate',
                   'backbone': cell['backbone'], 'method': cell['method'], 'gpu': gpu,
                   'log': str(log_path), 'started_at': time.time()}
            profile['state']['jobs'][name] = active[gpu] = job
            write_json(profile['state_path'], profile['state'])
            print('STARTED', name, child.pid, 'GPU', gpu, 'priority' if profile is primary else 'backfill', flush=True)
        for profile in profiles:
            if profile['state'].get('status') == 'completed':
                continue
            complete_count = sum(profile['state']['jobs'].get(prefix + cell_name(cell), {}).get('status') == 'completed'
                                 for cell in profile['cells'] for prefix in ('', 'qwen3_14b-'))
            failed = [name for name, job in profile['state']['jobs'].items() if job.get('status') == 'failed']
            assert not failed, f'Failed jobs require inspection: {failed}'
            profile['state'].update(status='running', failed_jobs=[], last_checked_at=time.time(),
                completed_jobs=complete_count, expected_dialogues=profile['plan']['counts']['planned_episodes'],
                controller='priority_with_backfill', controller_pid=os.getpid())
            write_json(profile['state_path'], profile['state'])
            if complete_count == 2 * len(profile['cells']):
                for phase in ('freeze', 'aggregate'):
                    command = next(job['argv'] for job in profile['plan']['jobs'] if job['phase'] == phase)
                    result = subprocess.run(command, cwd=PROJECT)
                    if result.returncode:
                        assert phase == 'aggregate' and result.returncode == 2
                        report = json.loads((profile['out'] / 'tables/main_tables.json').read_text())
                        terminal_coverage(report, profile['out'], profile['cells'], profile['cfg']['data']['expected_eval_items'])
                report = json.loads((profile['out'] / 'tables/main_tables.json').read_text())
                terminal_coverage(report, profile['out'], profile['cells'], profile['cfg']['data']['expected_eval_items'])
                profile['state']['metrics_status'] = report['status']
                profile['state'].update(status='completed', finished_at=time.time())
                write_json(profile['state_path'], profile['state'])
        if all(profile['state'].get('status') == 'completed' for profile in profiles):
            return
        time.sleep(args.poll_seconds)

if __name__ == '__main__':
    main()
