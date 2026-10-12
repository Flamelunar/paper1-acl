"""Replace only scheduling/observer processes; keep inference/training alive."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

BASE = Path('/app/hzj/liujianjian/ljj-1-paper')
PROJECT = BASE / 'AAAIpersuasion-codedata'
EXTERNAL = BASE / 'acceleration_validation'
OUT = BASE / 'AAAI_single_step_priority_v11_20261007_eval169'
CONFIG = PROJECT / 'configs/main_experiment_single_step_priority_v11_20261007_eval169.json'
PYTHON = '/app/hzj/anaconda3/envs/ljj/bin/python'
AMENDMENT = OUT / 'supervisor/bf16_scheduler_amendment.json'

def command(pid):
    try:
        return [part.decode() for part in Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0') if part]
    except FileNotFoundError:
        return None

def publish(payload):
    temporary = AMENDMENT.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    temporary.replace(AMENDMENT)

def stop(pid, expected):
    actual = command(pid)
    assert actual and expected in actual, f'PID identity mismatch: {pid}'
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 10
    while command(pid):
        if time.monotonic() > deadline:
            raise TimeoutError(f'Process {pid} did not exit')
        time.sleep(.1)

def start(script, name, args=()):
    with (EXTERNAL / f'{name}.log').open('a') as log:
        child = subprocess.Popen([PYTHON, '-u', str(script), *args], cwd=PROJECT,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '0,1', 'PYTHONUNBUFFERED': '1'})
    return child.pid

def main():
    assert not AMENDMENT.exists(), 'Scheduler amendment already exists; inspect live handles before switching again'
    state = json.loads((OUT / 'supervisor/parallel_status.json').read_text())
    assert state['status'] == 'running' and not state['failed_jobs']
    generation = {name: job for name, job in state['jobs'].items()
                  if job.get('phase') == 'generate' and job['status'] == 'running'}
    before = {name: {'pid': job['pid'], 'argv': command(job['pid'])} for name, job in generation.items()}
    assert all(row['argv'] for row in before.values())
    training = {pid: command(pid) for pid in (2489833, 2490035)}
    assert all(training.values())
    continuation = BASE / 'AAAI_remaining_baselines_v12_20261007_eval169/continuation/driver_status.json'
    assert json.loads(continuation.read_text())['status'] == 'waiting_for_priority_cells'
    stop(644443, str(EXTERNAL / 'finalize_priority_tables.py'))
    stop(679602, str(EXTERNAL / 'continue_remaining_baselines.py'))
    stop(4138756, 'scripts/parallel_shared_supervisor.py')
    payload = {'time': time.time(), 'reason': 'Estimate explicit BF16-loaded weights from tensor shapes instead of FP32 disk bytes',
               'old_supervisor_pid': 4138756, 'old_finalizer_pid': 644443,
               'old_continuation_pid': 679602, 'generation_processes_unchanged': before,
               'precision': 'bf16', 'runtime_reserve_mib': 8192,
               'inference_code_modified': False, 'weights_modified': False,
               'configuration_modified': False,
               'memory_estimates': json.loads((OUT / 'supervisor/bf16_memory_estimates.json').read_text())}
    payload['supervisor_pid'] = start(EXTERNAL / 'supervise_bf16_memory.py', 'bf16_memory_supervisor',
                                     ['--config', str(CONFIG), '--poll-seconds', '10'])
    publish(payload)
    time.sleep(2)
    assert command(payload['supervisor_pid']), 'New scheduler exited; inspect bf16_memory_supervisor.log'
    payload['finalizer_pid'] = start(EXTERNAL / 'finalize_priority_tables.py', 'finalize_priority_tables')
    publish(payload)
    payload['continuation_pid'] = start(EXTERNAL / 'continue_remaining_baselines.py', 'continue_remaining_baselines')
    publish(payload)
    time.sleep(2)
    for name, row in before.items():
        assert command(row['pid']) == row['argv'], f'Generation changed during scheduler switch: {name}'
    for pid, argv in training.items():
        assert command(pid) == argv, f'Training process changed: {pid}'
    for key in ('supervisor_pid', 'finalizer_pid', 'continuation_pid'):
        assert command(payload[key]), f'Observer exited: {key}'
    print(json.dumps({key: payload[key] for key in ('supervisor_pid', 'finalizer_pid', 'continuation_pid')}, indent=2))

if __name__ == '__main__':
    main()
