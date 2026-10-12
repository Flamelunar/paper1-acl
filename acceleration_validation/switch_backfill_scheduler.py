"""Install one generation controller for priority and opportunistic work."""
import json
from pathlib import Path
import time
from switch_scheduler_memory import BASE, PROJECT, EXTERNAL, OUT, CONFIG, AMENDMENT, command, stop, start, publish

def main():
    history = json.loads(AMENDMENT.read_text())
    remaining = BASE / 'AAAI_remaining_baselines_v12_20261007_eval169'
    control = remaining / 'continuation'
    assert json.loads((control / 'driver_status.json').read_text())['status'] == 'waiting_for_priority_cells'
    state = json.loads((OUT / 'supervisor/parallel_status.json').read_text())
    assert state['status'] == 'running' and not state['failed_jobs']
    generation = {name: {'pid': job['pid'], 'argv': command(job['pid'])}
                  for name, job in state['jobs'].items()
                  if job.get('phase') == 'generate' and job.get('status') == 'running'}
    training = {pid: command(pid) for pid in (2489833, 2490035)}
    assert all(job['argv'] for job in generation.values()) and all(training.values())
    stop(history['finalizer_pid'], str(EXTERNAL / 'finalize_priority_tables.py'))
    stop(history['continuation_pid'], str(EXTERNAL / 'continue_remaining_baselines.py'))
    stop(history['supervisor_pid'], str(EXTERNAL / 'supervise_bf16_memory.py'))
    remaining_config = PROJECT / 'configs/main_experiment_remaining_baselines_v12_20261007_eval169.json'
    pid = start(EXTERNAL / 'priority_backfill_supervisor.py', 'priority_backfill_supervisor',
                ['--config', str(CONFIG), '--remaining-config', str(remaining_config), '--poll-seconds', '10'])
    history['previous_scheduler_handles'] = {key: history[key] for key in ('supervisor_pid', 'finalizer_pid', 'continuation_pid')}
    history.update(supervisor_pid=pid, backfill_enabled=True, backfill_enabled_at=time.time(),
                   scheduling_scope='18 cells, priority first, one generation process per physical GPU',
                   generation_processes_at_backfill_switch=generation)
    publish(history)
    time.sleep(2)
    argv = command(pid)
    assert argv and str(EXTERNAL / 'priority_backfill_supervisor.py') in argv
    owner = {'pid': pid, 'argv': argv, 'mode': 'shared_priority_backfill_controller'}
    target = control / 'opportunistic_generation.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(owner, indent=2) + '\n')
    temporary.replace(target)
    history['finalizer_pid'] = start(EXTERNAL / 'finalize_priority_tables.py', 'finalize_priority_tables')
    publish(history)
    history['continuation_pid'] = start(EXTERNAL / 'continue_remaining_baselines.py', 'continue_remaining_baselines')
    publish(history)
    time.sleep(2)
    for name, row in generation.items():
        assert command(row['pid']) == row['argv'], f'Generation process changed: {name}'
    for training_pid, expected in training.items():
        assert command(training_pid) == expected
    assert all(command(history[key]) for key in ('supervisor_pid', 'finalizer_pid', 'continuation_pid'))
    print(json.dumps({key: history[key] for key in ('supervisor_pid', 'finalizer_pid', 'continuation_pid')}, indent=2))

if __name__ == '__main__':
    main()
