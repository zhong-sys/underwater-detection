"""Run a fixed seed repeat after the already scheduled URPC controls finish."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
PYTHON = '/root/autodl-tmp/underwater/envs/ducnet_torch201/bin/python'
child = None
stopped = False


def stop(signum, frame):
    global stopped
    stopped = True
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)


def save(**values):
    path = M / 'seed43_after_controls_status.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(pid=os.getpid(), updated=time.strftime('%Y-%m-%d %H:%M:%S'), **values), indent=2))
    temporary.replace(path)


def main():
    global child
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', nargs='+', choices=('duo', 'urpc'), required=True)
    options = parser.parse_args()
    assert len(set(options.datasets)) == len(options.datasets)
    lock = (M / 'seed43_after_controls.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while not stopped and not (M / 'seed43_after_controls_STOP').exists():
        pending = json.loads((M / 'torch201_urpc_single_pending.json').read_text())
        assert pending['status'] not in ('stopped_by_user', 'cancelled_after_previous_stop')
        pointer = json.loads((M / 'strict_urpc_latest.json').read_text())
        if 'strict_urpc_queue_torch201_urpc_single_' in pointer['directory']:
            directory = Path(pointer['directory'])
            plan = json.loads((directory / 'plan.json').read_text())
            assert [run['role'] for run in plan['runs']] == ['srcf_only', 'fps_only']
            state = json.loads((directory / 'status.json').read_text()) if (directory / 'status.json').exists() else {}
            assert state.get('status') not in ('failed', 'stopped_by_user')
            if state.get('status') == 'completed':
                break
        save(status='waiting_for_urpc_controls', datasets=options.datasets, training_seed=43)
        time.sleep(15)
    else:
        save(status='stopped_by_user')
        return 1
    for dataset in options.datasets:
        if stopped or (M / 'seed43_after_controls_STOP').exists():
            save(status='stopped_by_user')
            return 1
        experiments = ['92', '97', '109', '126'] if dataset == 'duo' else ['152', '149', '150', '151']
        command = [PYTHON, '-B', '-u', str(M / 'strict_duo_queue.py'), '--dataset', dataset,
            '--experiments', *experiments, '--seed', '43', '--python', PYTHON,
            '--after-status', str(directory / 'status.json'),
            '--environment-audit', str(M / 'env_torch201_preflight.json'),
            '--tag', 'torch201_seed43_' + dataset, '--paper-test']
        with (M / f'seed43_{dataset}_queue.log').open('x') as log:
            child = subprocess.Popen(command, cwd=R, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            save(status='running', dataset=dataset, training_seed=43, child_pid=child.pid, command=command)
            while child.poll() is None:
                if (M / 'seed43_after_controls_STOP').exists():
                    stop(signal.SIGTERM, None)
                time.sleep(5)
            if child.returncode != 0 or stopped:
                save(status='stopped_by_user' if stopped else 'failed', dataset=dataset, returncode=child.returncode)
                return 1
    save(status='completed', datasets=options.datasets, training_seed=43)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
