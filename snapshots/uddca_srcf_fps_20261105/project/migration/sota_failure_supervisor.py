"""Hand an already-running older queue to the continue-on-failure queue after a failure."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import psutil

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
stopped = False
successor = None


def stop(signum, frame):
    global stopped
    stopped = True
    if successor is not None and successor.poll() is None:
        os.killpg(successor.pid, signal.SIGTERM)


def main():
    global successor
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory', type=Path, required=True)
    options = parser.parse_args()
    directory = options.directory.resolve()
    assert directory.is_relative_to(M)
    lock = (M / 'sota_failure_supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    handled = set()
    while True:
        state = json.loads((directory / 'status.json').read_text())
        status = state['status']
        record = dict(pid=os.getpid(), updated=time.strftime('%Y-%m-%d %H:%M:%S'),
            status='monitoring', queue_status=status, queue_pid=state['queue_pid'],
            policy='record failure and continue to next model; never restart after user stop')
        if stopped or (M / 'sota_duo_STOP').exists() or (directory / 'STOP').exists() or status in ('stopped_by_user', 'cancelled_after_previous_stop'):
            record['status'] = 'stopped'
        elif status in ('completed', 'completed_with_failures'):
            record['status'] = 'finished'
        elif status == 'failed':
            key = (state['queue_pid'], state['current']['experiment'], state['current']['kind'])
            if key in handled:
                record['status'] = 'handoff_failed'
            else:
                try:
                    previous = psutil.Process(state['queue_pid'])
                    still_exiting = previous.is_running() and previous.status() != psutil.STATUS_ZOMBIE
                except psutil.NoSuchProcess:
                    still_exiting = False
                if not still_exiting:
                    # Terminate only a surviving child from this failed stage, never an unrelated process.
                    try:
                        stage = psutil.Process(state['child_pid'])
                        command = stage.cmdline()
                        assert any(arg in command for arg in (str(M / 'sota_entry.py'), str(R / 'tools/evaluate_paper_test.py')))
                        os.killpg(stage.pid, signal.SIGTERM)
                        try:
                            stage.wait(timeout=10)
                        except psutil.TimeoutExpired:
                            os.killpg(stage.pid, signal.SIGKILL)
                    except psutil.NoSuchProcess:
                        pass
                    handled.add(key)
                    plan = json.loads((directory / 'plan.json').read_text())
                    name = time.strftime('%Y%m%d_%H%M%S')
                    with (directory / f'policy_handoff_{name}.log').open('x') as stream:
                        successor = subprocess.Popen(['/root/miniconda3/envs/ducnet/bin/python', '-B', '-u',
                            str(M / 'sota_queue.py'), '--after-status', plan['after_status'],
                            '--resume-directory', str(directory), '--skip-failed'], cwd=R,
                            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                    record.update(status='handing_off', skipped=key[1], successor_pid=successor.pid)
        path = M / 'sota_failure_supervisor_status.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(path)
        if record['status'] in ('stopped', 'finished', 'handoff_failed'):
            return
        time.sleep(5)


if __name__ == '__main__':
    main()
