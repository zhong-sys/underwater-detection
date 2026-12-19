"""Finish current DUO control, then run DCA controls before deferred URPC controls."""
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
    p = M / 'dca_priority_status.json'
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(dict(pid=os.getpid(), updated=time.strftime('%Y-%m-%d %H:%M:%S'), **values), indent=2))
    t.replace(p)


def main():
    global child
    lock = (M / 'dca_priority.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    after = M / 'strict_duo_queue_torch201_single_20261031_215931/status.json'
    stages = [('duo', ['dca_only', 'dca_srcf'], 'torch201_dca_priority'),
              ('urpc', ['srcf_only', 'fps_only'], 'torch201_urpc_single_deferred')]
    for dataset, controls, tag in stages:
        if stopped or (M / 'dca_priority_STOP').exists():
            save(status='stopped_by_user')
            return 1
        command = [PYTHON, '-B', '-u', str(M / 'strict_duo_queue.py'), '--dataset', dataset,
            '--controls', *controls, '--seed', '42', '--after-status', str(after), '--python', PYTHON,
            '--environment-audit', str(M / 'env_torch201_preflight.json'), '--tag', tag, '--paper-test']
        with (M / (tag + '.log')).open('x') as stream:
            child = subprocess.Popen(command, cwd=R, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            save(status='queued_or_running', dataset=dataset, controls=controls, child_pid=child.pid)
            while child.poll() is None:
                if (M / 'dca_priority_STOP').exists():
                    stop(signal.SIGTERM, None)
                time.sleep(5)
            if stopped or child.returncode != 0:
                save(status='stopped_by_user' if stopped else 'failed', dataset=dataset, returncode=child.returncode)
                return 1
        pointer = json.loads((M / f'strict_{dataset}_latest.json').read_text())
        after = Path(pointer['directory']) / 'status.json'
    save(status='completed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
