"""Finish current URPC model, repair DUO Faster R-CNN, then finish URPC."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import fcntl

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
PY = '/root/autodl-tmp/underwater/envs/ducnet_torch201/bin/python'
child = None
stopped = False


def save(value):
    value.update(pid=os.getpid(), updated=time.strftime('%Y-%m-%d %H:%M:%S'))
    p = M / 'sota_priority_sequence_status.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(p)


def stop(signum, frame):
    global stopped
    stopped = True
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)


def main():
    global child
    lock = (M / 'sota_priority_sequence.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    ready = M / 'sota_priority_sequence_ready.json'
    ready.write_text(json.dumps(dict(status='completed')))
    urpc = Path(json.loads((M / 'sota_urpc_latest.json').read_text())['directory'])
    duo = Path(json.loads((M / 'sota_duo_latest.json').read_text())['directory'])
    stages = [('duo_faster_rcnn_repair', 'sota_queue.py', duo, ['faster_rcnn'], ['--retry-failed', '--faster-workers', '0']),
        ('urpc_remaining', 'sota_urpc_queue.py', urpc,
            ['yolov8n', 'yolov10n', 'yolo_ce', 'ducnet', 'feb_yolo', 'rtdetr_l', 'faster_rcnn'], ['--faster-workers', '0'])]
    for stage, script, directory, models, extras in stages:
        if stopped or (M / 'sota_priority_sequence_STOP').exists():
            save(dict(status='stopped_by_user', stage=stage))
            return 1
        command = [PY, '-B', '-u', str(M / script), '--after-status', str(ready),
            '--resume-directory', str(directory), '--models', *models, *extras]
        with (M / (stage + '_' + time.strftime('%Y%m%d_%H%M%S') + '.log')).open('x') as log:
            child = subprocess.Popen(command, cwd=R, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True)
            while child.poll() is None:
                if stopped or (M / 'sota_priority_sequence_STOP').exists():
                    stop(signal.SIGTERM, None)
                save(dict(status='running', stage=stage, child_pid=child.pid, models=models))
                time.sleep(5)
        state = json.loads((directory / 'status.json').read_text())
        if stopped or state['status'] == 'stopped_by_user':
            save(dict(status='stopped_by_user', stage=stage))
            return 1
        # DUO must actually pass test before returning to URPC.
        if stage == 'duo_faster_rcnn_repair' and 'faster_rcnn' not in state['completed_tests']:
            save(dict(status='blocked_by_duo_failure', stage=stage, detail=state))
            return 1
        if child.returncode != 0:
            save(dict(status='failed', stage=stage, returncode=child.returncode))
            return 1
    save(dict(status='completed'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
