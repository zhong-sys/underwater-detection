"""Independent queue recovery; never restart a user-stopped or still-running GPU stage."""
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


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def alive(pid, fragment):
    try:
        p = psutil.Process(pid)
        return p.status() != psutil.STATUS_ZOMBIE and any(fragment in arg or (arg.endswith('.py') and str((Path(p.cwd()) / arg).resolve()) == fragment) for arg in p.cmdline())
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False


def decision(state, queue_alive, stage_alive, stop_requested):
    if stop_requested or state['status'] in ('stopped_by_user', 'cancelled_after_previous_stop'):
        return 'stopped'
    if state['status'] in ('completed', 'completed_with_failures'):
        return 'finished'
    if queue_alive:
        return 'monitoring'
    if stage_alive:
        return 'waiting_for_surviving_stage'
    return 'recover'


def main():
    global stopped
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('duo', 'urpc', 'duo_positions', 'duo_all_combo', 'duo_all_no_fps'), required=True)
    args = parser.parse_args()
    prefix = 'sota_' + args.dataset
    lock = (M / (prefix + '_watchdog.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def stop(signum, frame):
        global stopped
        stopped = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    recoveries = {}
    successor = None
    status_path = M / (prefix + '_watchdog_status.json')
    while not stopped:
        record = dict(pid=os.getpid(), updated=time.strftime('%Y-%m-%d %H:%M:%S'))
        try:
            pointer = json.loads((M / (prefix + '_latest.json')).read_text())
            directory = Path(pointer['directory']).resolve()
            assert directory.is_relative_to(M)
            path = directory / 'status.json'
            state = json.loads(path.read_text())
            script = M / {'duo':'sota_queue.py','urpc':'sota_urpc_queue.py','duo_positions':'duo_position_queue.py','duo_all_combo':'duo_all_combo_queue.py','duo_all_no_fps':'duo_all_no_fps_queue.py'}[args.dataset]
            queue_alive = alive(state['queue_pid'], str(script))
            command = state.get('command', [])
            entry = next((x for x in command if x.endswith('.py')), '/__no_stage__')
            stage_alive = alive(state.get('child_pid', -1), entry)
            action = decision(state, queue_alive, stage_alive,
                (directory / 'STOP').exists() or (M / (prefix + '_STOP')).exists()
                or (M / (prefix + '_watchdog_STOP')).exists())
            record.update(status=action, queue_pid=state['queue_pid'], queue_status=state['status'],
                directory=str(directory), recovery_attempts=recoveries)
            if action == 'recover':
                key = str(directory)
                recoveries[key] = recoveries.get(key, 0) + 1
                if recoveries[key] > 3:
                    record['status'] = 'recovery_limit_reached'
                else:
                    stamp = time.strftime('%Y%m%d_%H%M%S')
                    save(directory / ('status_before_watchdog_' + stamp + '.json'), state)
                    current = state.get('current', {})
                    # Do not discard successful completed experiments. Uncertain failed stages
                    # are recorded and skipped, as requested, rather than overwriting checkpoints.
                    skip = bool(current.get('experiment'))
                    state.update(status='failed', error='Controller exited unexpectedly; recovered by watchdog')
                    save(path, state)
                    plans = sorted(directory.glob('plan*.json'), key=lambda x: x.stat().st_mtime)
                    plan = json.loads(plans[-1].read_text())
                    cmd = ['/root/autodl-tmp/underwater/envs/ducnet_torch201/bin/python', '-B', '-u',
                        str(script), '--after-status', plan['after_status'], '--resume-directory', str(directory),
                        '--faster-workers', '0'] + (['--skip-failed'] if skip else [])
                    if plan.get('models'):
                        cmd += ['--models', *plan['models']]
                    with (directory / ('watchdog_recovery_' + stamp + '.log')).open('x') as log:
                        successor = subprocess.Popen(cmd, cwd=R, stdin=subprocess.DEVNULL,
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    record.update(status='recovering', successor_pid=successor.pid,
                        skipped=current.get('experiment') if skip else None)
            save(status_path, record)
            if record['status'] in ('stopped', 'finished', 'recovery_limit_reached'):
                return
        except Exception as error:
            record.update(status='monitor_error', error=repr(error))
            save(status_path, record)
        time.sleep(10)


if __name__ == '__main__':
    main()
