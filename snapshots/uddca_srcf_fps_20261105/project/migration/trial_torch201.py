"""One controlled environment trial: install, old-weight parity, one SRCF retrain and tests."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
PY = '/root/autodl-tmp/underwater/envs/ducnet_torch201/bin/python'
CONTROL = M / 'env_torch201_trial.json'
active = None
stopping = False
state = {'status': 'preparing', 'pid': os.getpid(), 'environment_python': PY,
    'scope': 'DUO SRCF exp109 only; fixed architecture, data, seed42 and original hyperparameters',
    'reference_test_mAP50_95': .6865680267211569, 'automatic_environment_search': False}

def save(**values):
    state.update(values, updated=time.strftime('%Y-%m-%d %H:%M:%S'))
    tmp = CONTROL.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(CONTROL)

def stop(signum, frame):
    global stopping
    stopping = True
    if active is not None and active.poll() is None:
        os.killpg(active.pid, signal.SIGTERM)

def run(stage, command):
    global active
    assert not stopping and not (M / 'env_torch201_STOP').exists(), 'Trial stopped by user'
    log = M / ('env_torch201_' + stage + '.log')
    with log.open('w') as stream:
        active = subprocess.Popen(command, cwd=R, stdout=stream, stderr=subprocess.STDOUT,
            start_new_session=True, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1'})
        save(status='running', stage=stage, child_pid=active.pid, log=str(log))
        print('STAGE_STARTED', stage, active.pid, flush=True)
        while active.poll() is None:
            if (M / 'env_torch201_STOP').exists():
                stop(signal.SIGTERM, None)
            time.sleep(5)
        code = active.returncode
    assert code == 0 and not stopping, (stage, code)
    print('STAGE_FINISHED', stage, flush=True)

def main():
    lock = (M / 'env_torch201_trial.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    resume = '--resume-preflight' in sys.argv[1:]
    if resume:
        previous = json.loads(CONTROL.read_text())
        assert previous['status'] == 'failed' and previous['stage'] in {'preflight', 'pip_alignment'}
        state['previous_attempt'] = previous
    else:
        assert not CONTROL.exists(), 'An earlier trial record exists; inspect before reusing it'
    save(stage='download_wheels')
    while not resume:
        assert not stopping and not (M / 'env_torch201_STOP').exists(), 'Trial stopped by user'
        log = (M / 'env_torch201_download.log').read_text()
        if 'ALL_WHEELS_VERIFIED 23' in log:
            break
        assert 'Traceback (most recent call last)' not in log, 'Wheel downloader failed'
        directory = M / 'env_torch201_wheels'
        save(downloaded_wheels=len(list(directory.glob('*.whl'))),
             downloaded_megabytes=round(sum(p.stat().st_blocks * 512 for p in directory.iterdir()) / 1048576, 1))
        time.sleep(15)
    if not resume:
        run('install_offline', [PY, '-m', 'pip', 'install', '--no-index', '--disable-pip-version-check',
            '--find-links', str(M / 'env_torch201_wheels'), '-c', str(M / 'env_torch201_constraints.txt'),
            'torch==2.0.1', 'torchvision==0.15.2', 'torchaudio==2.0.2'])
        run('mmcv_rebuild_wheel', [PY, '-m', 'pip', 'install', '--no-deps', '--no-cache-dir',
            '--disable-pip-version-check', '--force-reinstall',
            'https://download.openmmlab.com/mmcv/dist/cu117/torch2.0.0/mmcv_full-1.7.2-cp39-cp39-manylinux1_x86_64.whl'])
    run('pip_alignment', [PY, '-B', '-c',
        "import pip,importlib.metadata as m;assert pip.__version__==m.version('pip')=='22.3.1';print('PIP22_VERIFIED')"])
    gpu = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
        capture_output=True, text=True, check=True)
    assert not gpu.stdout.strip(), 'Another GPU process is active'
    run('preflight', [PY, '-B', '-u', str(M / 'preflight_torch201.py')])
    preflight = json.loads((M / 'env_torch201_preflight.json').read_text())
    assert preflight['status'] == 'passed'
    save(preflight_passed=True, changed_packages=preflight['changed_existing_packages'],
         effective_determinism=preflight['determinism_effective'])
    run('training_queue', [PY, '-B', '-u', str(M / 'strict_duo_queue.py'), '--experiments', '109',
        '--python', PY, '--environment-audit', str(M / 'env_torch201_preflight.json'),
        '--tag', 'torch201', '--paper-test'])
    latest = json.loads((M / 'strict_duo_latest.json').read_text())
    plan = json.loads((Path(latest['directory']) / 'plan.json').read_text())
    item = next(t for t in plan['tests'] if t['kind'] == 'paper_test')
    result = json.loads((R / 'reports/paper_test_results/raw' / (item['eval_name'] + '.json')).read_text())
    save(status='completed', stage='completed', observed_test_mAP50_95=result['mAP50_95'],
         delta_from_original=result['mAP50_95'] - state['reference_test_mAP50_95'],
         project=latest['project'], result_file=str(R / 'reports/paper_test_results/raw' / (item['eval_name'] + '.json')))

if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save(status='stopped_by_user' if stopping or (M / 'env_torch201_STOP').exists() else 'failed', error=repr(error))
        raise
