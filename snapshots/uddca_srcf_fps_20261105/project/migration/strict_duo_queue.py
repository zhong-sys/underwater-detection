"""Run selected DUO or URPC experiments and tests serially using original entries."""
import argparse
import csv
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
PYTHON = '/root/miniconda3/envs/ducnet/bin/python'
child = None
stop_requested = False

def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)

def stop(signum, frame):
    global stop_requested
    stop_requested = True
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)

def main():
    global child, PYTHON
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiments', nargs='+', type=int, choices=(92, 97, 109, 126, 152, 149, 150, 151), default=[97, 109, 126])
    parser.add_argument('--dataset', choices=('duo', 'urpc'), default='duo')
    parser.add_argument('--controls', nargs='+', choices=('srcf_only', 'fps_only', 'dca_only', 'dca_srcf'))
    parser.add_argument('--after-status', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--python', default=PYTHON)
    parser.add_argument('--environment-audit', type=Path)
    parser.add_argument('--tag', default='')
    parser.add_argument('--paper-test', action='store_true')
    options = parser.parse_args()
    selected = options.experiments
    dataset = options.dataset
    definitions = ((92, 'baseline'), (97, 'uddca'), (109, 'srcf'), (126, 'fps')) if dataset == 'duo' else ((152, 'baseline'), (149, 'uddca'), (150, 'srcf'), (151, 'fps'))
    if options.controls:
        prefix = '' if dataset == 'duo' else 'urpc_'
        selected = [prefix + role for role in options.controls]
        definitions = tuple((prefix + role, role) for role in ('srcf_only', 'fps_only', 'dca_only', 'dca_srcf'))
    assert set(selected) <= {number for number, role in definitions}
    data_yaml = 'duo.yaml' if dataset == 'duo' else 'urpc2021_nonempty_balanced_811.yaml'
    scope = f'Selected {dataset.upper()} experiments only'
    PYTHON = str(Path(options.python).resolve())
    assert options.tag.replace('_', '').isalnum() or options.tag == ''
    assert len(set(selected)) == len(selected)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    lock = (M / 'strict_duo_queue.lock').open('a')
    if options.after_status:
        pending = M / f'{options.tag}_pending.json'
        pending_lock = pending.with_suffix('.lock').open('a')
        fcntl.flock(pending_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if stop_requested or (M / f'{options.tag}_STOP').exists():
                save(pending, {'status': 'stopped_by_user', 'pid': os.getpid()})
                return 1
            previous = json.loads(options.after_status.read_text())
            if previous['status'] in ('failed', 'stopped_by_user'):
                save(pending, {'status': 'cancelled_after_previous_stop', 'pid': os.getpid()})
                return 1
            if previous['status'] == 'completed':
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    pass
            save(pending, {'status': 'waiting', 'pid': os.getpid(), 'after_status': str(options.after_status),
                'selected': selected, 'updated': time.strftime('%Y-%m-%d %H:%M:%S')})
            time.sleep(15)
        save(pending, {'status': 'starting', 'pid': os.getpid()})
    else:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    tag = options.tag + '_' if options.tag else ''
    directory = M / (f'strict_{dataset}_queue_' + tag + stamp)
    directory.mkdir(exist_ok=False)
    project = R / 'runs' / (f'strict_{dataset}_' + tag + stamp)
    project.mkdir(exist_ok=False)
    audit = json.loads((M / 'strict_alignment_final.json').read_text())
    assert audit['exact_package_versions_matched'] == 56 and audit['content_verification_passed']
    import importlib.metadata as md
    if options.environment_audit:
        environment_audit = json.loads(options.environment_audit.read_text())
        assert environment_audit['status'] == 'passed'
        assert str(Path(environment_audit['python_executable']).resolve()) == PYTHON
        assert str(Path(sys.executable).resolve()) == PYTHON
        assert all(md.version(k) == v for k, v in environment_audit['packages'].items())
    else:
        assert PYTHON == str(Path('/root/miniconda3/envs/ducnet/bin/python').resolve())
        assert all(md.version(v['name']) == v['version'] for v in audit['original_environment'].values())
    runs = []
    for number, role in definitions:
        if number not in selected:
            continue
        source = M / 'strict_entries' / f'train_exp{number}.py'
        text = source.read_text()
        assert text.count('SEED = 42') == 1
        text = text.replace('SEED = 42', f'SEED = {options.seed}')
        original_project = str(R / 'runs/strict_original_entries')
        assert repr(original_project) in text
        entry = source.with_name(f'train_exp{number}_{stamp}.py')
        entry.write_text(text.replace(repr(original_project), repr(str(project))))
        name = f'{dataset}_{role}' if options.controls else f'exp{number}_{dataset}_{role}'
        runs.append({'experiment': number, 'role': role, 'kind': 'train', 'entry': str(entry),
            'run_dir': str(project / name), 'log': str(directory / f'exp{number}.log')})
    tests = [{**run, 'kind': 'test', 'entry': str(M / 'strict_entries' / f'test_exp{run["experiment"]}.py'),
              'log': str(directory / f'test_exp{run["experiment"]}.log')} for run in runs]
    if options.paper_test:
        tests += [{**run, 'kind': 'paper_test', 'entry': str(R / 'tools/evaluate_paper_test.py'),
            'eval_name': f'{tag}exp{run["experiment"]}_{stamp}',
            'log': str(directory / f'paper_test_exp{run["experiment"]}.log')} for run in runs]
    plan = {'created': stamp, 'scope': scope, 'runs': runs,
        'training_seed': options.seed,
        'project': str(project), 'queue_pid': os.getpid(), 'single_gpu': True,
        'python_executable': PYTHON, 'environment_audit': str(options.environment_audit) if options.environment_audit else None,
        'initialization': 'from YAML; pretrained=False; resume=False',
        'test_reference_mAP50_95': {'92': .6592955968446941, '97': .6813057970888162, '109': .6865680267211569, '126': .6876409365663464} if dataset == 'duo' and not options.controls else {},
        'selection': 'original validation-based best.pt; no test-based tuning',
        'tests': tests, 'order': 'each selected training run followed by its test evaluations'}
    save(directory / 'plan.json', plan)
    save(M / f'strict_{dataset}_latest.json', {'directory': str(directory), 'project': str(project), 'queue_pid': os.getpid()})
    completed = []
    completed_tests = []
    state = {}
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', YOLO_AUTOINSTALL='false',
        YOLO_CONFIG_DIR=str(M / 'runtime/config'), MPLCONFIGDIR=str(M / 'runtime/matplotlib'))
    schedule = [stage for train in runs for stage in [train] + [test for test in tests if test['experiment'] == train['experiment']]]
    for run in schedule:
        if stop_requested or (directory / 'STOP').exists():
            break
        with Path(run['log']).open('w') as stream:
            command = [PYTHON, '-B', '-u', run['entry']]
            if run['kind'] != 'train':
                assert run['experiment'] in completed
                checkpoint = Path(run['run_dir']) / 'weights/best.pt'
                assert checkpoint.is_file()
                command += ['--model', str(checkpoint)]
                if run['kind'] == 'paper_test':
                    command += ['--data', str(R / data_yaml), '--name', run['eval_name'],
                                '--device', '0', '--source-root', str(R)]
            child = subprocess.Popen(command, cwd=R, env=env,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            print('STARTED', run['experiment'], child.pid, run['log'], flush=True)
            while True:
                if (directory / 'STOP').exists() and not stop_requested:
                    stop(signal.SIGTERM, None)
                code = child.poll()
                rows = []
                results = Path(run['run_dir']) / 'results.csv'
                if run['kind'] == 'train' and results.exists():
                    with results.open() as f:
                        rows = list(csv.DictReader(f))
                state = {'status': 'stopped_by_user' if stop_requested else ('running' if code is None else ('experiment_finished' if code == 0 else 'failed')),
                    'scope': scope, 'queue_pid': os.getpid(), 'child_pid': child.pid,
                    'training_seed': options.seed,
                    'current': run, 'completed': completed[:], 'completed_tests': completed_tests[:], 'total': len(runs),
                    'epochs_completed': len(rows), 'latest_epoch': rows[-1] if rows else None,
                    'project': str(project), 'queue_directory': str(directory), 'python_executable': PYTHON,
                    'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'returncode': code}
                save(directory / 'status.json', state)
                save(M / 'training_queue_status.json', state)
                save(M / 'dataset_queue_status.json', state)
                if code is not None:
                    if code != 0 or stop_requested:
                        print('QUEUE_STOPPED', state['status'], code, flush=True)
                        return code or 1
                    if run['kind'] == 'train':
                        completed.append(run['experiment'])
                    else:
                        completed_tests.append({'experiment': run['experiment'], 'kind': run['kind']})
                    break
                time.sleep(15)
    state.update(status='stopped_by_user' if stop_requested or (directory / 'STOP').exists() else 'completed', completed=completed, completed_tests=completed_tests)
    for path in (directory / 'status.json', M / 'training_queue_status.json', M / 'dataset_queue_status.json'):
        save(path, state)
    print('QUEUE_DONE', state['status'], completed, flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
