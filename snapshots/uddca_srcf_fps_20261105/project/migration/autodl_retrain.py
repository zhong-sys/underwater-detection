"""Sequential retraining using saved recipes, with persistent progress monitoring."""
import argparse
import csv
import fcntl
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/root/autodl-tmp/underwater/yolo-ce')
MIGRATION = ROOT / 'migration'
os.environ.update(PYTHONPATH=str(ROOT), YOLO_AUTOINSTALL='false',
                  PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
                  OMP_NUM_THREADS='1', YOLO_CONFIG_DIR=str(MIGRATION / 'runtime/config'),
                  MPLCONFIGDIR=str(MIGRATION / 'runtime/matplotlib'))
for key in ('YOLO_CONFIG_DIR', 'MPLCONFIGDIR'):
    Path(os.environ[key]).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))


def write_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def gate():
    comparison = json.loads((MIGRATION / 'evaluation_comparison.json').read_text())
    assert comparison['passed'] and len(comparison['results']) == 6, 'Evaluation parity gate failed'
    preflight = json.loads((MIGRATION / 'autodl_preflight.json').read_text())
    for key in ('torch', 'torchvision'):
        assert metadata.version(key) == preflight[key], key + ' changed after evaluation'


def make_plan(numbers):
    import yaml
    stamp = time.strftime('%Y%m%d_%H%M%S')
    project = ROOT / 'runs' / ('autodl_retrain_' + stamp)
    recipe_dir = MIGRATION / 'retrain_recipes' / stamp
    recipe_dir.mkdir(parents=True, exist_ok=False)
    records = []
    roles = {92: ('duo', 'baseline'), 97: ('duo', 'uddca_only'),
             109: ('duo', 'uddca_srcf'), 126: ('duo', 'uddca_srcf_fps'),
             152: ('urpc', 'baseline'), 149: ('urpc', 'uddca_only'),
             150: ('urpc', 'uddca_srcf'), 151: ('urpc', 'uddca_srcf_fps')}
    for number in numbers:
        dataset, role = roles[number]
        original = ROOT / 'ultralytics/runs/detect/runs/train' / f'baseline_exp_25-{number}/args.yaml'
        args = yaml.safe_load(original.read_text())
        args.pop('save_dir', None)  # A saved save_dir would otherwise overwrite the archived run.
        model = Path(args['model'])
        args.update(model=str(model if model.is_absolute() else ROOT / model),
                    project=str(project), name=f'{dataset}_{role}_seed42',
                    device='0', exist_ok=False, resume=False)
        assert args['pretrained'] is False
        assert args['seed'] == 42 and args['imgsz'] == 640 and args['batch'] == 16
        assert args['epochs'] == 300 and args['patience'] == 30
        assert Path(args['model']).is_file() and Path(args['data']).is_file()
        recipe = recipe_dir / f'exp{number}.json'
        write_json(recipe, args)
        records.append({'experiment': f'exp{number}', 'dataset': dataset, 'role': role,
                        'source_args': str(original), 'recipe': str(recipe),
                        'run_dir': str(project / args['name'])})
    plan = {'created': stamp, 'project': str(project), 'runs': records,
            'initialization': 'from model YAML, pretrained=False, resume=False',
            'original_training_hyperparameters_preserved': True}
    path = MIGRATION / ('retrain_plan_' + stamp + '.json')
    write_json(path, plan)
    print('RETRAIN_PLAN=' + str(path), flush=True)
    return path


def train_one(recipe):
    request = MIGRATION / 'dataset_handoff_request.json'
    if request.exists():
        handoff = json.loads(request.read_text())
        if os.getppid() == handoff['old_parent_pid']:
            write_json(MIGRATION / 'dataset_handoff_ready.json', {
                'old_parent_pid': os.getppid(), 'deferred_recipe': str(recipe),
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')})
            print('SCHEDULE_HANDOFF: defer next experiment before GPU initialization', flush=True)
            raise SystemExit(75)
    gate()
    import torch
    import ultralytics
    from ultralytics import YOLO
    assert Path(ultralytics.__file__).resolve() == ROOT / 'ultralytics/__init__.py'
    args = json.loads(recipe.read_text())
    if Path(args['model']).name == 'yolo11n-uddcaconv.yaml':
        dataset = 'duo' if Path(args['data']).name == 'duo.yaml' else 'urpc'
        parity = json.loads((MIGRATION / f'uddca_parity_{dataset}.json').read_text())
        assert parity['passed'], 'UDDCA-only old-weight parity has not passed'

    def record_epoch(trainer):
        metrics = {str(k): float(v) for k, v in trainer.metrics.items() if isinstance(v, (int, float))}
        losses = [float(v) for v in trainer.tloss.detach().cpu().tolist()]
        finite = all(math.isfinite(v) for v in list(metrics.values()) + losses)
        record = {'epoch': int(trainer.epoch) + 1, 'max_epochs': int(trainer.epochs),
                  'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'metrics_finite': finite,
                  'epoch_time_seconds': float(trainer.epoch_time),
                  'losses': losses if finite else None,
                  'metrics': metrics if finite else None,
                  'learning_rates': [float(group['lr']) for group in trainer.optimizer.param_groups],
                  'save_dir': str(trainer.save_dir)}
        write_json(Path(trainer.save_dir) / 'monitor_epoch.json', record)

    model = YOLO(args['model'])
    model.add_callback('on_fit_epoch_end', record_epoch)
    print('TRAIN_IMPORT_SOURCE=' + str(ultralytics.__file__), flush=True)
    print('TRAIN_TORCH_VERSION=' + torch.__version__, flush=True)
    model.train(**args)


def run_queue(plan_path):
    gate()
    lock = (MIGRATION / 'retrain_queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads(plan_path.read_text())
    project = Path(plan['project'])
    project.mkdir(parents=True, exist_ok=False)
    status_path = MIGRATION / 'training_queue_status.json'
    completed = []
    with (project / 'gpu_monitor.csv').open('w', newline='') as gpu_log:
        writer = csv.writer(gpu_log)
        writer.writerow(['time', 'experiment', 'gpu_util_pct', 'memory_mib', 'temperature_c', 'power_w'])
        for run in plan['runs']:
            kind = run.get('kind', 'train')
            if run['dataset'] == 'urpc' and plan.get('duo_tests_required'):
                assert set(plan['duo_tests_required']).issubset(completed), 'DUO test barrier not satisfied'
            if shutil.disk_usage(ROOT).free < 1024**3:
                raise RuntimeError('Less than 1 GiB of disk space remains')
            task_id = run.get('task_id', run['experiment'])
            log = project / (task_id + '.log')
            if kind == 'train':
                command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--one', run['recipe']]
            else:
                command = [sys.executable, '-B', '-u', str(ROOT / 'tools/evaluate_paper_test.py'),
                           '--model', run['checkpoint'], '--data', run['data'], '--name', run['eval_name'],
                           '--device', '0', '--source-root', str(ROOT)]
            with log.open('w') as output:
                child = subprocess.Popen(command, cwd=ROOT, stdout=output,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                print('TRAIN_STARTED', run['experiment'], 'pid=', child.pid, 'log=', log, flush=True)
                while True:
                    returncode = child.poll()
                    latest = None
                    monitor = Path(run['run_dir']) / 'monitor_epoch.json'
                    if kind == 'train' and monitor.is_file():
                        latest = json.loads(monitor.read_text())
                    status = {'status': 'running' if returncode is None else ('finished' if returncode == 0 else 'failed'),
                              'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'plan': str(plan_path),
                              'project': str(project), 'current': run, 'child_pid': child.pid,
                              'log': str(log), 'completed': completed[:], 'total': len(plan['runs']),
                              'latest_epoch': latest, 'returncode': returncode, 'kind': kind,
                              'training_experiments_total': plan.get('training_experiments_total', len(plan['runs']))}
                    write_json(status_path, status)
                    try:
                        gpu = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw',
                                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15)
                        if gpu.returncode == 0:
                            writer.writerow([status['timestamp'], task_id] + gpu.stdout.strip().split(','))
                            gpu_log.flush()
                    except subprocess.TimeoutExpired:
                        print('GPU_QUERY_TIMEOUT; training process remains monitored', flush=True)
                    if returncode is not None:
                        if returncode != 0:
                            print('TRAIN_FAILED_QUEUE_STOPPED', run['experiment'], returncode, flush=True)
                            return returncode
                        if kind != 'train':
                            result = json.loads(Path(run['result_file']).read_text())
                            passed = result['images'] == run['images'] and result['instances'] == run['instances']
                            if kind == 'parity':
                                passed = passed and all(abs(float(result[k]) - float(run['reference'][k])) <= 0.002
                                                        for k in ('AP50', 'mAP50_95'))
                                write_json(MIGRATION / f"uddca_parity_{run['dataset']}.json",
                                           {'passed': passed, 'original': run['reference'], 'autodl': result})
                            if not passed:
                                status.update(status='failed', reason='Evaluation counts or old-weight parity mismatch')
                                write_json(status_path, status)
                                return 4
                            if kind == 'test':
                                summary = project / 'dataset_test_summary.csv'
                                exists = summary.exists()
                                with summary.open('a', newline='') as stream:
                                    fields = ['dataset', 'experiment', 'role', 'AP50', 'mAP50_95', 'checkpoint', 'result_file']
                                    output = csv.DictWriter(stream, fieldnames=fields)
                                    if not exists:
                                        output.writeheader()
                                    output.writerow({**{k: run[k] for k in ('dataset', 'experiment', 'role', 'checkpoint', 'result_file')},
                                                     'AP50': result['AP50'], 'mAP50_95': result['mAP50_95']})
                        completed.append(task_id)
                        break
                    time.sleep(60)
    write_json(status_path, {'status': 'completed', 'completed': completed, 'total': len(plan['runs']),
                             'project': str(project), 'plan': str(plan_path)})
    print('ALL_RETRAINING_COMPLETED', flush=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--one', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--runs', default='92,109,126,152,150,151')
    command = parser.parse_args()
    if command.one:
        train_one(command.one)
    elif command.plan_only:
        gate()
        make_plan([int(n) for n in command.runs.split(',')])
    elif command.plan:
        raise SystemExit(run_queue(command.plan))
    else:
        parser.error('Choose --plan-only, --plan, or --one')
