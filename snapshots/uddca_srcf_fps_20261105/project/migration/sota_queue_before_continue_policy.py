"""Seven historical DUO comparators after existing controls; one GPU stage at a time."""
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
PY = '/root/autodl-tmp/underwater/envs/ducnet_torch201/bin/python'
MM_PY = '/root/autodl-tmp/underwater/envs/mmdet_torch201/bin/python'
NAMES = ['yolov8n', 'yolov10n', 'yolo_ce', 'ducnet', 'feb_yolo', 'rtdetr_l', 'faster_rcnn']
child = None
stopped = False


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def stop(signum, frame):
    global stopped
    stopped = True
    if child is not None and child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)


def main():
    global child
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--after-status', type=Path, required=True)
    parser.add_argument('--resume-directory', type=Path)
    options = parser.parse_args()
    stamp = time.strftime('%Y%m%d_%H%M%S')
    if options.resume_directory:
        directory = options.resume_directory.resolve()
        assert directory.is_relative_to(M)
        previous = json.loads((directory / 'status.json').read_text())
        assert previous['status'] == 'failed'
        project = Path(previous['project'])
        assert project.is_relative_to(R / 'runs')
    else:
        directory = M / ('sota_duo_queue_' + stamp)
        project = R / 'runs' / ('sota_duo_torch201_' + stamp)
        directory.mkdir()
        project.mkdir()
    singleton = (M / 'sota_duo_queue.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gpu_lock = (M / 'strict_duo_queue.lock').open('a')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    plan = dict(dataset='duo', models=NAMES, seed=42, project=str(project), directory=str(directory),
        after_status=str(options.after_status), single_gpu=True, device=0,
        initialization='historical saved recipes: first five from YAML; RT-DETR and Faster R-CNN from original initial weights',
        loader_optimization='RT-DETR and Faster R-CNN only: benchmark 0/2/4 workers; keep original batch and precision',
        evaluation='original paper test protocol for six Ultralytics models; native COCO evaluator for Faster R-CNN')
    save(directory / (f'plan_retry_{stamp}.json' if options.resume_directory else 'plan.json'), plan)
    save(M / 'sota_duo_latest.json', dict(directory=str(directory), project=str(project), queue_pid=os.getpid()))
    state = dict(status='waiting', queue_pid=os.getpid(), completed=[], completed_tests=[], project=str(project),
        queue_directory=str(directory), scope='DUO seven historical comparators', total=7)
    if options.resume_directory:
        save(directory / f'status_before_retry_{stamp}.json', previous)
        state['completed'] = previous['completed']
        state['completed_tests'] = previous['completed_tests']

    def publish(global_state=False):
        state['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        save(directory / 'status.json', state)
        if global_state:
            save(M / 'training_queue_status.json', state)
            save(M / 'dataset_queue_status.json', state)

    def cancelled():
        return stopped or (directory / 'STOP').exists() or (M / 'sota_duo_STOP').exists()

    while not cancelled():
        before = json.loads(options.after_status.read_text())
        if before['status'] in ('failed', 'stopped_by_user'):
            state['status'] = 'cancelled_after_previous_stop'
            publish()
            return 1
        if before['status'] == 'completed':
            try:
                fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                pass
        publish()
        time.sleep(15)
    else:
        state['status'] = 'stopped_by_user'
        publish()
        return 1

    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', YOLO_AUTOINSTALL='false',
        YOLO_CONFIG_DIR=str(M / 'runtime/config'), MPLCONFIGDIR=str(M / 'runtime/matplotlib'))

    def run(name, kind, command):
        global child
        if cancelled():
            raise InterruptedError('stopped before stage')
        suffix = f'_retry_{stamp}' if options.resume_directory else ''
        log = directory / f'{name}_{kind}{suffix}.log'
        with log.open('x') as stream:
            child = subprocess.Popen(command, cwd=R, env=env, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            state.update(status='running', child_pid=child.pid,
                current=dict(experiment=name, role=name, kind=kind, run_dir=str(project / name), log=str(log)),
                training_seed=42, command=command)
            while True:
                if cancelled() and child.poll() is None:
                    stop(signal.SIGTERM, None)
                code = child.poll()
                result_csv = project / name / 'results.csv'
                rows = list(csv.DictReader(result_csv.open())) if kind == 'train' and result_csv.exists() else []
                state.update(epochs_completed=len(rows), latest_epoch=rows[-1] if rows else None, returncode=code)
                publish(True)
                if code is not None:
                    if code != 0 or cancelled():
                        raise RuntimeError(f'{name} {kind} exited {code}')
                    return
                time.sleep(15)

    summaries = json.loads((directory / 'test_summary.json').read_text()) if options.resume_directory else []
    try:
        for name in NAMES:
            if name in state['completed_tests']:
                continue
            py = MM_PY if name == 'faster_rcnn' else PY
            entry = [py, '-B', '-u', str(M / 'sota_entry.py'), '--model', name, '--project', str(project)]
            run(name, 'preflight', entry + ['--mode', 'preflight', '--cuda-smoke'])
            workers = None
            if name in ('rtdetr_l', 'faster_rcnn'):
                run(name, 'loader_benchmark', entry + ['--mode', 'benchmark'])
                workers = json.loads((project / f'{name}_loader_benchmark.json').read_text())['selected_workers']
            run(name, 'train', entry + ['--mode', 'train'] + (['--workers', str(workers)] if workers is not None else []))
            state['completed'].append(name)
            if name == 'faster_rcnn':
                checkpoints = list((project / name).glob('best_coco_bbox_mAP_epoch_*.pth'))
                assert len(checkpoints) == 1, checkpoints
                run(name, 'test', entry + ['--mode', 'test', '--checkpoint', str(checkpoints[0]), '--workers', str(workers)])
                result = json.loads((project / name / 'test_metrics.json').read_text())
            else:
                checkpoint = project / name / 'weights/best.pt'
                assert checkpoint.exists()
                source = R / 'baselines/duo_sota' / {'ducnet': 'ducnet_official', 'feb_yolo': 'feb_yolo'}[name] if name in ('ducnet', 'feb_yolo') else R
                eval_name = f'sota_duo_torch201_{name}_{stamp}'
                run(name, 'paper_test', [PY, '-B', '-u', str(R / 'tools/evaluate_paper_test.py'),
                    '--model', str(checkpoint), '--data', str(R / 'duo.yaml'), '--name', eval_name,
                    '--source-root', str(source), '--device', '0'])
                result = json.loads((R / f'reports/paper_test_results/raw/{eval_name}.json').read_text())
            state['completed_tests'].append(name)
            summaries.append(dict(model=name, result=result))
            save(directory / 'test_summary.json', summaries)
        state['status'] = 'completed'
        publish(True)
        return 0
    except Exception as error:
        state.update(status='stopped_by_user' if cancelled() else 'failed', error=repr(error))
        publish(True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
