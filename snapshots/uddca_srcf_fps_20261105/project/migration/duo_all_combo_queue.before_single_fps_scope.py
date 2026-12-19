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
NAMES = ['uddca_all_srcf', 'uddca_all_srcf_fps']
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
    parser.add_argument('--skip-failed', action='store_true')
    parser.add_argument('--models', nargs='+', choices=NAMES, default=NAMES)
    parser.add_argument('--retry-failed', action='store_true')
    parser.add_argument('--faster-workers', type=int, choices=(0,))
    options = parser.parse_args()
    assert not options.skip_failed or options.resume_directory
    stamp = time.strftime('%Y%m%d_%H%M%S')
    if options.resume_directory:
        directory = options.resume_directory.resolve()
        assert directory.is_relative_to(M)
        previous = json.loads((directory / 'status.json').read_text())
        assert previous['status'] in ('failed', 'stopped_by_user', 'completed', 'completed_with_failures')
        project = Path(previous['project'])
        assert project.is_relative_to(R / 'runs')
    else:
        directory = M / ('sota_duo_all_combo_queue_' + stamp)
        project = R / 'runs' / ('sota_duo_all_combo_torch201_' + stamp)
        directory.mkdir()
        project.mkdir()
    singleton = (M / 'sota_duo_all_combo_queue.lock').open('a')
    fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gpu_lock = (M / 'strict_duo_queue.lock').open('a')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    plan = dict(dataset='duo', models=options.models, seed=42, project=str(project), directory=str(directory),
        after_status=str(options.after_status), single_gpu=True, device=0,
        initialization='original DUO train_exp97 entry; only model YAML and output paths change; pretrained=False; FPS v2 enabled only for the second experiment',
        loader_optimization='original workers=8; no loader optimization',
        evaluation='original paper test protocol for six Ultralytics models; native COCO evaluator for Faster R-CNN')
    save(directory / (f'plan_retry_{stamp}.json' if options.resume_directory else 'plan.json'), plan)
    save(M / 'sota_duo_all_combo_latest.json', dict(directory=str(directory), project=str(project), queue_pid=os.getpid()))
    state = dict(status='waiting', queue_pid=os.getpid(), completed=[], completed_tests=[], project=str(project),
        queue_directory=str(directory), scope='DUO full-backbone UDDCA plus SRCF, without/with FPS', total=len(NAMES), failures=[])
    if options.resume_directory:
        save(directory / f'status_before_retry_{stamp}.json', previous)
        state['completed'] = previous['completed']
        state['completed_tests'] = previous['completed_tests']
        state['failures'] = previous.get('failures', [])[:]
        if options.retry_failed:
            state['failures'] = [x for x in state['failures'] if x['model'] not in options.models]
        if options.skip_failed:
            current = previous['current']
            if current['experiment'] not in {item['model'] for item in state['failures']}:
                state['failures'].append(dict(model=current['experiment'], stage=current['kind'],
                    error=previous.get('error'), returncode=previous.get('returncode'), log=current['log']))

    def publish(global_state=False):
        state['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        save(directory / 'status.json', state)
        if global_state:
            save(M / 'training_queue_status.json', state)
            save(M / 'dataset_queue_status.json', state)

    def cancelled():
        return stopped or (directory / 'STOP').exists() or (M / 'sota_duo_all_combo_STOP').exists()

    while not cancelled():
        before = json.loads(options.after_status.read_text())
        if before['status'] in ('stopped_by_user', 'cancelled_after_previous_stop'):
            state['status'] = 'cancelled_after_previous_stop'
            publish()
            return 1
        if before['status'] in ('completed', 'completed_with_failures'):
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
                time.sleep(5)

    summary_path = directory / 'test_summary.json'
    assert summary_path.exists() or not state['completed_tests'], 'Missing summary for completed tests'
    summaries = json.loads(summary_path.read_text()) if options.resume_directory and summary_path.exists() else []

    def experiment(name):
            py = MM_PY if name == 'faster_rcnn' else PY
            entry = [py, '-B', '-u', str(M / 'duo_all_combo_entry.py'), '--model', name, '--project', str(project)]
            run(name, 'preflight', entry + ['--mode', 'preflight', '--cuda-smoke'])
            workers = None
            if name == 'faster_rcnn' and options.faster_workers is not None:
                workers = options.faster_workers
            elif name in ('rtdetr_l', 'faster_rcnn'):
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
                run(name, 'original_test', [PY, '-B', '-u', str(M / 'strict_entries/test_exp97.py'), '--model', str(checkpoint)])
                eval_name = f'sota_duo_all_combo_torch201_{name}_{stamp}'
                run(name, 'paper_test', [PY, '-B', '-u', str(R / 'tools/evaluate_paper_test.py'),
                    '--model', str(checkpoint), '--data', str(R / 'duo.yaml'), '--name', eval_name,
                    '--source-root', str(source), '--device', '0'])
                result = json.loads((R / f'reports/paper_test_results/raw/{eval_name}.json').read_text())
            state['completed_tests'].append(name)
            summaries.append(dict(model=name, result=result))
            save(directory / 'test_summary.json', summaries)

    for name in options.models:
        if name in state['completed_tests'] or name in {item['model'] for item in state['failures']}:
            continue
        try:
            experiment(name)
        except Exception as error:
            # Release every process from this stage before starting the next model.
            if child is not None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            if cancelled():
                state.update(status='stopped_by_user', error=repr(error))
                publish(True)
                return 1
            current = state.get('current', {})
            state['failures'].append(dict(model=name, stage=current.get('kind'), error=repr(error),
                returncode=state.get('returncode'), log=current.get('log')))
            save(directory / 'failures.json', state['failures'])
            state.update(status='skipping_failed_experiment', error=repr(error))
            publish(True)
            print('SKIPPED_FAILED_EXPERIMENT', name, repr(error), flush=True)
    state['status'] = 'completed_with_failures' if state['failures'] else ('completed' if len(state['completed_tests']) == len(NAMES) else 'subset_completed')
    publish(True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
