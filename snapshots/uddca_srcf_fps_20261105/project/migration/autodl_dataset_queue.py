"""Switch queues at an experiment boundary: all DUO train/test precedes URPC."""
import argparse
import json
import os
from pathlib import Path
import time

import autodl_retrain as runner

ROOT, MIGRATION = runner.ROOT, runner.MIGRATION


def alive(pid):
    path = Path(f'/proc/{pid}/stat')
    return path.exists() and path.read_text().split()[2] != 'Z'


def prepare():
    old = json.loads((MIGRATION / 'training_queue_status.json').read_text())
    if old['status'] == 'running':
        assert old['current']['dataset'] == 'duo' and old['current']['experiment'] in {'exp109', 'exp126'}, old
        old_parent = int(Path(f"/proc/{old['child_pid']}/stat").read_text().split()[3])
        assert b'autodl_retrain.py' in Path(f'/proc/{old_parent}/cmdline').read_bytes()
        existing = old['completed'] + [old['current']['experiment']]
    else:
        assert old['returncode'] == 75, old
        ready = json.loads((MIGRATION / 'dataset_handoff_ready.json').read_text())
        old_parent, existing = ready['old_parent_pid'], old['completed']
    assert existing in [['exp92', 'exp109'], ['exp92', 'exp109', 'exp126']], existing
    old_project = Path(old['project'])
    path = runner.make_plan([97] + ([] if 'exp126' in existing else [126]) + [152, 149, 150, 151])
    plan = json.loads(path.read_text())
    trains = {r['experiment']: r for r in plan['runs']}
    for record in trains.values():
        record.update(kind='train', task_id='train_' + record['dataset'] + '_' + record['experiment'])
    references = {r['experiment']: r for r in json.loads((MIGRATION / 'uddca_reference.json').read_text())}
    stamp = plan['created']

    def evaluate(dataset, experiment, role, checkpoint, parity=False):
        kind = 'parity' if parity else 'test'
        task_id = f'{kind}_{dataset}_{experiment}'
        name = f'autodl_{task_id}_{stamp}'
        config = ROOT / ('duo.yaml' if dataset == 'duo' else 'urpc2021_nonempty_balanced_811.yaml')
        record = {'kind': kind, 'task_id': task_id, 'experiment': experiment, 'dataset': dataset, 'role': role,
                  'checkpoint': str(checkpoint), 'data': str(config), 'eval_name': name,
                  'result_file': str(ROOT / 'reports/paper_test_results/raw' / (name + '.json')),
                  'run_dir': str(Path(checkpoint).parent.parent),
                  'images': 778 if dataset == 'duo' else 748, 'instances': 7449 if dataset == 'duo' else 5424}
        if parity:
            record['reference'] = references[experiment]
        return record

    old_weight = lambda n: ROOT / 'ultralytics/runs/detect/runs/train' / f'baseline_exp_25-{n}/weights/best.pt'
    new_weight = lambda e: Path(trains[e]['run_dir']) / 'weights/best.pt'
    duo_tests = [
        evaluate('duo', 'exp92', 'baseline', old_project / 'duo_baseline_seed42/weights/best.pt'),
        evaluate('duo', 'exp97', 'uddca_only', new_weight('exp97')),
        evaluate('duo', 'exp109', 'uddca_srcf', old_project / 'duo_uddca_srcf_seed42/weights/best.pt'),
        evaluate('duo', 'exp126', 'uddca_srcf_fps',
                 old_project / 'duo_uddca_srcf_fps_seed42/weights/best.pt' if 'exp126' in existing else new_weight('exp126')),
    ]
    urpc_tests = [evaluate('urpc', e, trains[e]['role'], new_weight(e))
                  for e in ('exp152', 'exp149', 'exp150', 'exp151')]
    plan.update(
        runs=[evaluate('duo', 'exp97', 'uddca_only', old_weight(97), True), trains['exp97']]
             + ([] if 'exp126' in existing else [trains['exp126']])
             + duo_tests
             + [evaluate('urpc', 'exp149', 'uddca_only', old_weight(149), True)]
             + [trains[e] for e in ('exp152', 'exp149', 'exp150', 'exp151')] + urpc_tests,
        duo_tests_required=[r['task_id'] for r in duo_tests],
        training_experiments_total=8, already_trained_or_running=existing,
        old_parent_pid=old_parent, old_project=str(old_project),
        dataset_order=['DUO remaining training', 'DUO four best.pt tests',
                       'URPC old UDDCA parity and four training runs', 'URPC four best.pt tests'])
    runner.write_json(path, plan)
    runner.write_json(MIGRATION / 'dataset_handoff_request.json', {
        'old_parent_pid': old_parent, 'plan': str(path), 'preserve_current_child': old['child_pid'],
        'expected_completed': existing})
    runner.write_json(MIGRATION / 'dataset_queue_status.json', {
        'status': 'waiting_current_duo_experiment', 'plan': str(path),
        'current_child': old['child_pid'], 'old_parent_pid': old_parent,
        'training_experiments_total': 8, 'dataset_order': plan['dataset_order']})
    print('DATASET_ORDER_PLAN=' + str(path), flush=True)


def run():
    request = json.loads((MIGRATION / 'dataset_handoff_request.json').read_text())
    parent = request['old_parent_pid']
    while alive(parent):
        time.sleep(10)
    ready = json.loads((MIGRATION / 'dataset_handoff_ready.json').read_text())
    previous = json.loads((MIGRATION / 'training_queue_status.json').read_text())
    assert ready['old_parent_pid'] == parent
    assert previous['returncode'] == 75 and set(request['expected_completed']).issubset(previous['completed']), previous
    status = {'status': 'running_dataset_order_queue', 'plan': request['plan'],
              'completed_training_before_handoff': request['expected_completed'], 'training_experiments_total': 8}
    runner.write_json(MIGRATION / 'dataset_queue_status.json', status)
    code = runner.run_queue(Path(request['plan']))
    status.update(status='completed' if code == 0 else 'failed', returncode=code)
    runner.write_json(MIGRATION / 'dataset_queue_status.json', status)
    raise SystemExit(code)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    try:
        prepare() if args.prepare else run()
    except Exception as error:
        runner.write_json(MIGRATION / 'dataset_queue_status.json', {
            'status': 'failed', 'reason': repr(error),
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')})
        raise
