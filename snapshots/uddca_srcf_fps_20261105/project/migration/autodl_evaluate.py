"""Run existing fixed-protocol evaluations and gate retraining on migration parity."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/root/autodl-tmp/underwater/yolo-ce')
MIGRATION = ROOT / 'migration'
REFERENCE = json.loads((MIGRATION / 'original_test_reference.json').read_text(encoding='utf-8'))
assert json.loads((MIGRATION / 'autodl_preflight.json').read_text())['status'] == 'passed'
os.environ.update(YOLO_AUTOINSTALL='false', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT))
stamp = time.strftime('%Y%m%d_%H%M%S')
results = []
differences = []


def write_status(status, **extra):
    (MIGRATION / 'evaluation_status.json').write_text(json.dumps({
        'status': status, 'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'finished': len(results), 'total': len(REFERENCE), **extra}, indent=2) + '\n')


for ref in REFERENCE:
    experiment = ref['experiment']
    dataset = 'duo' if ref['dataset'] == 'DUO' else 'urpc'
    name = f'autodl_{dataset}_{experiment}_seed42_{stamp}'
    weight = ROOT / 'ultralytics/runs/detect/runs/train' / ('baseline_exp_25-' + experiment[3:]) / 'weights/best.pt'
    config = ROOT / ('duo.yaml' if dataset == 'duo' else 'urpc2021_nonempty_balanced_811.yaml')
    log = MIGRATION / (name + '.log')
    write_status('running', experiment=experiment, dataset=dataset, log=str(log))
    command = [sys.executable, '-B', '-u', str(ROOT / 'tools/evaluate_paper_test.py'),
               '--model', str(weight), '--data', str(config), '--name', name,
               '--device', '0', '--source-root', str(ROOT)]
    print('EVALUATING', dataset, experiment, 'log=', log, flush=True)
    with log.open('w') as stream:
        process = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if process.returncode:
        write_status('failed', experiment=experiment, log=str(log), returncode=process.returncode)
        raise SystemExit(process.returncode)
    raw = ROOT / 'reports/paper_test_results/raw' / (name + '.json')
    result = json.loads(raw.read_text(encoding='utf-8'))
    counts_match = result['images'] == int(ref['images']) and result['instances'] == int(ref['instances'])
    metrics_pass = True
    for metric in ('AP50', 'mAP50_95'):
        difference = abs(float(result[metric]) - float(ref[metric]))
        passed = difference <= 0.002
        metrics_pass = metrics_pass and passed
        differences.append({'dataset': dataset, 'experiment': experiment, 'metric': metric,
                            'reference': float(ref[metric]), 'autodl': result[metric],
                            'absolute_difference': difference, 'passed': passed})
    item = {'dataset': dataset, 'experiment': experiment, 'model': ref['model_role'],
            'passed': counts_match and metrics_pass, 'counts_match': counts_match,
            'original': ref, 'autodl_result': result, 'result_file': str(raw), 'log': str(log)}
    results.append(item)
    print('EVALUATED', experiment, 'passed=', item['passed'], flush=True)

passed = all(row['passed'] for row in results)
report = {'passed': passed, 'tolerance_absolute': 0.002,
          'metrics_checked': ['AP50', 'mAP50_95'], 'counts_must_match': True,
          'results': results, 'differences': differences, 'training_started': False}
(MIGRATION / 'evaluation_comparison.json').write_text(json.dumps(report, indent=2) + '\n')
with (MIGRATION / 'evaluation_comparison.csv').open('w', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(differences[0]))
    writer.writeheader()
    writer.writerows(differences)
write_status('passed' if passed else 'mismatch', comparison=str(MIGRATION / 'evaluation_comparison.json'))
print('EVALUATION_PARITY_PASSED' if passed else 'EVALUATION_PARITY_MISMATCH', flush=True)
raise SystemExit(0 if passed else 3)
