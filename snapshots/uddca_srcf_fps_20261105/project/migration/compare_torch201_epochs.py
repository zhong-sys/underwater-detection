"""Compare saved per-epoch numeric records without touching training."""
import csv
import json
from pathlib import Path
import time

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
latest = json.loads((M / 'strict_duo_latest.json').read_text())
current = Path(latest['project']) / 'exp109_duo_srcf/results.csv'
references = {
    'previous_AutoDL': R / 'runs/autodl_retrain_20261030_054159/duo_uddca_srcf_seed42/results.csv',
    'original_Windows': R / 'ultralytics/runs/detect/runs/train/baseline_exp_25-109/results.csv'}

def read(path):
    with path.open() as stream:
        records = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(stream)]
    return {int(float(row['epoch'])): row for row in records if row.get('epoch') and None not in row}

now = read(current)
report = {'collected_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'experiment': 109,
          'current_csv': str(current), 'current_completed_epochs': len(now),
          'precision_note': 'Equality means identical numeric values at saved CSV precision, not internal tensor bitwise equality.',
          'excluded': ['epoch', 'time'], 'comparisons': {}}
flat = []
for label, path in references.items():
    old = read(path)
    epochs = sorted(now.keys() & old.keys())
    fields = sorted((now[epochs[0]].keys() & old[epochs[0]].keys()) - {'epoch', 'time'}) if epochs else []
    differences = []
    identical = []
    max_delta = {key: 0.0 for key in fields}
    for epoch in epochs:
        row = {'reference': label, 'epoch': epoch}
        changed = {}
        for key in fields:
            a, b = float(now[epoch][key]), float(old[epoch][key])
            delta = a - b
            row[key + '_current'] = a
            row[key + '_reference'] = b
            row[key + '_delta'] = delta
            max_delta[key] = max(max_delta[key], abs(delta))
            if a != b:
                changed[key] = {'current': a, 'reference': b, 'delta': delta}
        row['all_metrics_identical'] = not changed
        flat.append(row)
        if changed:
            differences.append({'epoch': epoch, 'changed_fields': changed})
        else:
            identical.append(epoch)
    summary = {'reference_csv': str(path), 'reference_epochs': len(old), 'compared_epochs': len(epochs),
        'compared_fields': fields, 'identical_epochs': identical, 'different_epochs': len(differences),
        'first_difference': differences[0] if differences else None, 'max_absolute_delta': max_delta,
        'learning_rates_identical_all_epochs': all(max_delta[k] == 0 for k in fields if k.startswith('lr/')),
        'per_epoch_differences': differences}
    report['comparisons'][label] = summary
json_path = M / 'torch201_srcf_epoch_comparison.json'
json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
csv_path = M / 'torch201_srcf_epoch_comparison.csv'
if flat:
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
print('EPOCH_COMPARISON', report['collected_at'], 'CURRENT_COMPLETED', len(now), flush=True)
for name, summary in report['comparisons'].items():
    print(name, json.dumps({k: v for k, v in summary.items() if k != 'per_epoch_differences'}), flush=True)
print('REPORT', json_path, csv_path, flush=True)
