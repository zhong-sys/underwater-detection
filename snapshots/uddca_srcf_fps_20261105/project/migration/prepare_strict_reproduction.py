"""Prepare original-entry experiment copies without running training or evaluation."""
import ast
import difflib
import hashlib
import json
from pathlib import Path
import re
import zipfile
import yaml

ROOT = Path('/root/autodl-tmp/underwater/yolo-ce')
M = ROOT / 'migration'
OUT = M / 'strict_entries'
OUT.mkdir(exist_ok=True)
before = json.loads((M / 'strict_inventory_autodl.json').read_text())
original_env = json.loads((M / 'environment_versions.json').read_text())
code = zipfile.ZipFile(ROOT.parent / '01_project_code.zip')
frozen = {n[len('yolo-ce/'):]: code.read(n) for n in code.namelist() if not n.endswith('/')}
diffs = {}
for name, content in frozen.items():
    p = ROOT / name
    if not p.exists() or p.read_bytes() != content:
        diffs[name] = list(difflib.unified_diff(content.decode('utf-8').splitlines(),
                    p.read_text().splitlines() if p.exists() else [], fromfile='snapshot', tofile='AutoDL'))
assert all(name.endswith('.yaml') for name in diffs), diffs.keys()
assert all(not line.startswith(('+', '-')) or line.startswith(('+++', '---')) or
           any(t in line for t in ('D:', 'D:/', '/root/autodl-tmp/'))
           for lines in diffs.values() for line in lines), 'Unexpected non-path source change'

saved = {}
for archive in ('04_weights_and_records.zip', '06_uddca_only_supplement.zip'):
    with zipfile.ZipFile(ROOT.parent / archive) as z:
        for name in z.namelist():
            match = re.search(r'baseline_exp_25-(\d+)/args.yaml$', name)
            if match:
                saved[int(match[1])] = yaml.safe_load(z.read(name))
assert len(saved) == 8
defaults = yaml.safe_load(frozen['ultralytics/cfg/default.yaml'])
roles = {92: ('duo', 'baseline'), 97: ('duo', 'uddca'), 109: ('duo', 'srcf'),
         126: ('duo', 'fps'), 152: ('urpc', 'baseline'), 149: ('urpc', 'uddca'),
         150: ('urpc', 'srcf'), 151: ('urpc', 'fps')}

def change_constants(text, values):
    tree = ast.parse(text)
    lines = text.splitlines(keepends=True)
    edits = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            key = node.targets[0].id
            if key in values:
                edits.append((node.lineno - 1, node.end_lineno, key + ' = ' + repr(values[key]) + '\n'))
    for start, end, replacement in reversed(edits):
        lines[start:end] = [replacement]
    return ''.join(lines)

def align_runtime(text, threads):
    bootstrap = ('import os\n'
        'os.environ.pop("MKL_NUM_THREADS", None)\n'
        'os.environ.pop("OMP_NUM_THREADS", None)\n'
        + ('os.environ["OMP_NUM_THREADS"] = "1"\n' if threads == 1 else '')
        + 'import torch\n'
        + f'torch.set_num_threads({threads})\n'
        + 'torch.set_num_interop_threads(4)\n\n')
    text = text.replace('from ultralytics import YOLO', bootstrap + 'from ultralytics import YOLO', 1)
    return text.replace('if __name__ == "__main__":\n',
        'if __name__ == "__main__":\n    import multiprocessing\n'
        '    multiprocessing.set_start_method("spawn", force=True)\n', 1)

entries = []
for number, (dataset, role) in roles.items():
    old = saved[number]
    model = str(ROOT / Path(old['model'].replace('\\', '/')).name)
    data = str(ROOT / ('duo.yaml' if dataset == 'duo' else 'urpc2021_nonempty_balanced_811.yaml'))
    run_name = f'exp{number}_{dataset}_{role}'
    project = str(ROOT / 'runs/strict_original_entries')
    train = frozen['train.py'].decode('utf-8')
    train = train.replace('ROOT = Path(__file__).resolve().parent', 'ROOT = Path(__file__).resolve().parents[2]')
    train = train.replace('LOCAL_ULTRALYTICS = ROOT / "ultralytics"', 'LOCAL_ULTRALYTICS = ROOT')
    constants = {'DATA': data, 'EPOCHS': old['epochs'], 'IMGSZ': old['imgsz'], 'BATCH': old['batch'],
        'DEVICE': 0, 'WORKERS': old['workers'], 'OPTIMIZER': old['optimizer'], 'LR0': old['lr0'],
        'MOMENTUM': old['momentum'], 'WEIGHT_DECAY': old['weight_decay'], 'SEED': old['seed'],
        'PROJECT': project, 'NAME': run_name, 'EXIST_OK': False}
    train = change_constants(train, constants)
    train = train.replace('YOLO("yolo11n-uddca-srcf-uapc.yaml")', 'YOLO(' + repr(model) + ')')
    assert Path(model).is_file() and Path(data).is_file()
    # Execute the original call with a recorder in place of YOLO; this never imports torch or trains.
    capture = {}
    class Recorder:
        def __init__(self, source):
            capture['model'] = source
        def train(self, **kwargs):
            capture['kwargs'] = kwargs
    tree = ast.parse(train)
    tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == 'ultralytics')]
    exec(compile(tree, '<original-train-call-audit>', 'exec'),
         {'__name__': '__main__', '__file__': str(OUT / f'train_exp{number}.py'), 'YOLO': Recorder})
    effective = {**defaults, **capture['kwargs'], 'model': capture['model']}
    allowed = {'model', 'data', 'project', 'name', 'save_dir', 'device'}
    mismatch = {k: {'original': v, 'entry_effective': effective.get(k)} for k, v in old.items()
                if k not in allowed and effective.get(k) != v}
    assert not mismatch, (number, mismatch)
    train_path = OUT / f'train_exp{number}.py'
    train_path.write_text(align_runtime(train, 1), encoding='utf-8')
    test = frozen['test.py'].decode('utf-8')
    test = test.replace('ROOT = Path(__file__).resolve().parent', 'ROOT = Path(__file__).resolve().parents[2]')
    test = test.replace('LOCAL_ULTRALYTICS = ROOT / "ultralytics"', 'LOCAL_ULTRALYTICS = ROOT')
    checkpoint = str(ROOT / f'ultralytics/runs/detect/runs/train/baseline_exp_25-{number}/weights/best.pt')
    test = change_constants(test, {'MODEL_PATH': checkpoint, 'DATA_PATH': data, 'DEVICE': 0})
    test_path = OUT / f'test_exp{number}.py'
    test_path.write_text(align_runtime(test, 8), encoding='utf-8')
    for p in (train_path, test_path):
        compile(p.read_text(), str(p), 'exec')
    entries.append({'experiment': number, 'dataset': dataset, 'role': role,
        'model': model, 'train_entry': str(train_path), 'test_entry': str(test_path),
        'original_args': old, 'train_effective': effective, 'train_unexpected_differences': mismatch,
        'test_workers': 8, 'test_seed_default': defaults['seed'],
        'test_note': 'Original test.py val() call preserved; device mapped 1 -> 0; defaults not replaced by paper evaluator.'})

actual = []
for record in before['actual_training_args']:
    name = Path(record['file']).parent.name
    dataset = 'duo' if name.startswith('duo_') else 'urpc'
    role = 'fps' if name.endswith('fps_seed42') else ('uddca' if 'uddca_only' in name else ('srcf' if 'srcf' in name else 'baseline'))
    number = next(n for n, pair in roles.items() if pair == (dataset, role))
    old = saved[number]
    current = record['args']
    actual.append({'experiment': number, 'file': record['file'], 'epochs_completed': record['completed_rows'],
       'differences': {k: {'original': v, 'AutoDL': current.get(k)} for k, v in old.items() if current.get(k) != v},
       'extra_fields': {k: {'value': v, 'matches_snapshot_default': defaults.get(k) == v}
                        for k, v in current.items() if k not in old}})
report = {'baseline': 'Migration snapshot plus historical per-experiment args.yaml; historical source commits unavailable',
          'before_environment': before['packages'], 'original_environment': original_env['packages'],
          'code_files_total': len(frozen), 'code_changed_files': diffs,
          'original_train_snapshot_model': 'yolo11n-uddca-srcf-uapc.yaml',
          'actual_prior_training': actual, 'strict_entries': entries,
          'prior_test_effective': before['test_effective'],
          'runtime_alignment': {'original_windows_current_probe': {'train_intraop_threads': 1,
              'test_intraop_threads': 8, 'interop_threads': 4, 'multiprocessing': 'spawn'},
              'AutoDL_prior_shell': {'OMP_NUM_THREADS': '14', 'MKL_NUM_THREADS': '14', 'multiprocessing': 'fork'},
              'strict_entries': {'train_intraop_threads': 1, 'test_intraop_threads': 8,
                  'interop_threads': 4, 'multiprocessing': 'spawn', 'MKL_NUM_THREADS': 'unset'},
              'note': 'Historical shell environment was not archived; reference is current Windows probe.'},
          'platform_limitations': 'Windows/Linux binaries, CPU/BLAS builds and GPU drivers cannot be identical; numeric equality is not guaranteed',
          'training_started': False}
path = M / 'strict_alignment_preparation.json'
path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
(OUT / 'README.txt').write_text(
    'PREPARED ONLY. TRAINING AND QUEUES REMAIN STOPPED.\n'
    'Use train_exp<number>.py only after explicit instruction to train.\n'
    'Each entry preserves the original train.py call and historical experiment model/hyperparameters.\n'
    'test_exp<number>.py preserves original test.py, including workers=8 and framework seed default=0.\n'
    'Defaults point to archived original best.pt; use --model for a new checkpoint.\n'
    'Only paths/output names/device index are adapted. No previous results are overwritten.\n')
print('STRICT_ENTRIES_READY', len(entries), 'NO_TRAINING', flush=True)
print('CODE_FILE_CHANGES_PATH_ONLY', len(diffs), flush=True)
print('REPORT', path, flush=True)
