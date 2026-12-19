"""Prepare the remote migration copy without changing torch or model mechanisms."""
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path('/root/autodl-tmp/underwater/yolo-ce')
MIGRATION = ROOT / 'migration'
PYTHON = Path('/root/miniconda3/envs/ducnet/bin/python')
assert Path(sys.executable).resolve() == PYTHON.resolve(), sys.executable
MIGRATION.mkdir(exist_ok=True)
os.environ.update(YOLO_AUTOINSTALL='false', PYTHONDONTWRITEBYTECODE='1',
                  YOLO_CONFIG_DIR=str(MIGRATION / 'runtime/config'),
                  MPLCONFIGDIR=str(MIGRATION / 'runtime/matplotlib'),
                  PYTHONPATH=str(ROOT))


def save(name, value):
    (MIGRATION / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def installed():
    return {d.metadata['Name'].lower().replace('_', '-'): d.version for d in metadata.distributions()}


before = installed()
protected = {k: before[k] for k in ('torch', 'torchvision', 'torchaudio') if k in before}
save('autodl_environment_before.json', {'python': sys.version, 'packages': before, 'protected': protected})
assert protected['torch'] == '1.13.1+cu117'
assert protected['torchvision'] == '0.14.1+cu117'
print('Installing non-torch dependencies with --no-deps', flush=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                '--no-deps', '-r', str(MIGRATION / 'requirements-linux.txt')], check=True)
after = installed()
assert {k: after[k] for k in protected} == protected, 'Protected PyTorch package changed'
save('autodl_environment_after.json', {'python': sys.version, 'packages': after, 'protected': protected})
subprocess.run([sys.executable, '-m', 'pip', 'check'], check=True)

mapping = [('D:/duo/DUO_811', str(ROOT.parent / 'datasets/DUO_811')),
           ('D:/yolo-ce/datasets', str(ROOT.parent / 'datasets')),
           ('D:/yolo-ce', str(ROOT))]
windows_path = re.compile(r'[Dd]:[\\/][^\r\n\"\x27#]+')


def mapped(match):
    original = match.group(0)
    path = original.replace('\\', '/')
    for prefix, target in mapping:
        if path.lower() == prefix.lower() or path.lower().startswith(prefix.lower() + '/'):
            return target + path[len(prefix):]
    return original


changed, remaining = [], []
for path in sorted(ROOT.rglob('*.yaml')):
    relative = path.relative_to(ROOT)
    if 'path_backups' in relative.parts:
        continue
    if relative.parts[0] == 'migration' and path.name not in {'duo.autodl.yaml', 'urpc2021.autodl.yaml'}:
        continue
    content = path.read_text(encoding='utf-8')
    revised = windows_path.sub(mapped, content)
    revised = revised.replace(str(ROOT / 'datasets') + '/', str(ROOT.parent / 'datasets') + '/')
    if relative.parts[0] == 'migration':
        revised = revised.replace('/root/autodl-tmp/datasets/', str(ROOT.parent / 'datasets') + '/')
    if revised != content:
        backup = MIGRATION / 'path_backups' / relative
        backup.parent.mkdir(parents=True, exist_ok=True)
        if not backup.exists():
            shutil.copyfile(path, backup)
        path.write_text(revised, encoding='utf-8')
        changed.append(str(relative))
    for line_number, line in enumerate(revised.splitlines(), 1):
        if windows_path.search(line):
            remaining.append({'file': str(relative), 'line': line_number, 'text': line.strip()})
save('path_migration_report.json', {'changed': changed, 'unmapped_inactive_dataset_references': remaining})

import yaml

counts = {}
for filename, key in [('duo.yaml', 'DUO_811'), ('urpc2021_nonempty_balanced_811.yaml', 'urpc2021_nonempty_balanced_811')]:
    config = yaml.safe_load((ROOT / filename).read_text(encoding='utf-8'))
    dataset = ROOT.parent / 'datasets' / key
    assert Path(config['path']).resolve() == dataset.resolve(), config
    counts[key] = {}
    for split in ('train', 'val', 'test'):
        directory = dataset / config[split]
        images = [p for p in directory.rglob('*') if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}]
        labels = list((dataset / 'labels' / split).rglob('*.txt'))
        counts[key][split] = {'images': len(images), 'labels': len(labels)}
        expected = json.loads((MIGRATION / 'dataset_summary.json').read_text(encoding='utf-8'))[key]['splits'][split]
        assert len(images) == expected['images'] and len(labels) == expected['labels'], (key, split)
save('autodl_dataset_counts.json', counts)

sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torchvision
import ultralytics
from ultralytics.nn.modules import CSP_UDDCAConv, SRCF
from ultralytics.utils.loss import v8DetectionLoss
import inspect

source = Path(ultralytics.__file__).resolve()
assert source == (ROOT / 'ultralytics/__init__.py').resolve(), source
assert 'fps_variant' in inspect.getsource(v8DetectionLoss), 'FPS implementation missing'
assert torch.__version__ == protected['torch']
assert torchvision.__version__ == protected['torchvision']
assert torch.cuda.is_available(), 'CUDA unavailable'
assert torch.from_numpy(np.array([1.0], dtype=np.float32)).item() == 1.0
boxes = torch.tensor([[0., 0., 10., 10.], [0., 0., 9., 9.]], device='cuda')
scores = torch.tensor([0.9, 0.8], device='cuda')
assert torchvision.ops.nms(boxes, scores, 0.5).tolist() == [0]
save('autodl_preflight.json', {
    'status': 'passed', 'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
    'python_executable': sys.executable, 'torch': torch.__version__,
    'torchvision': torchvision.__version__, 'numpy': np.__version__,
    'gpu': torch.cuda.get_device_name(0), 'ultralytics_source': str(source),
    'ultralytics_version': ultralytics.__version__, 'custom_modules': ['CSP_UDDCAConv', 'SRCF', 'FPS'],
    'changed_path_files': changed, 'training_started': False,
})
print('AUTODL_PREPARE_PASSED', flush=True)
