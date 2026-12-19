"""Prepare existing single-module DUO controls without changing model sources."""
import ast
import argparse
import hashlib
import json
from pathlib import Path
import sys

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
sys.path.insert(0, str(R))

import torch
import yaml
import ultralytics
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg

torch.set_num_threads(1)
parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=('duo', 'urpc'), default='duo')
parser.add_argument('--controls', nargs='+', choices=('srcf_only', 'fps_only', 'dca_only', 'dca_srcf'), default=['srcf_only', 'fps_only'])
options = parser.parse_args()
dataset = options.dataset
baseline_number = 92 if dataset == 'duo' else 152
assert Path(ultralytics.__file__).resolve() == R / 'ultralytics/__init__.py'
assert torch.__version__ == '2.0.1+cu117'
baseline = yaml.safe_load((R / 'yolo11.yaml').read_text())
report = {'python': sys.executable, 'torch': torch.__version__, 'source': ultralytics.__file__, 'controls': {}}
specifications = {
    'srcf_only': ('yolo11n-srcf-p5p4-only.yaml', '2e663c2a681d98f20de01417a4fbd555b63a68d568ef027f0501854b9d68864f'),
    'fps_only': ('yolo11n-fps-only.yaml', '0f06fb82d0d466bddc26727dc105bc9b03318234ad060c9cddb127d03959f5ad'),
    'dca_only': ('yolo11n-dcaconv.yaml', '73859a386e04f76bd6dcd1e0c65f31fa3e957fb2c82a330c485e8ba0683125c4'),
    'dca_srcf': ('yolo11n-dca-srcf-p5p4-only.yaml', '45717f1ccc9833afb1605f957a73c2b04dca3e1968065f41838cf9d372f1bac0'),
}
for role, (filename, digest) in specifications.items():
    if role not in options.controls:
        continue
    path = R / filename
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    config = yaml.safe_load(path.read_text())
    if role.startswith('dca_'):
        assert [i for i, (a, b) in enumerate(zip(config['backbone'], baseline['backbone'])) if a != b] == [2, 4]
        assert all(config['backbone'][i][2] == 'CSP_DCAConv' for i in (2, 4))
        assert hashlib.sha256((R / 'ultralytics/nn/modules/uddca.py').read_bytes()).hexdigest() == '9203c8bd5684176803bb04cedfda3fd220ee6199bf12adfda9aced52d4f7a2e1'
    else:
        assert config['backbone'] == baseline['backbone']
    differences = [i for i, (a, b) in enumerate(zip(config['head'], baseline['head'])) if a != b]
    assert len(config['head']) == len(baseline['head'])
    if role in ('srcf_only', 'dca_srcf'):
        assert differences == [1]
        assert config['head'][1] == [[-1, 6], 1, 'SRCF', []]
        assert not config.get('fps', {}).get('enabled', False)
    elif role == 'fps_only':
        assert not differences
        assert config['fps']['enabled'] and config['fps']['variant'] == 'v2'
    else:
        assert not differences and not config.get('fps', {}).get('enabled', False)
    model = DetectionModel(str(path), nc=4, verbose=False).eval()
    with torch.no_grad():
        prediction = model(torch.zeros(1, 3, 640, 640))[0]
    assert prediction.shape == (1, 8, 8400) and torch.isfinite(prediction).all()
    model.args = get_cfg()
    loss = model.init_criterion()
    assert loss.fps_enabled == (role == 'fps_only')
    assert sum(type(module).__name__ == 'SRCF' for module in model.modules()) == (role in ('srcf_only', 'dca_srcf'))
    if role.startswith('dca_'):
        modules = [module for module in model.modules() if type(module).__name__ == 'CSP_DCAConv']
        assert len(modules) == 2 and all(type(module).__module__ == 'ultralytics.nn.modules.uddca' for module in modules)
        assert not any(type(module).__name__ == 'CSP_UDDCAConv' for module in model.modules())
    text = (M / f'strict_entries/train_exp{baseline_number}.py').read_text()
    text = text.replace(repr(str(R / 'yolo11.yaml')), repr(str(path)))
    text = text.replace(f"NAME = 'exp{baseline_number}_{dataset}_baseline'", f"NAME = '{dataset}_{role}'")
    assert f"NAME = '{dataset}_{role}'" in text
    ast.parse(text)
    control = role if dataset == 'duo' else f'urpc_{role}'
    entry = M / f'strict_entries/train_exp{control}.py'
    assert not entry.exists()
    entry.write_text(text)
    test = M / f'strict_entries/test_exp{control}.py'
    assert not test.exists()
    test.write_bytes((M / f'strict_entries/test_exp{baseline_number}.py').read_bytes())
    report['controls'][role] = {'yaml': filename, 'sha256': digest, 'head_changes': differences,
        'prediction_shape': list(prediction.shape), 'fps_enabled': loss.fps_enabled,
        'parameters': sum(p.numel() for p in model.parameters()), 'entry': str(entry)}
report['status'] = 'passed'
kind = 'dca' if any(role.startswith('dca_') for role in options.controls) else 'single'
(M / f'{dataset}_{kind}_controls_preflight.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
