"""Read-only environment/code inventory; output is kept outside original project sources."""
import argparse
import ast
import contextlib
import hashlib
import importlib
import importlib.metadata as metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--remote', action='store_true')
options = parser.parse_args()
root = options.root.resolve()
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
if options.remote:
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    os.environ['YOLO_CONFIG_DIR'] = str(root / 'reports/paper_test_results/runtime/config')
    os.environ['MPLCONFIGDIR'] = str(root / 'reports/paper_test_results/runtime/matplotlib')
    sys.path.insert(0, str(root))

result = {'collected_at': time.strftime('%Y-%m-%d %H:%M:%S %z'),
          'root': str(root), 'python': sys.version, 'python_executable': sys.executable,
          'platform': platform.platform(), 'packages': {}, 'runtime': {}, 'code_files': {},
          'entry_sources': {}, 'actual_training_args': [], 'queued_recipes': []}
for d in metadata.distributions():
    key = d.metadata['Name'].lower().replace('_', '-').replace('.', '-')
    result['packages'][key] = {'name': d.metadata['Name'], 'version': d.version}

for name in ('torch', 'torchvision', 'numpy', 'cv2', 'thop'):
    try:
        module = importlib.import_module(name)
        record = {'version': getattr(module, '__version__', None), 'file': getattr(module, '__file__', None)}
        if name == 'torch':
            record.update(cuda=module.version.cuda, cudnn=module.backends.cudnn.version(),
                          git_version=module.version.git_version, build=module.__config__.show())
        if name == 'numpy':
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                module.show_config()
            record['build'] = stream.getvalue()
        result['runtime'][name] = record
    except Exception as error:
        result['runtime'][name] = {'error': repr(error)}
try:
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=index,name,driver_version,memory.total',
                          '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
    result['gpu_inventory_current_probe'] = gpu.stdout.strip() or gpu.stderr.strip()
except Exception as error:
    result['gpu_inventory_current_probe'] = repr(error)

skip_dirs = {'runs', 'datasets', '__pycache__', '.git', '.pytest_cache', '.mypy_cache',
             '.ruff_cache', '.ipynb_checkpoints', 'node_modules', '.venv', 'venv'}
skip_suffixes = {'.pyc', '.pyo', '.cache', '.pt', '.pth', '.onnx', '.engine', '.log', '.tmp', '.bak'}
paths = [p for p in root.iterdir() if p.is_file() and p.suffix.lower() in
         {'.py', '.yaml', '.yml', '.toml', '.txt', '.md', '.sh', '.ps1'} and p.name not in {'AGENTS.md', 'CLAUDE.md'}]
for folder in ('ultralytics', 'tools', 'configs'):
    for directory, dirs, names in os.walk(root / folder):
        dirs[:] = sorted(d for d in dirs if d not in skip_dirs and not d.startswith('.'))
        paths.extend(Path(directory) / name for name in sorted(names)
                     if Path(name).suffix.lower() not in skip_suffixes)
for path in sorted(paths):
    relative = path.relative_to(root).as_posix()
    data = path.read_bytes()
    result['code_files'][relative] = {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)}
for relative in ('train.py', 'test.py', 'tools/evaluate_paper_test.py', 'ultralytics/cfg/default.yaml',
                 'migration/autodl_retrain.py', 'migration/autodl_dataset_queue.py', 'migration/autodl_prepare.py'):
    path = root / relative
    if path.is_file():
        result['entry_sources'][relative] = path.read_text(encoding='utf-8')

if options.remote:
    import yaml
    for path in sorted((root / 'runs').glob('autodl_retrain_*/*/args.yaml')):
        rows = path.parent / 'results.csv'
        result['actual_training_args'].append({'file': str(path),
            'completed_rows': max(0, len(rows.read_text().splitlines()) - 1) if rows.exists() else 0,
            'args': yaml.safe_load(path.read_text())})
    migration = root / 'migration'
    request = json.loads((migration / 'dataset_handoff_request.json').read_text())
    plan = json.loads(Path(request['plan']).read_text())
    for row in plan['runs']:
        if row.get('kind') == 'train':
            result['queued_recipes'].append({'experiment': row['experiment'], 'file': row['recipe'],
                'args': json.loads(Path(row['recipe']).read_text())})
    result['dataset_plan'] = plan
    result['training_status'] = json.loads((migration / 'training_queue_status.json').read_text())
    result['queue_status'] = json.loads((migration / 'dataset_queue_status.json').read_text())

    # Resolve what the legacy test.py call would pass to the same frozen framework, without evaluating images.
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    constants = {}
    for node in ast.parse(result['entry_sources']['test.py']).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = node.value.value
    model = YOLO(str(root / 'ultralytics/runs/detect/runs/train/baseline_exp_25-109/weights/best.pt'))
    legacy = dict(data=constants['DATA_PATH'], split=constants['SPLIT'], imgsz=constants['IMG_SIZE'],
                  batch=constants['BATCH'], device=constants['DEVICE'], workers=constants['WORKERS'], plots=False)
    paper = dict(data=str(root / 'duo.yaml'), split='test', imgsz=640, batch=16, device='0', workers=0,
                 plots=False, conf=0.001, iou=0.7, max_det=300, rect=True, augment=False, half=False,
                 seed=42, deterministic=True, save_json=False)
    result['test_effective'] = {}
    for label, arguments in [('legacy_test_py_defaults', legacy), ('paper_evaluation_used', paper)]:
        args = vars(get_cfg(overrides={**model.overrides, 'rect': True, **arguments, 'mode': 'val'}))
        if args['conf'] is None:
            args['conf'] = 0.001  # DetectionValidator initialization, YOLO11 non-end2end.
        result['test_effective'][label] = args
    result['ultralytics_loaded_source'] = str(sys.modules['ultralytics'].__file__)
    result['ultralytics_source_version'] = sys.modules['ultralytics'].__version__

options.out.parent.mkdir(parents=True, exist_ok=True)
options.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
print('INVENTORY_SAVED', options.out, 'code_files=', len(result['code_files']), 'packages=', len(result['packages']))
