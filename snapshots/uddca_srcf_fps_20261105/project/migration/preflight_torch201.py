"""Verify an isolated framework change against archived source and original checkpoints."""
import gc
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import zipfile

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
OUT = M / 'env_torch201_checks'
OUT.mkdir(exist_ok=True)
os.environ.pop('MKL_NUM_THREADS', None)
os.environ.update(OMP_NUM_THREADS='1', YOLO_AUTOINSTALL='false', PYTHONDONTWRITEBYTECODE='1',
    YOLO_CONFIG_DIR=str(M / 'runtime/config'), MPLCONFIGDIR=str(M / 'runtime/matplotlib'))
sys.path.insert(0, str(R))
report = {'status': 'running', 'training_started': False, 'python_executable': sys.executable,
          'python': sys.version, 'platform': platform.platform(), 'results': [],
          'created': time.strftime('%Y-%m-%d %H:%M:%S')}

def save():
    path = M / 'env_torch201_preflight.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)

try:
    original = json.loads((M / 'environment_versions.json').read_text())['packages']
    packages = {d.metadata['Name'].lower().replace('_', '-').replace('.', '-'): d.version for d in md.distributions()}
    report['packages'] = packages
    report['changed_existing_packages'] = {k: {'original': v['version'], 'new': packages.get(k)}
        for k, v in original.items() if packages.get(k) != v['version']}
    report['added_packages'] = {k: v for k, v in packages.items() if k not in original}
    assert set(report['changed_existing_packages']) == {'torch', 'torchvision', 'torchaudio'}
    import numpy as np
    import cv2
    import torch
    import torchvision
    import torchaudio
    import thop
    import mmcv
    from mmcv.ops import nms as mmcv_nms
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import init_seeds
    assert torch.__version__.startswith('2.0.1') and torchvision.__version__.startswith('0.15.2')
    assert torchaudio.__version__.startswith('2.0.2') and torch.version.cuda == '11.7'
    assert np.__version__ == '1.26.4' and cv2.__version__ == '4.13.0' and thop.__version__ == '2.0.19'
    assert Path(ultralytics.__file__).resolve() == R / 'ultralytics/__init__.py'
    torch.set_num_threads(1)
    init_seeds(42, deterministic=True)
    report['runtime'] = {'torch': torch.__version__, 'torchvision': torchvision.__version__,
        'torchaudio': torchaudio.__version__, 'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(), 'gpu': torch.cuda.get_device_name(0),
        'custom_ultralytics_source': ultralytics.__file__, 'numpy': np.__version__,
        'opencv': cv2.__version__, 'mmcv': mmcv.__version__, 'thop': thop.__version__}
    report['determinism_effective'] = {'algorithms_enabled': torch.are_deterministic_algorithms_enabled(),
        'warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cublas_workspace': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'note': 'Unmodified project enables these for torch>=2.0 with original deterministic=True; torch1.13 skipped that branch.'}
    boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]], device='cuda')
    scores = torch.tensor([.9, .8], device='cuda')
    assert torchvision.ops.nms(boxes, scores, .5).numel() == 1
    assert mmcv_nms(boxes.cpu(), scores.cpu(), .5)[1].numel() == 1
    report['compiled_ops_passed'] = True
    changed = []
    audited = 0
    with zipfile.ZipFile(R.parent / '01_project_code.zip') as archive:
        for name in archive.namelist():
            if name.endswith('/'):
                continue
            relative = name[len('yolo-ce/'):]
            if relative.endswith('.py') or relative.startswith('yolo11') and relative.endswith('.yaml'):
                assert (R / relative).read_bytes() == archive.read(name), relative
                audited += 1
    report['source_files_identical_to_snapshot'] = audited
    print('ENVIRONMENT_AND_SOURCE_PASSED', json.dumps(report['runtime']), flush=True)
    print('DETERMINISM_EFFECTIVE', json.dumps(report['determinism_effective']), flush=True)
    save()
    references = {int(r['experiment'][3:]): r for r in json.loads((M / 'original_test_reference.json').read_text())
                  if r['dataset'] == 'DUO'}
    for number in (109, 126):
        checkpoint = R / f'ultralytics/runs/detect/runs/train/baseline_exp_25-{number}/weights/best.pt'
        model = YOLO(str(checkpoint))
        metrics = model.val(data=str(R / 'duo.yaml'), split='test', imgsz=640, batch=16,
            device='0', workers=0, conf=.001, iou=.7, max_det=300, rect=True, augment=False,
            half=False, seed=42, deterministic=True, plots=False, save_json=False,
            project=str(OUT), name=f'original_exp{number}', exist_ok=False)
        result = {'experiment': number, 'checkpoint': str(checkpoint), 'AP50': float(metrics.box.map50),
            'mAP50_95': float(metrics.box.map), 'reference_AP50': float(references[number]['AP50']),
            'reference_mAP50_95': float(references[number]['mAP50_95'])}
        result['absolute_delta'] = {key: abs(result[key] - result['reference_' + key])
                                    for key in ('AP50', 'mAP50_95')}
        result['passed'] = all(value <= .002 for value in result['absolute_delta'].values())
        report['results'].append(result)
        save()
        print('OLD_WEIGHT_TEST', json.dumps(result), flush=True)
        del model, metrics
        gc.collect()
        torch.cuda.empty_cache()
    assert all(r['passed'] for r in report['results']), 'Original-weight evaluation parity failed'
    # Preserve evidence that the old environment was not overwritten.
    original_probe = subprocess.run(['/root/miniconda3/envs/ducnet/bin/python', '-B', '-c',
        "import importlib.metadata as m,json;print(json.dumps({d.metadata['Name'].lower().replace('_','-').replace('.','-'):d.version for d in m.distributions()}))"],
        check=True, capture_output=True, text=True)
    original_packages = json.loads(original_probe.stdout)
    assert all(original_packages.get(k) == v['version'] for k, v in original.items())
    report['original_environment_versions_verified_unchanged'] = True
    report['status'] = 'passed'
    save()
    (M / 'env_torch201_versions.lock.txt').write_text(''.join(k + '==' + v + '\n' for k, v in sorted(packages.items())))
    print('PREFLIGHT_PASSED_NO_TRAINING', flush=True)
except Exception as error:
    report.update(status='failed', error=repr(error))
    save()
    raise
