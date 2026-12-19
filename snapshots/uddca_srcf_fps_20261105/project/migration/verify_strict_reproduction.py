"""Read-only verification after dependency alignment; never launches training."""
import importlib.metadata as md
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile
import zlib

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ['YOLO_AUTOINSTALL'] = 'false'
os.environ['YOLO_CONFIG_DIR'] = str(M / 'runtime/config')
os.environ['MPLCONFIGDIR'] = str(M / 'runtime/matplotlib')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
original = json.loads((M / 'environment_versions.json').read_text())['packages']
current = {d.metadata['Name'].lower().replace('_', '-').replace('.', '-'): d.version for d in md.distributions()}
diff = {k: {'original': v['version'], 'current': current.get(k)} for k, v in original.items()
        if current.get(k) != v['version']}
extra = {k: v for k, v in current.items() if k not in original}
assert not diff and not extra, (diff, extra)
import cv2
import numpy as np
import torch
import torchvision
import torchaudio
import thop
import ultralytics
import mmcv
from mmcv.ops import nms
assert Path(ultralytics.__file__).resolve() == R / 'ultralytics/__init__.py'
assert torch.__version__ == '1.13.1+cu117' and torchvision.__version__ == '0.14.1+cu117'
assert np.__version__ == '1.26.4' and cv2.__version__ == '4.13.0' and thop.__version__ == '2.0.19'
image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
ok, encoded = cv2.imencode('.jpg', image)
assert ok and cv2.imdecode(encoded, cv2.IMREAD_COLOR).shape == image.shape
_, kept = nms(torch.tensor([[0., 0., 8., 8.], [1., 1., 9., 9.]]), torch.tensor([.9, .8]), .5)
assert kept.numel() == 1
report = json.loads((M / 'strict_alignment_preparation.json').read_text())
report.update(after_environment=current, environment_version_differences=diff,
              extra_distributions=extra, exact_package_versions_matched=len(original),
              custom_ultralytics_import=ultralytics.__file__,
              runtime={'torch': torch.__version__, 'torchvision': torchvision.__version__,
                       'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
                       'opencv': cv2.__version__, 'numpy': np.__version__, 'thop': thop.__version__,
                       'mmcv': mmcv.__version__, 'torchaudio': torchaudio.__version__},
              smoke_checks={'opencv_jpeg_roundtrip': True, 'mmcv_nms_cpu': True})
print('ENVIRONMENT_MATCHED', len(original), 'CUSTOM_SOURCE', ultralytics.__file__, flush=True)
checks = {}
for archive in ('02_dataset_DUO_811.zip', '03_dataset_URPC2021.zip',
                '04_weights_and_records.zip', '06_uddca_only_supplement.zip'):
    count = 0
    problems = []
    with zipfile.ZipFile(R.parent / archive) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            target = R.parent / info.filename
            if not target.is_file():
                problems.append({'file': info.filename, 'reason': 'missing'})
                continue
            # Original saved args.yaml had authorized platform path substitutions.
            if info.filename.endswith('/args.yaml'):
                continue
            if target.stat().st_size != info.file_size:
                problems.append({'file': info.filename, 'reason': 'size'})
                continue
            crc = 0
            with target.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    crc = zlib.crc32(block, crc)
            if crc & 0xffffffff != info.CRC:
                problems.append({'file': info.filename, 'reason': 'crc32'})
            count += 1
    checks[archive] = {'checked_files': count, 'mismatches': problems}
    print('ARCHIVE_VERIFIED', archive, count, 'mismatches', len(problems), flush=True)
report['archive_content_verification'] = checks
report['pip_check'] = subprocess.run([sys.executable, '-m', 'pip', 'check'], text=True,
                                     capture_output=True).stdout.strip()
report['gpu_status'] = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used',
    '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
report['queue_status'] = json.loads((M / 'dataset_queue_status.json').read_text())['status']
report['training_status'] = json.loads((M / 'training_queue_status.json').read_text())['status']
report['process_snapshot'] = subprocess.run(['ps', '-eo', 'pid,args'], capture_output=True, text=True).stdout
assert report['queue_status'] == report['training_status'] == 'stopped_by_user'
report['content_verification_passed'] = all(not item['mismatches'] for item in checks.values())
report['training_started'] = False
path = M / 'strict_alignment_final.json'
path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
(M / 'requirements-strict-original.lock.txt').write_text(''.join(
    v['name'] + '==' + v['version'] + '\n' for k, v in sorted(original.items())))
print('FINAL_REPORT', path, 'CONTENT_PASS', report['content_verification_passed'], flush=True)
print('PIP_CHECK', report['pip_check'], flush=True)
print('GPU', report['gpu_status'], 'TRAINING_STOPPED', flush=True)
