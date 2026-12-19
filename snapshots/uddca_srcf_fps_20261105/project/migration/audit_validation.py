"""Read-only, sequential validation of existing checkpoints; never start training."""
import gc
import sys
import json
import os
from pathlib import Path
import time

ROOT = Path('/root/autodl-tmp/underwater/yolo-ce')
M = ROOT / 'migration'
runtime = ROOT / 'reports/paper_test_results/runtime'
os.environ.update(YOLO_AUTOINSTALL='false', PYTHONPATH=str(ROOT),
                  YOLO_CONFIG_DIR=str(runtime / 'config'), MPLCONFIGDIR=str(runtime / 'matplotlib'),
                  OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
assert json.loads((M / 'training_queue_status.json').read_text())['status'] == 'stopped_by_user'

sys.path.insert(0,str(ROOT))
import torch
from ultralytics import YOLO
import ultralytics

torch.set_num_threads(1)
assert Path(ultralytics.__file__).resolve() == ROOT / 'ultralytics/__init__.py'
stamp = time.strftime('%Y%m%d_%H%M%S')
out = ROOT / 'reports' / ('validation_reproduction_audit_' + stamp)
out.mkdir(parents=True)
report = {'status': 'running', 'training_started': False, 'torch': torch.__version__,
          'source': ultralytics.__file__, 'split': 'val', 'half': True,
          'imgsz': 640, 'batch': 32, 'rect': True, 'conf': 0.001, 'iou': 0.7,
          'results': [], 'output_directory': str(out)}


def save():
    temp = M / 'validation_reproduction_audit.json.tmp'
    temp.write_text(json.dumps(report, indent=2) + '\n')
    temp.replace(M / 'validation_reproduction_audit.json')


try:
    for number, folder, project in [(109, 'duo_uddca_srcf_seed42', '054159'),
                                     (126, 'duo_uddca_srcf_fps_seed42', '105843')]:
        old = ROOT / f'ultralytics/runs/detect/runs/train/baseline_exp_25-{number}/weights/best.pt'
        new = ROOT / f'runs/autodl_retrain_20261030_{project}/{folder}/weights/best.pt'
        for label, path in [('original', old), ('autodl', new)]:
            report['current'] = f'{number}_{label}'
            save()
            print('VALIDATING_EXISTING_CHECKPOINT', report['current'], flush=True)
            model = YOLO(str(path))
            result = model.val(data=str(ROOT / 'duo.yaml'), split='val', imgsz=640, batch=32,
                               device='0', workers=0, half=True, conf=0.001, iou=0.7,
                               max_det=300, rect=True, augment=False, seed=42, deterministic=True,
                               plots=False, save_json=False, project=str(out), name=report['current'])
            record = {'experiment': number, 'checkpoint_kind': label, 'checkpoint': str(path),
                      'AP50': float(result.box.map50),
                      'mAP50_95': float(result.box.map), 'per_class_AP': result.box.maps.tolist()}
            report['results'].append(record)
            save()
            print('VALIDATION_RESULT', json.dumps(record), flush=True)
            del model, result
            gc.collect()
            torch.cuda.empty_cache()
    report['status'] = 'completed'
    save()
    print('VALIDATION_AUDIT_COMPLETED', flush=True)
except Exception as error:
    report.update(status='failed', error=repr(error))
    save()
    raise
