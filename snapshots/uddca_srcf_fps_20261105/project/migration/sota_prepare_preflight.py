"""CPU comparator checks before enqueueing; no training or CUDA workload."""
import json
from pathlib import Path
import subprocess

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
PY = '/root/autodl-tmp/underwater/envs/ducnet_torch201/bin/python'
MM_PY = '/root/autodl-tmp/underwater/envs/mmdet_torch201/bin/python'
project = M / 'sota_preflight_runtime'
project.mkdir(exist_ok=True)
results = []
for name in ('yolov8n', 'yolov10n', 'yolo_ce', 'ducnet', 'feb_yolo', 'rtdetr_l', 'faster_rcnn'):
    with (project / f'{name}.log').open('w') as stream:
        command = [MM_PY if name == 'faster_rcnn' else PY, '-B', '-u', str(M / 'sota_entry.py'),
            '--model', name, '--mode', 'preflight', '--project', str(project)]
        result = subprocess.run(command, cwd=R, stdout=stream, stderr=subprocess.STDOUT)
    results.append(dict(model=name, returncode=result.returncode, log=str(project / f'{name}.log')))
    (M / 'sota_preflight_status.json').write_text(json.dumps(dict(results=results,
        status='passed' if len(results) == 7 and all(x['returncode'] == 0 for x in results) else 'checking_or_failed'), indent=2))
    print(name, result.returncode, flush=True)
if not all(item['returncode'] == 0 for item in results):
    raise SystemExit(1)
