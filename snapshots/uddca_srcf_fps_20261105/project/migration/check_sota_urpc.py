"""Validate URPC paths, original COCO splits and YOLO annotations without GPU work."""
import collections
import json
from pathlib import Path
import subprocess

R = Path('/root/autodl-tmp/underwater/yolo-ce')
M = R / 'migration'
DATA = R.parent / 'datasets/urpc2021_nonempty_balanced_811'
COCO = R / 'runs/sota_baselines/urpc2021_nonempty_balanced_811_coco'


def main():
    from PIL import Image
    import yaml
    config = yaml.safe_load((R / 'urpc2021_nonempty_balanced_811.yaml').read_text())
    assert Path(config['path']).resolve() == DATA.resolve()
    classes = ['holothurian', 'echinus', 'scallop', 'starfish']
    assert list(config['names'].values()) == classes
    result = []
    for split in ('train', 'val', 'test'):
        coco = json.loads((COCO / (split + '.json')).read_text())
        assert coco['categories'] == [dict(id=i + 1, name=name) for i, name in enumerate(classes)]
        images = {p.name: p for p in (DATA / 'images' / split).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')}
        assert len(coco['images']) == len(images)
        assert {x['file_name'] for x in coco['images']} == set(images)
        annotations = collections.defaultdict(list)
        for a in coco['annotations']:
            annotations[a['image_id']].append(a)
        assert len({x['id'] for x in coco['images']}) == len(images)
        assert set(annotations) <= {x['id'] for x in coco['images']}
        for image in coco['images']:
            path = images[image['file_name']]
            with Image.open(path) as actual:
                assert actual.size == (image['width'], image['height']), path
            labels = (DATA / 'labels' / split / path.with_suffix('.txt').name).read_text().splitlines()
            labels = [list(map(float, line.split())) for line in labels if line.strip()]
            remaining = list(annotations[image['id']])
            assert len(labels) == len(remaining), path
            w, h = image['width'], image['height']
            for cls, x, y, bw, bh in labels:
                expected = [(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h]
                matches = [a for a in remaining if a['category_id'] == int(cls) + 1 and max(abs(u - v) for u, v in zip(a['bbox'], expected)) < .05]
                assert matches, (path, expected)
                remaining.remove(matches[0])
        result.append(dict(split=split, images=len(images), annotations=len(coco['annotations'])))
    print('URPC_DATA_AUDIT_PASSED', json.dumps(result), flush=True)
    runtime = M / 'sota_urpc_preflight_runtime'
    runtime.mkdir(exist_ok=True)
    checks = []
    for name in ('yolov8n', 'yolov10n', 'yolo_ce', 'ducnet', 'feb_yolo', 'rtdetr_l', 'faster_rcnn'):
        py = '/root/autodl-tmp/underwater/envs/' + ('mmdet_torch201' if name == 'faster_rcnn' else 'ducnet_torch201') + '/bin/python'
        with (runtime / (name + '.log')).open('w') as log:
            code = subprocess.run([py, '-B', '-u', str(M / 'sota_urpc_entry.py'), '--model', name,
                '--mode', 'preflight', '--project', str(runtime)], cwd=R, stdout=log, stderr=subprocess.STDOUT).returncode
        checks.append(dict(model=name, returncode=code))
        print('CPU_PREFLIGHT', name, code, flush=True)
        assert code == 0, name
    (M / 'sota_urpc_preflight_status.json').write_text(json.dumps(dict(status='passed', splits=result, models=checks), indent=2))


if __name__ == '__main__':
    main()
