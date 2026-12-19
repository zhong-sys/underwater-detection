"""Read-only three-checkpoint DUO AP/size comparison; no training or weight selection."""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator

EXPERIMENTS = {
    'A': 'ultralytics/runs/detect/runs/train/baseline_exp_25-109',
    'B': 'runs/gamma_consistency/duo_B_dual_sup_seed42',
    'C': 'runs/gamma_consistency/duo_C_dual_cons_seed42',
}


class SizeValidator(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        type(self).last_instance = self
        self.area_images = []
        self.area_gt = []
        self.area_predictions = []
        self.sample_paths = []

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for si, pred in enumerate(preds):
            target = self._prepare_batch(si, batch)
            image_id = len(self.area_images)
            h, w = target['imgsz']
            self.area_images.append(dict(id=image_id, width=int(w), height=int(h)))
            self.sample_paths.append(target['im_file'])
            for cls, box in zip(target['cls'].tolist(), target['bboxes'].tolist()):
                x1, y1, x2, y2 = box
                bw, bh = x2-x1, y2-y1
                self.area_gt.append(dict(id=len(self.area_gt)+1, image_id=image_id,
                    category_id=int(cls), bbox=[x1,y1,bw,bh], area=bw*bh, iscrowd=0))
            for cls, score, box in zip(pred['cls'].tolist(), pred['conf'].tolist(), pred['bboxes'].tolist()):
                x1, y1, x2, y2 = box
                self.area_predictions.append(dict(image_id=image_id, category_id=int(cls),
                    bbox=[x1,y1,x2-x1,y2-y1], score=score))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', choices=list(EXPERIMENTS), required=True)
    parser.add_argument('--device', default='0')
    args = parser.parse_args()
    out = ROOT/'reports/gamma_consistency/duo/ap_comparison'
    out.mkdir(parents=True, exist_ok=True)
    dest = out/(args.experiment+'.json')
    if dest.exists():
        raise FileExistsError(dest)
    exp = ROOT/EXPERIMENTS[args.experiment]
    weights = exp/'weights/best.pt'
    before = hashlib.sha256(weights.read_bytes()).hexdigest()
    model = YOLO(str(weights))
    metrics = model.val(validator=SizeValidator, data=str(ROOT/'duo.yaml'), split='test',
        imgsz=640, batch=16, conf=.001, iou=.7, max_det=300, rect=True, augment=False,
        half=False, seed=42, deterministic=True, device=args.device, workers=0,
        plots=False, save_json=False, project=str(out), name=args.experiment+'_eval', exist_ok=False)
    validator = SizeValidator.last_instance  # This project keeps YOLO.val's validator local.
    ap = np.asarray(metrics.box.all_ap)
    thresholds = [50,55,60,65,70,75,80,85,90,95]
    native = {f'AP{t}':float(ap[:,i].mean()) for i,t in enumerate(thresholds)}
    native['mAP50_95'] = float(ap.mean())
    categories = [dict(id=int(c),name=n) for c,n in model.names.items()]
    coco = COCO()
    coco.dataset = dict(images=validator.area_images, annotations=validator.area_gt, categories=categories, info={})
    coco.createIndex()
    detections = coco.loadRes(validator.area_predictions)
    evaluator = COCOeval(coco,detections,'bbox')
    evaluator.params.maxDets = [1,10,300]
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval['precision']  # IoU, recall, class, area, maxDets
    def mean_valid(values):
        valid = values[values >= 0]
        return float(valid.mean()) if valid.size else None
    areas = {}
    for ai, label in enumerate(evaluator.params.areaRngLbl):
        lo, hi = evaluator.params.areaRng[ai]
        counts = {str(c['id']):sum(g['category_id']==c['id'] and lo<=g['area']<=hi for g in validator.area_gt) for c in categories}
        areas[label] = dict(gt_count=sum(counts.values()), gt_per_class=counts,
            AP50_95=mean_valid(precision[:,:,:,ai,-1]),
            per_class={str(c['id']):mean_valid(precision[:,:,ki,ai,-1]) for ki,c in enumerate(categories)},
            by_iou={f'AP{t}':mean_valid(precision[ti,:,:,ai,-1]) for ti,t in enumerate(thresholds)})
    with (exp/'results.csv').open(encoding='utf-8-sig') as handle:
        rows=[{k.strip():v.strip() for k,v in row.items()} for row in csv.DictReader(handle)]
    best=max(rows,key=lambda r:float(r['metrics/mAP50-95(B)']))
    checkpoint=torch.load(weights,map_location='cpu')
    train_metrics=checkpoint.get('train_metrics', {})
    metric_keys=['metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)']
    matching_epochs=[int(r['epoch']) for r in rows if all(
        k in train_metrics and abs(float(r[k])-float(train_metrics[k]))<1e-8 for k in metric_keys)]
    after=hashlib.sha256(weights.read_bytes()).hexdigest()
    assert before==after
    result=dict(experiment=args.experiment, weights=str(weights), sha256=before,
        actual_epochs=int(rows[-1]['epoch']), best_epoch_csv=int(best['epoch']),
        best_tied_epochs_csv=[int(r['epoch']) for r in rows if r['metrics/mAP50-95(B)']==best['metrics/mAP50-95(B)']],
        checkpoint_epoch_matching_metrics=matching_epochs,
        best_val_csv=float(best['metrics/mAP50-95(B)']), checkpoint_train_metrics=checkpoint.get('train_metrics'),
        native=native, native_per_class={str(int(c)):dict(name=model.names[int(c)],
            AP50_95=float(ap[i].mean()),**{f'AP{t}':float(ap[i,j]) for j,t in enumerate(thresholds)})
            for i,c in enumerate(metrics.box.ap_class_index)},
        coco_area_input_coordinates=areas, sample_paths=validator.sample_paths,
        area_protocol='COCOeval bbox AP, maxDets300; letterboxed 640-input coordinates; small area<=32^2, medium32^2..96^2, large>=96^2; other-area GT ignored by COCOeval. Separate from native YOLO AP matching/integration.',
        protocol='test;640;batch16;FP32;rect;conf.001;iou.7;max_det300;noTTA;seed42;workers0')
    dest.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(experiment=args.experiment,native=native,actual_epochs=result['actual_epochs'],
        best_epoch=result['best_epoch_csv'],area_AP={k:v['AP50_95'] for k,v in areas.items()})))


if __name__=='__main__':
    main()
