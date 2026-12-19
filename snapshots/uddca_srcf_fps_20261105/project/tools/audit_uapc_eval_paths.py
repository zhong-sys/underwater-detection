"""Read-only checkpoint audit; no training or model design changes."""
import copy
import csv
import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.utils.patches import torch_load

ROOT = Path(__file__).resolve().parents[1]
WEIGHT = ROOT / 'ultralytics/runs/detect/runs/train/baseline_exp_25-225/weights/best.pt'
OUT = ROOT / 'reports/uapc_eval_audit/exp225'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = torch_load(WEIGHT, map_location='cpu')
    saved = ckpt['ema'] or ckpt['model']
    args = dict(ckpt['train_args'])
    common = dict(data=str(ROOT/'duo.yaml'), imgsz=640, batch=32, device=0,
                  workers=0, half=True, rect=True, conf=0.001, iou=0.7,
                  max_det=300, augment=False, plots=False, save_json=False,
                  project=str(OUT), exist_ok=True, mode='val', task='detect', split='val')
    data = check_det_dataset(common['data'])
    builder = DetectionValidator(args={**common, 'name':'loader'})
    builder.data, builder.stride = data, 32
    loader = builder.get_dataloader(data['val'], 32)
    batch = next(iter(loader))
    # Same real image, including exactly the same rect/letterbox padding, for all paths.
    one = copy.deepcopy(batch)
    for key in ('img','cls','bboxes','batch_idx'):
        if key == 'img':
            one[key] = batch[key][:1].clone()
        else:
            one[key] = batch[key][batch['batch_idx']==0].clone()
    for key in ('im_file','ori_shape','resized_shape','ratio_pad'):
        if key in one:
            one[key] = batch[key][:1]

    class OneBatch:
        dataset = [0]
        batch_size = 1
        def __len__(self): return 1
        def __iter__(self): yield copy.deepcopy(one)

    report = dict(checkpoint=str(WEIGHT), sha256=sha(WEIGHT), train_metrics=ckpt['train_metrics'],
                  yaml=saved.yaml, aligned_args=common, image=one['im_file'][0], paths={})
    rows = list(csv.DictReader((WEIGHT.parents[1]/'results.csv').open()))
    rows = [{k.strip():v.strip() for k,v in r.items()} for r in rows]
    report['matching_checkpoint_rows'] = [r for r in rows if all(abs(float(r[k])-float(ckpt['train_metrics'][k]))<1e-7
        for k in ('metrics/precision(B)','metrics/recall(B)','metrics/mAP50(B)','metrics/mAP50-95(B)'))]
    report['frontend'] = dict(type=type(saved.uapc).__name__, parameters=sum(p.numel() for p in saved.uapc.parameters()),
        state_keys=list(saved.uapc.state_dict()), final_weight_nonzero=int(saved.uapc.predictor[-1].weight.count_nonzero()),
        final_bias_nonzero=int(saved.uapc.predictor[-1].bias.count_nonzero()),
        flags=[saved.uapc.color_enabled,saved.uapc.gamma_enabled,saved.uapc.contrast_enabled])
    tensors = {}
    for name in ('training_val','independent_unfused','independent_default_fused'):
        model = YOLO(str(WEIGHT)).model.to('cuda:0')
        report['frontend'][name+'_state_equal'] = all(torch.equal(v.cpu(), model.uapc.state_dict()[k].cpu().to(v.dtype))
                                                     for k,v in saved.uapc.state_dict().items())
        captured = {k:[] for k in ('frontend_in','frontend_out','detector_in')}
        handles = []
        def start(validator):
            handles.extend([
                model.uapc.register_forward_pre_hook(lambda m,a: captured['frontend_in'].append(a[0].detach().cpu().clone())),
                model.uapc.register_forward_hook(lambda m,a,o: captured['frontend_out'].append(o.detach().cpu().clone())),
                model.model[0].register_forward_pre_hook(lambda m,a: captured['detector_in'].append(a[0].detach().cpu().clone()))])
        validator = DetectionValidator(dataloader=OneBatch(),args={**common,'name':name})
        validator.add_callback('on_val_start',start)
        if name == 'training_val':
            model.args = get_cfg(overrides=args)
            trainer = SimpleNamespace(device=torch.device('cuda:0'), data=data, amp=True,
                ema=SimpleNamespace(ema=model),model=model,args=SimpleNamespace(compile=False),
                loss_items=torch.zeros(3,device='cuda:0'),stopper=SimpleNamespace(possible_stop=False),
                epoch=246,epochs=300,world_size=1,
                label_loss_items=lambda vals,prefix:dict(zip([f'{prefix}/{x}_loss' for x in ('box','cls','dfl')],vals.tolist())))
            validator(trainer=trainer)
        else:
            with patch('ultralytics.engine.validator.AutoBackend',partial(AutoBackend,fuse=name.endswith('default_fused'))):
                validator(model=model)
        for h in handles: h.remove()
        tensors[name] = captured
        report['paths'][name] = {k:dict(calls=len(v),shape=list(v[0].shape),dtype=str(v[0].dtype),
            minimum=float(v[0].min()),maximum=float(v[0].max())) for k,v in captured.items()}
        report['paths'][name]['frontend_to_detector_maxdiff'] = float((captured['frontend_out'][0]-captured['detector_in'][0]).abs().max())
    report['cross_path_maxdiff'] = {name:{k:float((tensors['training_val'][k][0].float()-values[k][0].float()).abs().max())
        for k in values} for name,values in tensors.items() if name!='training_val'}
    provenance = {}
    for split in ('val','test'):
        files = list(Path(data[split]).glob('*.jpg'))
        matches, missing, changed = 0, [], []
        for f in files:
            prefix,original = f.name.split('__',1)
            source = Path('D:/duo/DUO/images')/prefix/original
            if not source.exists(): missing.append(str(f))
            elif sha(f)==sha(source): matches+=1
            else: changed.append(str(f))
        provenance[split] = dict(images=len(files),identical_original=matches,missing_original=missing,changed=changed,
            npy_cache=[str(p) for p in Path(data[split]).glob('*.npy')])
    report['data_provenance'] = provenance
    (OUT/'audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('HOOK_AUDIT',json.dumps(report['cross_path_maxdiff']))
    # Full independent validation with training-time numerical settings and no fusion.
    with patch('ultralytics.engine.validator.AutoBackend',partial(AutoBackend,fuse=False)):
        metrics = YOLO(str(WEIGHT)).val(**{**common,'name':'val_aligned'})
    report['val_aligned'] = metrics.results_dict
    report['val_class_ap50_95'] = dict(zip(metrics.names.values(),metrics.box.maps.tolist()))
    report['sha256_after'] = sha(WEIGHT)
    (OUT/'audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('AUDIT_COMPLETE',json.dumps(report['val_aligned']))

def default_evaluations():
    """Match test.py batch/precision/fusion; record actual per-batch frontend calls."""
    path = OUT/'audit.json'
    report = json.loads(path.read_text(encoding='utf-8'))
    for split in ('val', 'test'):
        yolo = YOLO(str(WEIGHT))
        calls = []
        handles = []
        def start(validator):
            handles.append(yolo.model.uapc.register_forward_hook(lambda m,a,o:calls.append(list(o.shape))))
        yolo.add_callback('on_val_start', start)
        metrics = yolo.val(data=str(ROOT/'duo.yaml'),split=split,imgsz=640,batch=16,
            device=0,workers=0,half=False,rect=True,conf=0.001,iou=0.7,max_det=300,
            plots=False,project=str(OUT),name=split+'_test_defaults',exist_ok=True)
        for handle in handles: handle.remove()
        report[split+'_test_defaults'] = dict(metrics=metrics.results_dict,
            class_ap50_95=dict(zip(metrics.names.values(),metrics.box.maps.tolist())),
            frontend_calls=len(calls),images_processed=sum(s[0] for s in calls),
            args=dict(batch=16,half=False,rect=True,fuse=True,imgsz=640,conf=0.001,iou=0.7,max_det=300))
        report['sha256_after'] = sha(WEIGHT)
        path.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')

if __name__ == '__main__':
    if '--default-only' in sys.argv:
        default_evaluations()
    else:
        main()
