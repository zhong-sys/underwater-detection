"""Paper detection figures from fixed checkpoints; no training or heatmaps."""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / 'runs/paper_visualization/runtime'
RUNTIME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('YOLO_CONFIG_DIR', str(RUNTIME / 'config'))
os.environ.setdefault('MPLCONFIGDIR', str(RUNTIME / 'matplotlib'))
(Path(os.environ['YOLO_CONFIG_DIR']) / 'Ultralytics').mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import torch
import yaml
import ultralytics
from ultralytics import YOLO, RTDETR
from ultralytics.data.utils import check_det_dataset, img2label_paths

NAMES = ['holothurian', 'echinus', 'scallop', 'starfish']
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7']


def ious(a, b):
    wh = np.maximum(np.minimum(a[:, None, 2:], b[None, :, 2:]) -
                    np.maximum(a[:, None, :2], b[None, :, :2]), 0)
    inter = wh.prod(2)
    return inter / np.maximum((a[:, 2:]-a[:, :2]).prod(1)[:, None] +
                              (b[:, 2:]-b[:, :2]).prod(1)[None, :] - inter, 1e-12)


def classify(record, conf):
    keep = record['scores'] >= conf
    boxes, classes, scores = (record[k][keep] for k in ('boxes', 'cls', 'scores'))
    matrix = ious(boxes, record['gt_boxes'])
    hit = np.full(len(record['gt_cls']), -1, dtype=int)
    for j in np.argsort(-scores, kind='stable'):
        eligible = np.where((record['gt_cls'] == classes[j]) & (hit < 0) & (matrix[j] >= .5))[0]
        if len(eligible):
            hit[eligible[np.argmax(matrix[j, eligible])]] = j
    return dict(boxes=boxes, cls=classes, scores=scores, hit=hit)


def fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def ground_truth(path):
    with Image.open(path) as image:
        w, h = image.size
    label = Path(img2label_paths([str(path)])[0])
    if not label.is_file():
        raise FileNotFoundError(f'Missing annotation (not silently treated as empty): {label}')
    a = np.array([list(map(float, line.split())) for line in label.read_text().splitlines()
                  if line.strip()], dtype=np.float64).reshape(-1, 5)
    if len(a) and (not np.isfinite(a).all() or not np.all(a[:, 0] == a[:, 0].astype(int))
                   or np.any(a[:, 0] < 0) or np.any(a[:, 0] >= len(NAMES))
                   or np.any(a[:, 1:] < 0) or np.any(a[:, 1:] > 1)):
        raise ValueError(f'Invalid annotation: {label}')
    boxes = np.concatenate(((a[:, 1:3]-a[:, 3:5]/2)*[w, h],
                            (a[:, 1:3]+a[:, 3:5]/2)*[w, h]), axis=1)
    return dict(image=str(path.resolve()), gt_boxes=boxes, gt_cls=a[:, 0].astype(int))


def absolute(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def validate_record(r, names):
    assert names == NAMES
    with Image.open(r['image']) as image:
        w, h = image.size
    label = Path(img2label_paths([r['image']])[0])
    a = np.array([list(map(float, line.split())) for line in label.read_text().splitlines() if line.strip()]).reshape(-1, 5)
    boxes = np.empty((len(a), 4))
    boxes[:, :2] = (a[:, 1:3] - a[:, 3:5] / 2) * [w, h]
    boxes[:, 2:] = (a[:, 1:3] + a[:, 3:5] / 2) * [w, h]
    np.testing.assert_array_equal(a[:, 0].astype(int), r['gt_cls'])
    np.testing.assert_allclose(boxes, r['gt_boxes'], atol=.05)
    for key in ['gt_boxes', 'boxes']:
        b = r[key]
        assert np.isfinite(b).all() and np.all(b[:, 2:] >= b[:, :2])
        assert np.all(b[:, :2] >= -.1) and np.all(b[:, 2:] <= np.array([w, h]) + .1)
    assert np.isfinite(r['scores']).all() and np.all((r['scores'] >= 0) & (r['scores'] <= 1))
    assert np.all((r['cls'] >= 0) & (r['cls'] < len(names)))


def obtain_records(spec, data, split, protocol, out, key):
    weight = absolute(spec['weights'])
    adapter = spec['adapter']
    if adapter not in ('yolo', 'rtdetr'):
        raise ValueError(f'Unsupported adapter {adapter}; use its native inference implementation.')
    saved_args = yaml.safe_load((weight.parent.parent / 'args.yaml').read_text(encoding='utf-8'))
    assert absolute(saved_args['data']).resolve() == absolute(data).resolve()
    cache = out / 'predictions' / f'{key}.pt'
    resolved = check_det_dataset(str(absolute(data)), autodownload=False)
    assert [resolved['names'][i] for i in range(len(resolved['names']))] == NAMES
    images = []
    for entry in resolved[split] if isinstance(resolved[split], list) else [resolved[split]]:
        p = Path(entry)
        if p.is_dir():
            images.extend(q.resolve() for q in p.rglob('*') if q.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'))
        elif p.suffix.lower() == '.txt':
            images.extend((Path(s) if Path(s).is_absolute() else p.parent / s).resolve()
                          for s in p.read_text().splitlines() if s.strip())
        else:
            images.append(p.resolve())
    images = sorted(set(images))
    if not images:
        raise ValueError(f'Empty split: {resolved[split]}')
    # Fingerprints prevent silent reuse after checkpoint, images, annotations or settings change.
    digest = hashlib.sha256()
    for p in images:
        for item in (p, Path(img2label_paths([str(p)])[0])):
            digest.update(str(item).encode()); digest.update(fingerprint(item).encode())
    signature = dict(weight_sha256=fingerprint(weight), data_sha256=fingerprint(absolute(data)),
                     dataset_sha256=digest.hexdigest(), split=split, adapter=adapter,
                     protocol=protocol, ultralytics=ultralytics.__version__, torch=torch.__version__,
                     inference_entry='native_predict_v1',
                     source_sha256={p: fingerprint(ROOT/p) for p in
                                    ('ultralytics/engine/predictor.py', 'ultralytics/nn/tasks.py',
                                     'ultralytics/models/yolo/detect/predict.py',
                                    'ultralytics/models/rtdetr/predict.py', 'ultralytics/utils/ops.py')})
    signature['custom_modules_sha256'] = {
        str(p.relative_to(ROOT)): fingerprint(p) for p in sorted((ROOT/'ultralytics/nn/modules').rglob('*.py'))}
    model = None
    if cache.exists():
        saved = torch.load(cache, map_location='cpu', weights_only=False)
        if saved.get('signature') != signature:
            raise ValueError(f'Cache signature mismatch: {cache}. Choose a new output directory.')
        record_list = saved['records']
        names = saved['names']
        print(f'CACHE {key}: {len(record_list)} images; no inference', flush=True)
    else:
        model = (YOLO if adapter == 'yolo' else RTDETR)(str(weight))
        names = [model.names[i] for i in range(len(model.names))]
        assert names == NAMES
        kwargs = {k: protocol[k] for k in ('imgsz','batch','conf','iou','max_det','rect','half','augment','device')}
        kwargs.update(save=False, verbose=False)

        def convert(result, path):
            record = ground_truth(path)
            with Image.open(path) as im:
                assert tuple(result.orig_shape) == (im.height, im.width), (path, result.orig_shape, im.size)
            assert Path(result.path).resolve() == path, (result.path, path)
            b = result.boxes
            record.update(boxes=b.xyxy.cpu().numpy(), cls=b.cls.cpu().numpy().astype(int),
                          scores=b.conf.cpu().numpy())
            validate_record(record, names)
            return record

        # Explicitly validate native original-coordinate outputs against independently loaded GT first.
        smoke_source = out/'predictions'/f'{key}_smoke_images.txt'
        full_source = out/'predictions'/f'{key}_images.txt'
        smoke_source.write_text('\n'.join(map(str,images[:2]))+'\n',encoding='utf-8')
        full_source.write_text('\n'.join(map(str,images))+'\n',encoding='utf-8')
        smoke = model.predict(source=str(smoke_source), **kwargs)
        for r, p in zip(smoke, images[:2]):
            convert(r, p)
        print(f'SMOKE PASSED {key}: names, original shape, GT and coordinate bounds', flush=True)
        record_list = []
        for result, path in zip(model.predict(source=str(full_source), stream=True, **kwargs), images):
            record_list.append(convert(result, path))
            if len(record_list) % 100 == 0:
                print(f'INFERENCE {key}: {len(record_list)}/{len(images)}', flush=True)
        saved = dict(weight=str(weight), split=split, signature=signature, names=names,
                     model_yaml=model.model.yaml, records=record_list,
                     software=dict(python=sys.version, torch=torch.__version__,
                                   ultralytics=ultralytics.__version__, opencv=cv2.__version__))
    assert {str(p.resolve()) for p in images} == {r['image'] for r in record_list}
    for r in record_list:
        validate_record(r, names)
    if not cache.exists():
        torch.save(saved, cache)
    prediction_rows = []
    for r in record_list:
        for j, (b, c, s) in enumerate(zip(r['boxes'], r['cls'], r['scores'])):
            prediction_rows.append(dict(image_id=Path(r['image']).name, image=r['image'],
                                        prediction_index=j, class_id=int(c), confidence=float(s),
                                        x1=float(b[0]), y1=float(b[1]), x2=float(b[2]), y2=float(b[3])))
    write_csv(out / 'predictions' / f'{key}.csv', prediction_rows)
    identity = dict(name=spec['name'], adapter=adapter, checkpoint=str(weight.resolve()),
                    training_args=saved_args, checkpoint_model=saved['model_yaml'], signature=signature,
                    preprocessing=('native Ultralytics letterbox; rect=True; FP32; RGB /255' if adapter=='yolo'
                                   else 'native RTDETR scaleFill resize to imgsz; FP32; RGB /255'),
                    postprocessing=('native YOLO postprocessing, original-coordinate Results.boxes; class-aware NMS'
                                    if adapter=='yolo' and not saved['model_yaml'].get('end2end', False)
                                    else 'native end-to-end postprocessing; no additional NMS'), cache=str(cache))
    identity['training_args_yaml'] = str(weight.parent.parent/'args.yaml')
    results = weight.parent.parent/'results.csv'
    identity['training_results_csv'] = str(results) if results.exists() else None
    identity['identity_evidence'] = []
    for path in sorted((ROOT/'reports/paper_test_results/raw').glob('*.json')):
        evidence = json.loads(path.read_text(encoding='utf-8'))
        if evidence.get('checkpoint') and Path(evidence['checkpoint']).resolve() == weight.resolve():
            identity['identity_evidence'].append(dict(source_json=str(path),
                name=evidence.get('name'),dataset=evidence.get('dataset'),best_epoch=evidence.get('best_epoch')))
    del model
    return {r['image']: r for r in record_list}, identity


def draw_panel(ax, image, record, cfg, gt=False, roi=None, crop=False):
    ax.imshow(image, interpolation='none')
    ax.axis('off')
    if gt:
        boxes, classes = record['gt_boxes'], record['gt_cls']
        scores = None
    else:
        k = record['scores'] >= cfg['display_conf']
        boxes, classes, scores = record['boxes'][k], record['cls'][k], record['scores'][k]
    h, w = image.shape[:2]
    view = roi if crop else [0, 0, w, h]
    occupied = []
    for j, (box, cls) in enumerate(zip(boxes, classes)):
        x1, y1, x2, y2 = box
        color = COLORS[int(cls)]
        ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor=color,
                              linewidth=cfg.get('box_linewidth', .85), clip_on=True))
        text = NAMES[int(cls)]
        if not gt and cfg['show_confidence']:
            text += f' {scores[j]:.2f}'
        if x2 < view[0] or x1 > view[2] or y2 < view[1] or y1 > view[3]:
            continue
        fs = cfg.get('label_fontsize', 7)
        # Approximate printed label bounds, clamp inside view and avoid previous labels.
        unit = (view[2]-view[0]) / (cfg.get('figure_width', 14)/(cfg.get('_columns',4)) * 72)
        tw, th = len(text)*fs*.48*unit, fs*1.28*unit
        tx = float(np.clip(x1, view[0]+unit, max(view[0]+unit, view[2]-tw-unit)))
        candidates = [y1-th-unit, y2+unit, y1+unit, y1-2*th-2*unit]
        candidates = [float(np.clip(y, view[1]+unit, max(view[1]+unit, view[3]-th-unit))) for y in candidates]
        def cost(y):
            return sum(max(0,min(tx+tw,b[2])-max(tx,b[0])) *
                       max(0,min(y+th,b[3])-max(y,b[1])) for b in occupied)
        ty = min(candidates, key=cost)
        occupied.append([tx,ty,tx+tw,ty+th])
        ax.text(tx, ty, text, fontsize=fs, color=color, va='top',
                bbox=dict(facecolor='white', alpha=.88, edgecolor='none', pad=.25), clip_on=True)
    if crop:
        ax.set_xlim(roi[0], roi[2]); ax.set_ylim(roi[3], roi[1])
    else:
        ax.set_xlim(0, w); ax.set_ylim(h, 0)
        if roi is not None:
            ax.add_patch(Rectangle((roi[0],roi[1]),roi[2]-roi[0],roi[3]-roi[1],fill=False,ec='#333333',lw=.8,ls='--'))


def figure(cases, collections, specs, cfg, output, formal=False, zoom=False, crop_only=False):
    n = len(specs) + 1
    cfg = {**cfg, '_columns':n}
    rows = len(cases) * (2 if zoom else 1)
    width = cfg.get('figure_width',14)
    ratios=[]
    for c in cases:
        with Image.open(c['image']) as im:
            aspect=im.height/im.width
        roi=c['roi']
        ratios.append((roi[3]-roi[1])/(roi[2]-roi[0]) if crop_only else aspect)
        if zoom: ratios.append(cfg.get('zoom_height_ratio',.48)*aspect)
    height=width/n*sum(ratios)+.32+len(cases)*.20
    fig, axes = plt.subplots(rows, n, figsize=(width,height), squeeze=False,
                             gridspec_kw={'height_ratios':ratios})
    for i, case in enumerate(cases):
        path, roi = case['image'], case['roi']
        image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        for j in range(n):
            record = collections[0 if j == 0 else j-1][path]
            row = i*2 if zoom else i
            draw_panel(axes[row,j], image, record, cfg, gt=j==0, roi=roi if zoom or crop_only else None,crop=crop_only)
            if i == 0:
                axes[row,j].set_title('Ground Truth' if j==0 else specs[j-1].get('display_name',specs[j-1]['name']),
                                      fontsize=cfg.get('title_fontsize',11),pad=7)
            if j==0:
                axes[row,j].text(-.025,.5,f'({chr(97+i)})',transform=axes[row,j].transAxes,
                                 ha='right',va='center',fontsize=cfg.get('label_fontsize',7)+1,color='black')
            if zoom:
                draw_panel(axes[row+1,j],image,record,cfg,gt=j==0,roi=roi,crop=True)
    fig.subplots_adjust(left=.006,right=.994,bottom=.006,top=1-.30/height,wspace=.022,hspace=.075)
    fig.savefig(output.with_suffix('.png'),dpi=cfg['dpi'] if formal else 140,facecolor='white',bbox_inches='tight',pad_inches=.03)
    if formal:
        fig.savefig(output.with_suffix('.pdf'),dpi=cfg['dpi'],facecolor='white',bbox_inches='tight',pad_inches=.03)
    plt.close(fig)


def run(dataset, ds, cfg, args, font):
    out = absolute(cfg['output']) / dataset
    for sub in ['predictions','individual','zooms']:
        (out/sub).mkdir(parents=True,exist_ok=True)
    protocol = dict(imgsz=cfg['imgsz'],batch=cfg['batch'],conf=cfg['cache_conf'],iou=cfg['iou'],
                    max_det=cfg['max_det'],rect=cfg['rect'],half=False,augment=False,seed=cfg['seed'],
                    workers=cfg['workers'],device=cfg['device'])
    specs, collections, identities, missing = [], [], [], []
    for i,spec in enumerate(ds['models']):
        if not spec.get('weights') or not absolute(spec['weights']).exists():
            missing.append(spec); continue
        records, identity = obtain_records(spec,ds['data'],cfg['split'],protocol,out,f'model_{i}')
        specs.append(spec); collections.append(records); identities.append(identity)
    if len(collections)<2:
        raise RuntimeError('Baseline and Ours are required.')
    assert specs[0]['name']=='YOLO11n' and specs[-1]['name'].startswith('Ours')
    assert all(set(c)==set(collections[0]) for c in collections)
    rows, pairing, matches = [], [], []
    for path, gt in collections[0].items():
        counts=[]
        for spec,c in zip(specs,collections):
            r=c[path]
            np.testing.assert_allclose(gt['gt_boxes'],r['gt_boxes'],atol=.05)
            np.testing.assert_array_equal(gt['gt_cls'],r['gt_cls'])
            a=classify(r,cfg['display_conf']); hit=a['hit']>=0
            matrix=ious(a['boxes'],r['gt_boxes'])
            cached_indices=np.flatnonzero(r['scores']>=cfg['display_conf'])
            matched=[float(matrix[j,gi]) for gi,j in enumerate(a['hit']) if j>=0]
            for gi,j in enumerate(a['hit']):
                matches.append(dict(image_id=Path(path).name, image=path, model=spec['name'],
                                    gt_index=gi, class_id=int(r['gt_cls'][gi]),
                                    prediction_index_display=int(j), matched_IoU=float(matrix[j,gi]) if j>=0 else '',
                                    prediction_index_cache=int(cached_indices[j]) if j>=0 else -1,
                                    confidence=float(a['scores'][j]) if j>=0 else '', status='TP' if j>=0 else 'FN'))
            for j in range(len(a['boxes'])):
                if j not in a['hit']:
                    matches.append(dict(image_id=Path(path).name, image=path, model=spec['name'],
                                        gt_index=-1, class_id=int(a['cls'][j]), prediction_index_display=j,
                                        matched_IoU='', prediction_index_cache=int(cached_indices[j]),
                                        confidence=float(a['scores'][j]), status='unmatched_prediction'))
            counts.append((a,hit))
            rows.append(dict(image=path,model=spec['name'],GT=len(hit),TP=int(hit.sum()),
                             FP_unmatched=len(a['boxes'])-int(hit.sum()),FN=int((~hit).sum()),
                             mean_matched_IoU=float(np.mean(matched)) if matched else '',display_conf=cfg['display_conf']))
        base,ours=counts[0],counts[-1]
        recovered=np.where(~base[1]&ours[1])[0]; lost=np.where(base[1]&~ours[1])[0]
        pairing.append(dict(image=path,recovered=len(recovered),lost=len(lost),
                            unmatched_reduction=(len(base[0]['boxes'])-int(base[1].sum()))-(len(ours[0]['boxes'])-int(ours[1].sum())),
                            gt_count=len(gt['gt_cls']),recovered_gt_indices=recovered.tolist(),lost_gt_indices=lost.tolist()))
    write_csv(out/'per_image_metrics.csv',rows); write_csv(out/'paired_image_statistics.csv',pairing)
    write_csv(out/'box_matches.csv',matches)
    rng=random.Random(cfg['seed']); pool=sorted(pairing,key=lambda r:r['image']); rng.shuffle(pool)
    pool.sort(key=lambda r:r['gt_count']>18)  # Prefer readable panels; keep dense examples in their own bucket.
    selected=[]; used=set()
    for tag in ['recovered_holothurian','recovered_scallop','unmatched_reduction','counterexample','dense','small','both_failed','random']:
        ranked=sorted(pool,key=lambda r:(r['lost']>0, r['gt_count']>14, r['unmatched_reduction']<0,
                                         -r['recovered'], -r['unmatched_reduction']))
        if tag=='counterexample': ranked=sorted(pool,key=lambda r:(-r['lost'],r['recovered'],r['unmatched_reduction']))
        for r in ranked:
            if r['image'] in used: continue
            gt=collections[0][r['image']]; recovered=r['recovered_gt_indices']; lost=r['lost_gt_indices']
            a=classify(collections[-1][r['image']],cfg['display_conf'])
            with Image.open(r['image']) as im: size=(im.height,im.width)
            scale=min(cfg['imgsz']/size[0],cfg['imgsz']/size[1])
            areas=(gt['gt_boxes'][:,2:]-gt['gt_boxes'][:,:2]).prod(1)*scale**2
            ok=(any(gt['gt_cls'][j]==0 for j in recovered) if tag=='recovered_holothurian' else
                any(gt['gt_cls'][j]==2 for j in recovered) if tag=='recovered_scallop' else
                r['unmatched_reduction']>0 if tag=='unmatched_reduction' else bool(lost) if tag=='counterexample' else
                r['gt_count']>=15 if tag=='dense' else bool(np.any(areas<1024)) if tag=='small' else
                bool(np.any((classify(collections[0][r['image']],cfg['display_conf'])['hit']<0)&(a['hit']<0))) if tag=='both_failed' else True)
            if not ok: continue
            focus=(lost if tag=='counterexample' else
                   [j for j in recovered if gt['gt_cls'][j]==0] if tag=='recovered_holothurian' else
                   [j for j in recovered if gt['gt_cls'][j]==2] if tag=='recovered_scallop' else recovered)
            focus=focus or [int(np.argmin(areas)) if len(areas) else -1]
            gi=focus[0]; h,w=size
            focus_box=gt['gt_boxes'][gi] if gi>=0 else None
            if tag=='unmatched_reduction':
                ba=classify(collections[0][r['image']],cfg['display_conf'])
                unmatched=[j for j in np.argsort(-ba['scores']) if j not in ba['hit']]
                oa=classify(collections[-1][r['image']],cfg['display_conf'])
                overlap=ious(ba['boxes'],oa['boxes'])
                # Prefer a visible baseline-only unmatched box for the shared ROI;
                # the reported reduction remains a count, not a causal correspondence.
                unmatched.sort(key=lambda j: bool(np.any((oa['cls']==ba['cls'][j]) & (overlap[j]>=.5))))
                if unmatched:
                    gi=-1
                    focus_box=ba['boxes'][unmatched[0]]
            if focus_box is not None:
                b=focus_box; cx,cy=(b[:2]+b[2:])/2
                aspect=cfg.get('roi_aspect',2.7)
                rw=max((b[2]-b[0])*2.5,w*.22,(b[3]-b[1])*2.5*aspect)
                rw=min(rw,w,h*aspect); rh=rw/aspect
                left=float(np.clip(cx-rw/2,0,w-rw)); top=float(np.clip(cy-rh/2,0,h-rh))
                roi=[left,top,left+rw,top+rh]
            else: roi=[0.,0.,float(w),float(h)]
            selected.append(dict(image=r['image'],filename=Path(r['image']).name,reason=tag,focus_gt=gi,roi=roi,
                                 recovered=r['recovered'],lost=r['lost'],unmatched_reduction=r['unmatched_reduction'],
                                 scene_attribute='requires human confirmation'))
            used.add(r['image'])
            if sum(s['reason']==tag for s in selected)>=2: break
    if args.image_list:
        official=json.loads(absolute(args.image_list).read_text(encoding='utf-8'))
        official=official.get(dataset,official) if isinstance(official,dict) else official
        for c in official:
            c['image']=str(Path(c['image']).resolve()); assert c['image'] in collections[0]
    else:
        official=[next(c for c in selected if c['reason']==tag) for tag in
                  ['recovered_holothurian','recovered_scallop','unmatched_reduction']
                  if any(c['reason']==tag for c in selected)]
    for c in official:
        with Image.open(c['image']) as im:
            x1,y1,x2,y2=c['roi']
            if not (0<=x1<x2<=im.width and 0<=y1<y2<=im.height):
                raise ValueError(f'ROI out of original bounds: {c}')
    (out/'candidate_selection.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
    (out/'selected_images.json').write_text(json.dumps(official,indent=2),encoding='utf-8')
    previews=[]
    for i,c in enumerate(selected[:cfg['candidates']]):
        p=out/'individual'/f'{i:02d}_{c["reason"]}'
        figure([c],collections,specs,cfg,p)
        previews.append(p.with_suffix('.png'))
    tile_height=260
    sheet=Image.new('RGB',(3200,tile_height*((len(previews)+1)//2)),'white')
    for i,p in enumerate(previews):
        with Image.open(p) as im: tile=ImageOps.contain(im.convert('RGB'),(1600,tile_height-24))
        xy=((i%2)*1600,(i//2)*tile_height)
        sheet.paste(tile,(xy[0],xy[1]+24))
        ImageDraw.Draw(sheet).text((xy[0]+8,xy[1]+4),f'{i+1:02d} | {selected[i]["filename"]} | {selected[i]["reason"]}',fill='black')
    sheet.save(out/'candidate_contact_sheet.png')
    failures=[c for c in selected if c['reason']=='counterexample']
    if failures: figure(failures,collections,specs,cfg,out/'counterexamples',zoom=True)
    figure(official,collections,specs,cfg,out/'main_comparison',formal=True,zoom=True)
    for i,c in enumerate(official):
        figure([c],collections,specs,cfg,out/'individual'/f'official_row_{i+1}',formal=True)
        figure([c],collections,specs,cfg,out/'zooms'/f'row_{i+1}',formal=True,crop_only=True)
    manifest=dict(dataset=dataset,data=str(absolute(ds['data'])),split=cfg['split'],images=len(collections[0]),
                  instances=sum(len(r['gt_cls']) for r in collections[0].values()),class_names=NAMES,
                  protocol=protocol,display_conf=cfg['display_conf'],models=identities,missing_models=missing,font=font,
                  software=dict(python=sys.version,python_executable=sys.executable,torch=torch.__version__,
                                ultralytics=ultralytics.__version__,ultralytics_source=ultralytics.__file__,
                                opencv=cv2.__version__,numpy=np.__version__,matplotlib=matplotlib.__version__,
                                pillow=Image.__version__),
                  class_colors=dict(zip(NAMES,COLORS)),figure_width_inches=cfg.get('figure_width',14),
                  official_rows=official,matching='descending confidence, same class, IoU>=0.50, highest-IoU unmatched GT, one-to-one')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,default=str),encoding='utf-8')
    lines=['# Detection visualization', '', 'No training, model edits, heatmaps, threshold tuning, or annotation changes.',
           f'Font: {font}. Class colors fixed. GT: class only; predictions: class only unless configured otherwise.',
           'Display conf=0.25 is not an AP evaluation. FP_unmatched means unmatched prediction, NOT verified background false positive.',
           'Matching: confidence descending, class agreement, IoU>=0.50, highest-IoU unmatched GT. Statistics do not establish high-IoU gains.',
           'Automatic cases are seeded and outcome-stratified, not representative prevalence estimates. Scene attributes need human inspection.',
           'Dashed rectangles identify exactly the same original-coordinate ROI in every column. Full-image panels retain all displayed predictions.',
           'Caption draft: Qualitative detection comparisons on '+dataset+'. Columns show '+
           ', '.join(['Ground Truth']+[s['name'] for s in specs])+'. All methods use the same display threshold. '
           'Dashed rectangles mark shared enlarged regions; complete images retain all predictions. '
           'Examples are selected for qualitative illustration; counterexamples are supplied separately.', '', '## Official row evidence']
    for i,c in enumerate(official):
        a=classify(collections[0][c['image']],cfg['display_conf']); b=classify(collections[-1][c['image']],cfg['display_conf'])
        lines.append(f"- Row {i+1}: {c['filename']}; {c['reason']}; baseline TP/FN/unmatched={sum(a['hit']>=0)}/{sum(a['hit']<0)}/{len(a['boxes'])-sum(a['hit']>=0)}; Ours={sum(b['hit']>=0)}/{sum(b['hit']<0)}/{len(b['boxes'])-sum(b['hit']>=0)}; ROI={c['roi']}")
    lines += ['', '## Reproduction', '',
              f'`& "{sys.executable}" tools/paper_detection_visualization.py --config {args.config} --dataset {dataset}`',
              f'Add `--image-list "{out / "selected_images.json"}"` to rerender an edited selection.',
              'Change selected_images.json image/ROI entries to replace rows. Signature-checked caches avoid repeat inference.',
              'Predictions CSV: original-pixel x1/y1/x2/y2; box_matches.csv indexes predictions AFTER display filtering.',
              'FP_unmatched and unmatched_reduction are counts, not verified background errors or box-to-box correspondence.',
              'Main figures are 600 dpi PNG and PDF with vector text/boxes; print width and font sizes are explicit in config.',
              'At half the configured print width, fonts also halve: export at your intended final print width.',
              'Review: all cached GT reloaded from annotation; all predicted coordinate bounds/classes checked. '
              'Native Results.boxes supplies the inverse resize/letterbox mapping; no second rescaling is applied.']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'COMPLETED {dataset}: {out}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/paper_detection_visualization.yaml')
    parser.add_argument('--dataset',default='both')
    parser.add_argument('--data'); parser.add_argument('--split',choices=['train','val','test'])
    parser.add_argument('--output',help='Output root override; use a new directory for changed inference settings')
    parser.add_argument('--imgsz',type=int)
    parser.add_argument('--conf',type=float,help='Shared display confidence threshold; not the inference prefilter')
    parser.add_argument('--cache-conf',type=float,help='Inference confidence prefilter; use a new output directory when changing it')
    parser.add_argument('--iou',type=float); parser.add_argument('--max-det',type=int); parser.add_argument('--device')
    parser.add_argument('--image-list',help='JSON list of images and shared original-coordinate ROIs')
    args=parser.parse_args(); cfg=yaml.safe_load(absolute(args.config).read_text(encoding='utf-8'))
    NAMES = cfg.get('class_names', NAMES)
    COLORS = cfg.get('class_colors', COLORS)
    assert len(NAMES)==len(COLORS)
    for k in ['split','imgsz','iou','max_det','device','cache_conf']:
        if getattr(args,k) is not None: cfg[k]=getattr(args,k)
    if args.conf is not None: cfg['display_conf']=args.conf
    if args.output: cfg['output']=args.output
    if not 0 <= cfg['cache_conf'] <= cfg['display_conf'] <= 1:
        raise ValueError('Require 0 <= cache_conf <= display_conf <= 1')
    installed={f.name for f in font_manager.fontManager.ttflist}; font=cfg['font'] if cfg['font'] in installed else 'DejaVu Serif'
    plt.rcParams.update({'font.family':font,'pdf.fonttype':42})
    for dataset in cfg['datasets'] if args.dataset=='both' else [args.dataset]:
        ds=cfg['datasets'][dataset].copy()
        if args.data: ds['data']=args.data
        run(dataset,ds,cfg,args,font)
