"""Target-level qualitative candidates from existing prediction caches; no inference."""
import argparse
import json
import random
from pathlib import Path

from paper_detection_visualization import (ROOT, NAMES, COLORS, absolute, classify,
                                            ious, validate_record, write_csv)
import cv2
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch
import yaml


def prediction(a, index, gi, matrix, raw_indices):
    if index < 0:
        return dict(index=None, cls=None, confidence=None, iou=None, box=None)
    return dict(index=int(raw_indices[index]), cls=NAMES[int(a['cls'][index])],
                confidence=float(a['scores'][index]),
                iou=float(matrix[index, gi]) if gi >= 0 else None,
                box=a['boxes'][index].tolist())


def targets(base, ours, conf):
    rows = []
    for path in sorted(base):
        r = base[path]
        np.testing.assert_array_equal(r['gt_cls'], ours[path]['gt_cls'])
        np.testing.assert_allclose(r['gt_boxes'], ours[path]['gt_boxes'], atol=.05)
        a, b = classify(r, conf), classify(ours[path], conf)
        mats = [ious(z['boxes'], r['gt_boxes']) for z in (a, b)]
        indices = [np.flatnonzero(m[path]['scores'] >= conf) for m in (base, ours)]
        for gi, cls in enumerate(r['gt_cls']):
            ja, jb = int(a['hit'][gi]), int(b['hit'][gi])
            pa, pb = [prediction(z, j, gi, mat, ix) for z, j, mat, ix in
                      zip((a, b), (ja, jb), mats, indices)]
            if ja < 0 <= jb:
                kind = 'recovered_GT'
            elif jb < 0 <= ja:
                kind = 'lost_GT'
            elif ja >= 0 and jb >= 0 and abs(pb['iou'] - pa['iou']) >= .10:
                kind = 'better_localization' if pb['iou'] > pa['iou'] else 'worse_localization'
            else:
                continue
            nearest = []
            for z, mat, ix in zip((a, b), mats, indices):
                same = np.flatnonzero(z['cls'] == cls)
                j = int(same[np.argmax(mat[same, gi])]) if len(same) else -1
                nearest.append(prediction(z, j, gi, mat, ix))
            rows.append(dict(image=path, filename=Path(path).name, kind=kind,
                             gt_index_0based=int(gi), target_class=NAMES[int(cls)],
                             focus_box=r['gt_boxes'][gi].tolist(), baseline=pa, ours=pb,
                             nearest_baseline=nearest[0], nearest_ours=nearest[1],
                             delta_iou=pb['iou']-pa['iou'] if ja >= 0 and jb >= 0 else None,
                             GT_count=len(r['gt_cls']), manual_scene='pending visual review'))
        used = set(a['hit'][a['hit'] >= 0].tolist())
        pair_iou = ious(a['boxes'], b['boxes'])
        for ja in range(len(a['boxes'])):
            if ja in used:
                continue
            # A changed class on the same box is not a removed prediction.
            counterpart = float(pair_iou[ja].max()) if len(b['boxes']) else 0.
            max_gt = float(mats[0][ja].max()) if len(r['gt_cls']) else 0.
            # Strict spatial non-overlap is a selection criterion, NOT proof of background.
            if counterpart >= .5 or max_gt >= .1:
                continue
            pa = prediction(a, ja, -1, mats[0], indices[0])
            rows.append(dict(image=path, filename=Path(path).name,
                             kind='removed_unmatched_prediction', gt_index_0based=None,
                             target_class=NAMES[int(a['cls'][ja])], focus_box=pa['box'],
                             baseline=pa, ours=dict(index=None, cls=None, confidence=None, iou=None, box=None),
                             nearest_baseline=None, nearest_ours=None, delta_iou=None,
                             GT_count=len(r['gt_cls']), max_IoU_any_GT=max_gt,
                             max_IoU_any_class_ours=counterpart,
                             manual_scene='pending; unmatched does not establish a background false positive'))
    return rows


def choose(rows):
    pool = sorted(rows, key=lambda r:(r['image'], r['kind'], str(r['gt_index_0based'])))
    random.Random(42).shuffle(pool)
    selected, used = [], set()
    schedule = [(kind, cls) for kind in ('recovered_GT', 'better_localization')
                for cls in NAMES] + [('removed_unmatched_prediction', None)] * 1
    schedule += [('removed_unmatched_prediction', None), ('lost_GT', None), ('worse_localization', None)]
    for kind, cls in schedule:
        available = [r for r in pool if r['image'] not in used and r['kind'] == kind
                     and (cls is None or r['target_class'] == cls)]
        if not available:
            available = [r for r in pool if r['image'] not in used and r['kind'] == kind]
        if not available:
            continue
        # Favor readable panels without requiring the whole image to favor Ours.
        r = min(available, key=lambda z:(z['GT_count'] > 18, z['GT_count'] > 30)).copy()
        r['candidate_id'] = f'{len(selected)+1:02d}'
        r['counterexample'] = kind in ('lost_GT', 'worse_localization')
        with Image.open(r['image']) as im:
            w, h = im.size
        boxes = [r['focus_box']] + [r[k]['box'] for k in ('baseline','ours') if r[k]['box'] is not None]
        boxes = np.array(boxes)
        lo, hi = boxes[:, :2].min(0), boxes[:, 2:].max(0)
        cx, cy = (lo + hi) / 2
        rw = max(float((hi-lo)[0])*2.5, float((hi-lo)[1])*2.5*1.6, w*.18)
        rw = min(rw, float(w), float(h)*1.6)
        rh = rw/1.6
        x = float(np.clip(cx-rw/2, 0, w-rw))
        y = float(np.clip(cy-rh/2, 0, h-rh))
        r['roi_xyxy_original'] = [x, y, x+rw, y+rh]
        selected.append(r)
        used.add(r['image'])
    return selected


def visual_shortlist(rows, maps, out):
    """Readability-only selection aid; these measures are not detection/quality metrics."""
    pool = [r for r in rows if r['kind'] in ('recovered_GT', 'better_localization')]
    by_image = {}
    for r in pool:
        if r['GT_count'] > 18:
            continue
        by_image.setdefault(r['image'], []).append(r)
    ranked = []
    for path, options in by_image.items():
        im = cv2.imread(path)
        h,w = im.shape[:2]
        scale = min(1.,640/max(h,w))
        small = cv2.resize(im,None,fx=scale,fy=scale)
        gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
        contrast = float(gray.std())
        sharpness = float(cv2.Laplacian(gray,cv2.CV_32F).var())
        good = []
        for r in options:
            x1,y1,x2,y2=r['focus_box']
            # Exclude edge-cut and visually tiny focus targets from this aesthetic shortlist.
            if min(x1/w,y1/h,1-x2/w,1-y2/h)<.025 or (x2-x1)*(y2-y1)/(w*h)<.0015:
                continue
            a=classify(maps[0][path],.25)['hit']>=0
            b=classify(maps[1][path],.25)['hit']>=0
            lost=int((a&~b).sum())
            rr=r.copy()
            rr['visual_selection']=dict(contrast_thumbnail=contrast,sharpness_thumbnail=sharpness,
                                         image_size=[w,h],lost_matches_elsewhere=lost)
            good.append(rr)
        if good:
            # Rank by visibility only, not by greatest detection gain.
            score=np.log1p(sharpness)*contrast
            ranked.append((float(score),good))
    ranked.sort(key=lambda z:z[0],reverse=True)
    chosen=[]
    # Reserve representation of sea cucumbers/scallops as well as general readable scenes.
    for cls,kind in [('holothurian','recovered_GT'),('scallop','recovered_GT'),
                     ('holothurian','better_localization'),('scallop','better_localization')]+[(None,None)]*16:
        for _,options in ranked:
            if options[0]['image'] in {r['image'] for r in chosen}:
                continue
            matches=[r for r in options if (cls is None or r['target_class']==cls)
                     and (kind is None or r['kind']==kind)]
            if matches:
                chosen.append(matches[0]); break
    for i,r in enumerate(chosen):
        r['candidate_id']=f'{i+1:02d}'
        r['counterexample']=False
        w,h=r['visual_selection']['image_size']
        box=np.array(r['focus_box']); cx,cy=(box[:2]+box[2:])/2
        rw=min(max(float(box[2]-box[0])*2.4,float(box[3]-box[1])*2.4*1.6,w*.20),w,h*1.6)
        rh=rw/1.6; x=float(np.clip(cx-rw/2,0,w-rw)); y=float(np.clip(cy-rh/2,0,h-rh))
        r['roi_xyxy_original']=[x,y,x+rw,y+rh]
    fig,axes=plt.subplots((len(chosen)+2)//3,3,figsize=(15,3.25*((len(chosen)+2)//3)),squeeze=False)
    for ax in axes.flat: ax.axis('off')
    for ax,r in zip(axes.flat,chosen):
        image=cv2.cvtColor(cv2.imread(r['image']),cv2.COLOR_BGR2RGB)
        ax.imshow(image)
        box=r['focus_box']
        ax.add_patch(Rectangle((box[0],box[1]),box[2]-box[0],box[3]-box[1],fill=False,ec='#F0E442',lw=1))
        ax.set_title(f"{r['candidate_id']} {r['filename']}\n{r['target_class']} / {r['kind']}",fontsize=9)
    fig.tight_layout(pad=.5)
    fig.savefig(out/'readability_shortlist.png',dpi=120)
    plt.close(fig)
    (out/'readability_shortlist.json').write_text(json.dumps(chosen,indent=2),encoding='utf-8')
    print('SHORTLIST',out,len(chosen),flush=True)


def panel(ax, image, r, gt, roi, crop):
    ax.imshow(image)
    ax.axis('off')
    h, w = image.shape[:2]
    view = roi if crop else [0,0,w,h]
    ax.set_xlim(view[0], view[2]); ax.set_ylim(view[3], view[1])
    if gt:
        boxes, classes = r['gt_boxes'], r['gt_cls']
    else:
        keep = r['scores'] >= .25
        boxes, classes = r['boxes'][keep], r['cls'][keep]
    for box, cls in zip(boxes, classes):
        x1,y1,x2,y2 = box
        color = COLORS[int(cls)]
        ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,ec=color,lw=.8,clip_on=True))
        if x2 < view[0] or x1 > view[2] or y2 < view[1] or y1 > view[3]:
            continue
        tx = max(x1, view[0])
        ty = max(y1, view[1])
        ax.annotate(NAMES[int(cls)], (tx,ty), xytext=(0,2),textcoords='offset points',
                    fontsize=6.3, color=color, annotation_clip=True, clip_on=True,
                    bbox=dict(fc='white', ec='none', alpha=.78, pad=.15))
    if not crop:
        ax.add_patch(Rectangle((roi[0],roi[1]),roi[2]-roi[0],roi[3]-roi[1],
                               fill=False,ec='#F0E442',lw=1.4,ls='--'))


def render(cases, maps, output, full=False, pdf=False):
    # Shared 1.6:1 crops are directly below full images; no image range differs by model.
    ratios = []
    for c in cases:
        with Image.open(c['image']) as im:
            aspect = im.height/im.width
        ratios.extend([aspect,.625] if full else [.625])
    fig, axes = plt.subplots(len(ratios),3,figsize=(11.4,3.75*sum(ratios)+.65*len(cases)),
                             squeeze=False,gridspec_kw={'height_ratios':ratios})
    for i,c in enumerate(cases):
        image = cv2.cvtColor(cv2.imread(c['image']),cv2.COLOR_BGR2RGB)
        row = i*2 if full else i
        for j in range(3):
            record = maps[0 if j == 0 else j-1][c['image']]
            panel(axes[row,j],image,record,j==0,c['roi_xyxy_original'],not full)
            if i == 0:
                axes[row,j].set_title(['Ground Truth','YOLO11n','Ours'][j],fontsize=12,pad=18)
            if full:
                panel(axes[row+1,j],image,record,j==0,c['roi_xyxy_original'],True)
        title = f"{c['candidate_id']}  {c['filename']} | {c['kind']} | GT {c['gt_index_0based']} ({c['target_class']})"
        axes[row,0].text(0,1.015,title,transform=axes[row,0].transAxes,fontsize=7.6)
        info=[]
        for key in ('baseline','ours'):
            p=c[key]
            info.append(('no corresponding prediction' if c['gt_index_0based'] is None else 'no matched GT') if p['confidence'] is None else
                        f"{p['cls']}, score={p['confidence']:.4f}" +
                        (f", IoU={p['iou']:.4f}" if p['iou'] is not None else ', unmatched'))
        axes[row+(1 if full else 0),1].text(0,-.075,info[0],transform=axes[row+(1 if full else 0),1].transAxes,fontsize=7.5)
        axes[row+(1 if full else 0),2].text(0,-.075,info[1],transform=axes[row+(1 if full else 0),2].transAxes,fontsize=7.5)
    fig.subplots_adjust(left=.012,right=.995,bottom=.04,top=.92,wspace=.025,hspace=.28)
    fig.savefig(output.with_suffix('.png'),dpi=180,facecolor='white',bbox_inches='tight',pad_inches=.04)
    if pdf:
        fig.savefig(output.with_suffix('.pdf'),dpi=300,facecolor='white',bbox_inches='tight',pad_inches=.04)
    plt.close(fig)


def run(dataset, cfg, args):
    source=absolute(cfg['output'])/dataset
    out=absolute(args.out)/dataset
    (out/'individual').mkdir(parents=True,exist_ok=True)
    specs=[cfg['datasets'][dataset]['models'][i] for i in (0,2)]
    caches=[source/'predictions'/f'model_{i}.pt' for i in (0,2)]
    saved=[torch.load(p,map_location='cpu') for p in caches]
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['class_names']==NAMES and manifest['split']=='test'
    identities=[]
    for s,spec in zip(saved,specs):
        weight=absolute(spec['weights']).resolve()
        assert Path(s['weight']).resolve()==weight and s['split']=='test'
        assert s['protocol']=={k:v for k,v in manifest['protocol'].items() if k!='device'}
        ckpt=torch.load(weight,map_location='cpu')
        model=ckpt.get('ema') if ckpt.get('ema') is not None else ckpt['model']
        assert [model.names[i] for i in range(len(model.names))]==NAMES
        train_args=yaml.safe_load((weight.parent.parent/'args.yaml').read_text(encoding='utf-8'))
        assert absolute(train_args['data']).resolve()==absolute(cfg['datasets'][dataset]['data']).resolve()
        modules=sorted(set(type(m).__name__ for m in model.modules()))
        is_ours=spec is specs[-1]
        assert ('UDDCAConv' in modules)==is_ours and ('SRCF' in modules)==is_ours
        assert bool(model.yaml.get('fps',{}).get('enabled',False))==is_ours
        identities.append(dict(name=spec['name'],weight=str(weight),training_args=train_args,
                               checkpoint_yaml=model.yaml,cache=str(caches[len(identities)].resolve())))
        del model,ckpt
    maps=[{r['image']:r for r in s['records']} for s in saved]
    assert set(maps[0])==set(maps[1])
    if args.shortlist_ids:
        ids=set(args.shortlist_ids.split(','))
        shortlist=json.loads((out/'readability_shortlist.json').read_text(encoding='utf-8'))
        selected=[r for r in shortlist if r['candidate_id'] in ids]
        assert {r['candidate_id'] for r in selected}==ids
        for r in selected:
            for m in maps:
                validate_record(m[r['image']],NAMES)
            render([r],maps,out/'individual'/f"readable_{r['candidate_id']}_{Path(r['image']).stem}",full=True,pdf=True)
        render(selected,maps,out/'readable_comparison_candidates')
        (out/'visually_selected.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
        print('READABLE COMPARISONS',out,flush=True)
        return
    all_rows=targets(*maps,.25)
    if args.visual_shortlist:
        visual_shortlist(all_rows,maps,out)
        return
    chosen=choose(all_rows)
    for c in chosen:
        for m in maps:
            validate_record(m[c['image']],NAMES)
    # Persist every target-level candidate, not only favorable selections.
    fields=['image','filename','kind','gt_index_0based','target_class','focus_box','baseline','ours',
            'nearest_baseline','nearest_ours','delta_iou','GT_count','max_IoU_any_GT',
            'max_IoU_any_class_ours','manual_scene']
    write_csv(out/'all_target_candidates.csv',[{k:r.get(k) for k in fields} for r in all_rows])
    (out/'candidate_selection.json').write_text(json.dumps(chosen,indent=2),encoding='utf-8')
    flat=[]
    for c in chosen:
        row={k:c.get(k) for k in ('candidate_id','filename','kind','gt_index_0based','target_class','delta_iou','roi_xyxy_original','counterexample','manual_scene')}
        for role in ('baseline','ours'):
            row.update({role+'_'+k:v for k,v in c[role].items()})
        flat.append(row)
    write_csv(out/'selected_target_evidence.csv',flat)
    for c in chosen:
        print(dataset,c['candidate_id'],c['filename'],c['kind'],flush=True)
        render([c],maps,out/'individual'/f"{c['candidate_id']}_{Path(c['image']).stem}",full=True,pdf=True)
    positive=[c for c in chosen if not c['counterexample']]
    for i in range(0,len(positive),5):
        render(positive[i:i+5],maps,out/f'candidate_contact_sheet_{i//5+1}')
    negative=[c for c in chosen if c['counterexample']]
    if negative:
        render(negative,maps,out/'counterexamples')
    record=dict(dataset=dataset,data=str(absolute(cfg['datasets'][dataset]['data'])),
                split='test',images=len(maps[0]),GT=sum(len(r['gt_cls']) for r in maps[0].values()),
                classes=NAMES,display_conf=.25,protocol=saved[0]['protocol'],models=identities,
                font=plt.rcParams['font.family'],candidate_count=len(chosen),
                all_target_candidates=len(all_rows),seed=42)
    (out/'manifest.json').write_text(json.dumps(record,indent=2,default=str),encoding='utf-8')
    lines=['# Target-region candidate previews','',
           'No training, inference, model/weight/data/annotation edits. Existing original-coordinate caches only.',
           'Three columns: Ground Truth / YOLO11n / Ours. Shared display conf=0.25; native cached postprocessing unchanged.',
           'Same-class IoU>=0.50, stable confidence-descending one-to-one GT matching. GT indices are zero-based.',
           'IoU differences compare matched predictions for exactly the same GT. Localization candidates require |delta IoU|>=0.10 for visibility, not as an evaluation threshold.',
           'All display-threshold predictions are retained on the full image. Yellow dashed ROI is identical in all columns.',
           'A removed unmatched prediction has max IoU<0.1 to any GT and no Ours box of any class overlapping it at IoU>=0.5; this is NOT proof of background.',
           'Nearest_* records are diagnostic alternatives, not one-to-one matches. No matched GT does not mean no nearby prediction.',
           'Scenes and background status remain pending visual review. Fixed-seed outcome-stratified selections are not representative performance estimates.',
           'PNG previews are 180dpi; PDF has vector boxes/text and raster photographs. Old outputs/caches are preserved.',
           '', 'Reproduce: `D:/MyEnvs/ducnet/python.exe tools/paper_target_region_candidates.py --dataset '+dataset+' --out '+args.out+'`','',
           '| ID | Image | Difference | GT | Class | Baseline IoU | Ours IoU |',
           '|---|---|---|---|---|---|---|']
    for c in chosen:
        lines.append(f"| {c['candidate_id']} | {c['filename']} | {c['kind']} | {c['gt_index_0based']} | {c['target_class']} | {c['baseline']['iou']} | {c['ours']['iou']} |")
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('DONE',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['duo','urpc2021','both'],default='both')
    p.add_argument('--config',default='configs/paper_detection_visualization.yaml')
    p.add_argument('--out',default='runs/paper_visualization/target_regions_20261017')
    p.add_argument('--visual-shortlist',action='store_true',help='Create clearer full-image shortlist before drawing comparisons')
    p.add_argument('--shortlist-ids',help='Render manually reviewed IDs from the saved readability shortlist, e.g. 03,13,16')
    args=p.parse_args()
    cfg=yaml.safe_load(absolute(args.config).read_text(encoding='utf-8'))
    installed={f.name for f in font_manager.fontManager.ttflist}
    font=cfg['font'] if cfg['font'] in installed else 'DejaVu Serif'
    plt.rcParams.update({'font.family':font,'pdf.fonttype':42})
    for ds in ('duo','urpc2021') if args.dataset=='both' else (args.dataset,):
        run(ds,cfg,args)
