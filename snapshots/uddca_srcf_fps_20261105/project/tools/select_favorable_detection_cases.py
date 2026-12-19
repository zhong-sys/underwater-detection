"""Select explicitly favorable qualitative cases from existing predictions only."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageOps
from matplotlib import font_manager
import matplotlib.pyplot as plt

from paper_detection_visualization import ROOT, NAMES, classify, figure, write_csv


def run(dataset, cfg, output, preview_only):
    source = ROOT / cfg['output'] / dataset
    out = output / dataset
    (out/'individual').mkdir(parents=True, exist_ok=True)
    (out/'zooms').mkdir(exist_ok=True)
    maps = [{r['image']:r for r in torch.load(source/'predictions'/f'model_{i}.pt', map_location='cpu')['records']} for i in range(3)]
    specs = cfg['datasets'][dataset]['models']
    eligible, audit = [], []
    for path, record in maps[0].items():
        a = [classify(m[path],cfg['display_conf']) for m in maps]
        hit = [r['hit']>=0 for r in a]
        tp = [int(h.sum()) for h in hit]
        unmatched = [len(r['boxes'])-tp[i] for i,r in enumerate(a)]
        lost = [int((hit[i]&~hit[2]).sum()) for i in (0,1)]
        recovered = [int((~hit[i]&hit[2]).sum()) for i in (0,1)]
        common = np.where(hit[2]&~hit[0]&~hit[1])[0].tolist()
        ok = not any(lost) and min(recovered)>0 and unmatched[2]<=min(unmatched[:2])
        audit.append(dict(image=path,GT=len(hit[0]),baseline_TP=tp[0],v8_TP=tp[1],ours_TP=tp[2],
                          baseline_unmatched=unmatched[0],v8_unmatched=unmatched[1],ours_unmatched=unmatched[2],
                          lost_vs_baseline=lost[0],lost_vs_v8=lost[1],strict_favorable=int(ok)))
        if not ok:
            continue
        with Image.open(path) as im:
            w,h=im.size
        focus = common or np.where(hit[2]&~hit[0])[0].tolist()
        eligible.append(dict(image=path,filename=Path(path).name,focus_candidates=focus,
                             TP=tp,unmatched=unmatched,GT=len(hit[0]),size=[w,h]))
    write_csv(out/'all_image_selection_audit.csv',audit)
    rng=random.Random(42)
    eligible.sort(key=lambda r:r['image']); rng.shuffle(eligible)
    eligible.sort(key=lambda r:(r['GT']>18,r['unmatched'][2]>1))
    chosen=[]; used=set()
    for cls in (0,2,1,3):
        pool=[r for r in eligible if r['image'] not in used and any(maps[0][r['image']]['gt_cls'][g]==cls for g in r['focus_candidates'])]
        if not pool:
            pool=[r for r in eligible if r['image'] not in used]
        if not pool:
            continue
        r=pool[0].copy(); used.add(r['image'])
        focus=[g for g in r['focus_candidates'] if maps[0][r['image']]['gt_cls'][g]==cls] or r['focus_candidates']
        gi=int(focus[0]); box=maps[0][r['image']]['gt_boxes'][gi]; w,h=r['size']
        cx,cy=(box[:2]+box[2:])/2
        rw=max(float(box[2]-box[0])*3,w*.18); rh=max(float(box[3]-box[1])*3,h*.18)
        r.update(focus_gt=gi,focus_class=NAMES[int(maps[0][r['image']]['gt_cls'][gi])],
                 roi=[float(max(0,cx-rw/2)),float(max(0,cy-rh/2)),float(min(w,cx+rw/2)),float(min(h,cy+rh/2))],
                 reason='Favorable qualitative case: more matched GT than both comparators, no lost matched GT, no increase in unmatched predictions.')
        chosen.append(r)
    (out/'selected_images.json').write_text(json.dumps(chosen,indent=2),encoding='utf-8')
    previews=[]
    shortlist=chosen+[r for r in eligible if r['image'] not in used][:12-len(chosen)]
    for i,r in enumerate(shortlist):
        if 'roi' not in r:
            r=r.copy(); r['roi']=[0,0,*r['size']]
        p=out/'individual'/f'{i:02d}_{Path(r["image"]).stem}'
        figure([r],maps,specs,cfg,p)
        previews.append(p.with_suffix('.png'))
    sheet=Image.new('RGB',(2400,180*((len(previews)+2)//3)),'white')
    for i,p in enumerate(previews):
        with Image.open(p) as im: tile=ImageOps.contain(im.convert('RGB'),(800,180))
        sheet.paste(tile,((i%3)*800,(i//3)*180))
    sheet.save(out/'favorable_contact_sheet.png')
    if not preview_only:
        figure(chosen,maps,specs,cfg,out/'main_comparison',formal=True,zoom=True)
        for i,r in enumerate(chosen):
            figure([r],maps,specs,cfg,out/'zooms'/f'row_{i+1}',formal=True,crop_only=True)
    lines=['# Explicitly selected favorable qualitative examples','',
           'Not a representative sample and not evidence of average superiority. Original failure-case figures are preserved.',
           'All selections use the same confidence threshold 0.25, same-class IoU>=0.5 score-greedy one-to-one matching.',
           'Requirement: more matched GT than both YOLO11n and YOLOv8n; no previously matched GT lost against either; unmatched prediction count no larger than either.',
           'Unmatched predictions are not verified background false positives. Scene properties require manual review.',
           f'Eligible images: {len(eligible)} / {len(maps[0])}. Seed42; class-stratified selection with a preference for readable panels, not maximization of the largest gain.',
           f'Source caches: {source / "predictions"}. No inference, training, prediction modification or threshold adjustment.',
           '', '| Row | Image | Focus class | GT | YOLO11n TP / unmatched | YOLOv8n TP / unmatched | Ours TP / unmatched |',
           '|---|---|---|---:|---|---|---|']
    for i,r in enumerate(chosen):
        lines.append(f"| {i+1} | {r['filename']} | {r['focus_class']} | {r['GT']} | {r['TP'][0]} / {r['unmatched'][0]} | {r['TP'][1]} / {r['unmatched'][1]} | {r['TP'][2]} / {r['unmatched'][2]} |")
    lines+=['','Suggested caption: Selected favorable qualitative examples on '+dataset+'. Ours recovers additional annotated targets at a shared display threshold. These selected examples do not imply improvement on every image; failure cases are provided separately.']
    (out/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['duo','urpc2021','both'],default='both')
    p.add_argument('--preview-only',action='store_true')
    p.add_argument('--out',default='runs/paper_visualization/favorable_20261016')
    args=p.parse_args()
    cfg=yaml.safe_load((ROOT/'configs/paper_detection_visualization.yaml').read_text(encoding='utf-8'))
    installed={f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({'font.family':cfg['font'] if cfg['font'] in installed else 'DejaVu Serif','pdf.fonttype':42})
    for ds in ['duo','urpc2021'] if args.dataset=='both' else [args.dataset]:
        run(ds,cfg,ROOT/args.out,args.preview_only)
