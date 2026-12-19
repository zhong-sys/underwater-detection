"""Train/val-only error, supervision and counterfactual audit of existing dual-module checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_uddca_srcf_gradients import ROOT, file_sha, state_sha, write_json
import cv2
import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Subset
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import YAML
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.torch_utils import init_seeds


def save_csv(path, rows):
    if not rows: return
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def stats(x):
    a=np.asarray(x,dtype=float); a=a[np.isfinite(a)]
    return dict(n=len(a),mean=float(a.mean()) if len(a) else None,
                p5=float(np.percentile(a,5)) if len(a) else None,
                median=float(np.median(a)) if len(a) else None,
                p95=float(np.percentile(a,95)) if len(a) else None)


def image_features(path):
    image=cv2.imread(str(path)); h,w=image.shape[:2]
    image=cv2.resize(image,(max(1,round(w*min(512/w,512/h))),max(1,round(h*min(512/w,512/h)))))
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    return dict(brightness=float(gray.mean()/255), contrast=float(gray.std()/255),
                laplacian_var=float(cv2.Laplacian(gray,cv2.CV_32F).var()))


def aligned_iou(a,b):
    inter=(torch.minimum(a[:,2:],b[:,2:])-torch.maximum(a[:,:2],b[:,:2])).clamp_min(0).prod(1)
    aa=(a[:,2:]-a[:,:2]).clamp_min(0).prod(1); bb=(b[:,2:]-b[:,:2]).clamp_min(0).prod(1)
    return inter/(aa+bb-inter+1e-9)


def dataset_audit(data, output):
    """Only train/val are enumerated. Exact byte duplicates are not perceptual near-duplicates."""
    result={}; all_hashes={}; labels_by_split={}
    for split in ('train','val'):
        ds=YOLODataset(img_path=data[split],data=data,imgsz=640,batch_size=16,hyp=get_cfg(),
                       augment=False,rect=False,cache=False,task='detect',prefix=f'audit {split}: ')
        hashes=defaultdict(list); counts=Counter(); sizes=[]; invalid=[]; duplicate_labels=[]
        for label in ds.labels:
            f=label['im_file']; hashes[file_sha(f)].append(f)
            cls=label['cls'].reshape(-1).astype(int); boxes=label['bboxes']
            counts.update(cls.tolist())
            if len(boxes):
                sizes.extend((np.sqrt(boxes[:,2]*boxes[:,3])*640).tolist())
                invalid.extend([f]*int(np.sum(~np.isfinite(boxes).all(1) | (boxes[:,2:]<=0).any(1))))
                packed=np.column_stack((cls,boxes))
                if len(np.unique(packed,axis=0))!=len(packed): duplicate_labels.append(f)
        result[split]=dict(images=len(ds),class_instances={data['names'][k]:counts[k] for k in range(len(data['names']))},
            normalized_sqrt_area_at640=stats(sizes),invalid_box_files=invalid,duplicate_label_files=duplicate_labels,
            exact_duplicate_image_groups=[v for v in hashes.values() if len(v)>1])
        all_hashes[split]=hashes; labels_by_split[split]=ds
    shared=all_hashes['train'].keys() & all_hashes['val'].keys()
    result['exact_train_val_overlap']=[dict(sha256=k,train=all_hashes['train'][k],val=all_hashes['val'][k]) for k in sorted(shared)]
    result['limits']='Exact JPEG/file bytes only; no claim that absent exact duplicates excludes near-duplicate scenes. Label checks apply to loader-accepted labels.'
    write_json(output/'data_audit.json',result)
    return labels_by_split


def error_match(pred, gt, cls, iou_threshold):
    """Custom confidence-ordered diagnosis at fixed conf=.25, NOT TIDE dAP or AP matching."""
    keep=pred['conf']>=.25
    boxes, pc, scores=pred['bboxes'][keep],pred['cls'][keep].long(),pred['conf'][keep]
    overlap=(box_iou(gt,boxes) if len(gt) else torch.zeros(0,len(boxes),device=boxes.device)).cpu().numpy()
    pc, scores, cls = pc.cpu().numpy(), scores.cpu().numpy(), cls.cpu().numpy()
    used=set(); kinds=Counter(); matched=[]; labels=[]
    for j in np.argsort(-scores,kind='stable').tolist():
        ious=overlap[:,j]; same=cls==pc[j]
        candidates=[i for i in range(len(gt)) if i not in used and same[i] and ious[i]>=iou_threshold]
        if candidates:
            i=max(candidates,key=lambda i:float(ious[i])); used.add(i); kinds['TP']+=1; matched.append(i); label='TP'
        elif bool(((ious>=iou_threshold)&same).any()): label='duplicate'
        elif bool((ious>=iou_threshold).any()): label='classification'
        elif bool(((ious>=.1)&same).any()): label='localization'
        elif bool((ious>=.1).any()): label='mixed_class_localization'
        else: label='background_or_unlabelled'
        if label!='TP': kinds[label]+=1
        labels.append(dict(score=float(scores[j]),pred_class=int(pc[j]),kind=label,
                           maximum_iou=float(ious.max()) if len(ious) else 0.0))
    return kinds,used,labels


def make_validator(model,data,device,folder,iou=.7):
    v=DetectionValidator(args=dict(data=data,split='val',imgsz=640,batch=16,device=str(device),workers=0,
        rect=True,conf=.001,iou=iou,max_det=300,half=False,plots=False,augment=False),save_dir=folder)
    v.device=device; v.data=check_det_dataset(data,autodownload=False); v.stride=int(model.stride.max())
    v.training=False; v.init_metrics(model)
    return v


def analyze(args):
    init_seeds(42,deterministic=True); torch.set_num_threads(1)
    output=Path(args.output).resolve(); output.mkdir(parents=True,exist_ok=False)
    device=torch.device(f'cuda:{args.device}' if args.device!='cpu' else 'cpu')
    weight=Path(args.weights).resolve(); sha=file_sha(weight)
    model,ckpt=load_checkpoint(str(weight),device=device,fuse=False); model.float().eval()
    canonical=YAML.load(ROOT/'yolo11n-uddca-srcf-p5p4-only.yaml')
    assert all(model.yaml[k]==canonical[k] for k in ('backbone','head','scales'))
    assert getattr(model,'uapc',None) is None and getattr(model,'unit_module',None) is None
    model.args=get_cfg(overrides=ckpt['train_args']); criterion=model.init_criterion()
    assert criterion.cls_loss_type=='bce' and not criterion.fps_enabled
    before=state_sha(model); data=check_det_dataset(args.data,autodownload=False)
    datasets=dataset_audit(data,output) if not args.smoke else {}
    captured={}
    def hook(m,a,o): captured.update(inputs=a,outputs=o)
    handle=criterion.assigner.register_forward_hook(hook)
    all_summaries={}
    try:
        for split in ('val','train'):
            if args.smoke and split=='train': continue
            folder=output/split; folder.mkdir()
            validators={key:make_validator(model,args.data,device,folder/key,iou=.9 if key=='nms09' else .7)
                        for key in ('baseline','no_p5','nms09')}
            if split=='val':
                loader=validators['baseline'].get_dataloader(data['val'],args.batch)
            else:
                ds=datasets['train']; count=min(256,len(ds)); indices=sorted(np.random.default_rng(42).choice(len(ds),count,replace=False),key=lambda i:ds.im_files[int(i)])
                loader=DataLoader(Subset(ds,[int(i) for i in indices]),batch_size=args.batch,shuffle=False,num_workers=0,collate_fn=ds.collate_fn)
            gt_rows=[]; det_rows=[]; positive_rows=[]; image_rows=[]; taxonomy=defaultdict(Counter); files=[]
            with torch.no_grad():
                for batch_index, raw_batch in enumerate(loader):
                    if args.smoke and batch_index>=1: break
                    batch=validators['baseline'].preprocess(raw_batch)
                    decoded,raw=model(batch['img']); losses,_=criterion(raw,batch)
                    assert isinstance(raw,dict) and {'boxes','scores','feats'}.issubset(raw)
                    fg=captured['outputs'][3].bool(); assigned_boxes=captured['outputs'][1]
                    target_scores=captured['outputs'][2]; gt_indices=captured['outputs'][4]
                    sizes=[f.shape[2]*f.shape[3] for f in raw['feats']]
                    head=model.model[-1]; entropy=-(raw['boxes'].reshape(len(batch['img']),4,head.reg_max,-1).softmax(2).clamp_min(1e-12).log()*raw['boxes'].reshape(len(batch['img']),4,head.reg_max,-1).softmax(2)).sum(2).mean(1)/math.log(head.reg_max)
                    no_p5=decoded.clone(); no_p5[:,4:,sum(sizes[:2]):]=0
                    predictions={k:v.postprocess(no_p5.clone() if k=='no_p5' else decoded.clone()) for k,v in validators.items()}
                    for key,v in validators.items(): v.update_metrics(predictions[key],batch)
                    starts=np.cumsum([0]+sizes)
                    for si,path in enumerate(batch['im_file']):
                        files.append(path); p=predictions['baseline'][si]; pb=validators['baseline']._prepare_batch(si,batch)
                        gt,cls=pb['bboxes'],pb['cls'].long(); n=len(gt)
                        candidates=xywh2xyxy(decoded[si,:4].T); probs=decoded[si,4:].T
                        pair=box_iou(gt,candidates) if n else torch.zeros(0,len(candidates),device=device)
                        post=box_iou(gt,p['bboxes']) if n and len(p['conf']) else torch.zeros(n,len(p['conf']),device=device)
                        sizes_gt=(gt[:,2:]-gt[:,:2]).clamp_min(0)
                        crowd=box_iou(gt,gt) if n else torch.zeros(0,0,device=device)
                        if n: crowd.fill_diagonal_(0)
                        features=image_features(path)
                        image_rows.append(dict(path=path,gt_count=n,pred_count_conf001=len(p['conf']),**features))
                        matches={}
                        for th in (.5,.75):
                            counts,used,details=error_match(p,gt,cls,th); taxonomy[str(th)].update(counts); matches[th]=used
                            for row in details: det_rows.append(dict(path=path,iou_threshold=th,**row))
                        for gi in range(n):
                            raw_iou=pair[gi]; raw_score=probs[:,cls[gi]]; same=cls[gi]==p['cls'].long()
                            post_iou=post[gi]*same.float() if len(p['conf']) else torch.zeros(0,device=device)
                            geom=float(raw_iou.max()); best001=float(raw_iou.masked_fill(raw_score<.001,0).max())
                            post001=float(post_iou.max()) if len(post_iou) else 0.0
                            post025=float(post_iou.masked_fill(p['conf']<.25,0).max()) if len(post_iou) else 0.0
                            row=dict(path=path,gt_index=gi,cls=int(cls[gi]),width=float(sizes_gt[gi,0]),height=float(sizes_gt[gi,1]),
                                area=float(sizes_gt[gi].prod()),max_other_gt_iou=float(crowd[gi].max()),gt_count=n,
                                raw_best_iou_any_score=geom,raw_best_iou_gtclass_conf001=best001,
                                post_best_iou_gtclass_conf001=post001,post_best_iou_gtclass_conf025=post025,**features)
                            row['scale']='small' if row['area']<1024 else 'medium' if row['area']<9216 else 'large'
                            for th in (.5,.75):
                                suffix='50' if th==.5 else '75'
                                if gi in matches[th]: reason='detected'
                                elif post025>=th: reason='one_to_one_competition'
                                elif post001>=th: reason='low_score_after_nms'
                                elif best001>=th: reason='nms_or_maxdet_removed'
                                elif geom>=th: reason='gt_class_score_below_0001'
                                elif geom>=.1: reason='localization_candidate_below_iou'
                                else: reason='no_geometric_candidate'
                                row['status'+suffix]=reason
                                good=raw_iou>=th
                                row['max_gtclass_score_iou'+suffix]=float(raw_score[good].max()) if good.any() else 0.0
                            gt_rows.append(row)
                        for level,(start,end) in enumerate(zip(starts[:-1],starts[1:])):
                            indices=fg[si,start:end].nonzero().flatten()+int(start)
                            if not len(indices): continue
                            pd=candidates[indices]; tb=assigned_boxes[si,indices]
                            ious=aligned_iou(pd,tb); weights=target_scores[si,indices].sum(1)
                            assigned_gt=gt_indices[si,indices].long()
                            gt_classes=batch['cls'][batch['batch_idx']==si].flatten().long()[assigned_gt]
                            values=torch.stack((indices.float(),assigned_gt.float(),weights,ious,
                                                entropy[si,indices],probs[indices,gt_classes]),dim=1).cpu().tolist()
                            for anchor,gi,tw,overlap,ent,confidence in values:
                                positive_rows.append(dict(path=path,level='P'+str(level+3),anchor=int(anchor),gt_index=int(gi),
                                    target_score=tw,iou=overlap,entropy=ent,gtclass_confidence=confidence))
                        if split=='val' and len(files)<=6:
                            im=(batch['img'][si].cpu().permute(1,2,0).numpy()[...,::-1]*255).astype(np.uint8).copy()
                            for box in gt.cpu().numpy().astype(int): cv2.rectangle(im,tuple(box[:2]),tuple(box[2:]),(0,255,0),1)
                            for box,score,c in zip(p['bboxes'],p['conf'],p['cls']):
                                if score<.25: continue
                                b=box.cpu().numpy().astype(int); cv2.rectangle(im,tuple(b[:2]),tuple(b[2:]),(0,0,255),1)
                                cv2.putText(im,f'{int(c)} {float(score):.2f}',tuple(b[:2]),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,0,255),1)
                            cv2.imwrite(str(folder/f'fixed_{len(files):02d}.jpg'),im)
                    print(f'{weight.parent.parent.name} {split} batch {batch_index+1}/{len(loader)}',flush=True)
            metrics={}
            for key,v in validators.items():
                result=v.get_stats(); box=v.metrics.box
                metrics[key]=dict(overall=result,AP75=float(box.map75),AP90=float(box.all_ap[:,8].mean()),
                    per_class=[dict(name=data['names'][int(c)],AP50=float(box.ap50[i]),AP50_95=float(box.ap[i])) for i,c in enumerate(box.ap_class_index)])
            subgroups={}
            for field in ('cls','scale'):
                for value in sorted(set(r[field] for r in gt_rows),key=str):
                    rs=[r for r in gt_rows if r[field]==value]
                    subgroups[f'{field}={value}']=dict(gt=len(rs),statuses50=dict(Counter(r['status50'] for r in rs)),statuses75=dict(Counter(r['status75'] for r in rs)))
            level_summary={}
            for level in ('P3','P4','P5'):
                rs=[r for r in positive_rows if r['level']==level]
                level_summary[level]=dict(positive_count=len(rs),effective_target_gt_1e_12=sum(r['target_score']>1e-12 for r in rs),
                    target_score_mass=sum(r['target_score'] for r in rs),iou=stats([r['iou'] for r in rs]),
                    entropy=stats([r['entropy'] for r in rs]),confidence=stats([r['gtclass_confidence'] for r in rs]))
            corrs={}
            for field in ('width','height','area','gt_count','max_other_gt_iou','brightness','contrast','laplacian_var'):
                x=np.asarray([r[field] for r in gt_rows]); y=np.asarray([r['post_best_iou_gtclass_conf001'] for r in gt_rows])
                correlation=float(spearmanr(x,y).statistic) if len(np.unique(x))>1 else None
                corrs[field]=correlation if correlation is None or np.isfinite(correlation) else None
            summary=dict(images=len(files),GT=len(gt_rows),metrics=metrics,
                statuses50=dict(Counter(r['status50'] for r in gt_rows)),statuses75=dict(Counter(r['status75'] for r in gt_rows)),
                error_taxonomy={k:dict(v) for k,v in taxonomy.items()},subgroups=subgroups,TAL=level_summary,
                descriptive_spearman_with_best_postnms_gtclass_iou=corrs,
                limits='GT candidate coverage permits shared predictions, not AP/one-to-one recall; fixed conf.25 taxonomy is not TIDE dAP. nms_or_maxdet_removed combines both effects. No foreground/background causality from image proxies.')
            write_json(folder/'summary.json',summary); write_json(folder/'files.json',files)
            save_csv(folder/'GT_errors.csv',gt_rows); save_csv(folder/'detections.csv',det_rows)
            save_csv(folder/'TAL_positives.csv',positive_rows); save_csv(folder/'images.csv',image_rows)
            all_summaries[split]=summary
    finally: handle.remove()
    assert state_sha(model)==before and file_sha(weight)==sha
    write_json(output/'summary.json',dict(weights=str(weight),sha256=sha,data=str(Path(args.data).resolve()),
        model_unchanged=True,checkpoint_unchanged=True,split_results=all_summaries,
        counterfactuals='No P5 score outputs and NMS IoU=.9 are diagnostics only; no proposal to deploy or retrain automatically.'))


def resolution_probe(args):
    """One prespecified input-resolution counterfactual, not a deployed lightweight improvement."""
    from functools import partial
    from unittest.mock import patch
    from ultralytics import YOLO
    from ultralytics.nn.autobackend import AutoBackend
    output=Path(args.output).resolve(); output.mkdir(parents=True,exist_ok=False)
    init_seeds(42,deterministic=True); torch.set_num_threads(1)
    weight=Path(args.weights).resolve(); checksum=file_sha(weight)
    yolo=YOLO(str(weight)); before=state_sha(yolo.model.float())
    with patch('ultralytics.engine.validator.AutoBackend',partial(AutoBackend,fuse=False)):
        result=yolo.val(data=args.data,split='val',imgsz=args.probe_resolution,batch=args.batch,
            device=args.device,workers=0,rect=True,conf=.001,iou=.7,max_det=300,half=False,
            augment=False,plots=False,seed=42,project=str(output),name='val',exist_ok=False)
    assert file_sha(weight)==checksum and state_sha(yolo.model)==before
    write_json(output/'summary.json',dict(weights=str(weight),imgsz=args.probe_resolution,batch=args.batch,
        protocol='val only; FP32; rect=True; no fusion; conf.001; NMS.7; max_det300; no TTA',
        metrics=result.results_dict,AP75=float(result.box.map75),AP90=float(result.box.all_ap[:,8].mean()),
        per_class=[dict(name=result.names[int(c)],AP50=float(result.box.ap50[i]),AP50_95=float(result.box.ap[i]))
                   for i,c in enumerate(result.box.ap_class_index)],model_unchanged=True,checkpoint_unchanged=True,
        warning='Resolution counterfactual changes input computation cost; not evidence of lightweight deployment gains or a need for a new module.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True); p.add_argument('--data',required=True)
    p.add_argument('--device',default='0'); p.add_argument('--batch',type=int,default=16)
    p.add_argument('--output',required=True); p.add_argument('--smoke',action='store_true')
    p.add_argument('--probe-resolution',type=int,default=0)
    args=p.parse_args()
    resolution_probe(args) if args.probe_resolution else analyze(args)
