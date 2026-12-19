"""Exact per-GT train supervision audit; one original TAL call per batch, no training or test."""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_uddca_srcf_gradients import ROOT, file_sha, state_sha, write_json
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils import YAML
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.torch_utils import init_seeds


def save_csv(path, rows):
    if not rows: return
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row))); writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def describe(values):
    x=np.asarray([v for v in values if v is not None],dtype=np.float64)
    x=x[np.isfinite(x)]
    if not len(x): return dict(n=0,mean=None,q25=None,median=None,q75=None)
    q=np.percentile(x,[25,50,75])
    return dict(n=len(x),mean=float(x.mean()),q25=float(q[0]),median=float(q[1]),q75=float(q[2]))


class OriginalCapture:
    """Wrap original bound methods only to clone returned/intermediate values, without changing results."""
    METHODS=('select_candidates_in_gts','select_topk_candidates','get_pos_mask','select_highest_overlaps')

    def __init__(self, criterion):
        self.criterion=criterion; self.assigner=criterion.assigner; self.originals={}; self.data={}; self.calls=Counter()
        for name in self.METHODS:
            own=name in self.assigner.__dict__
            original=getattr(self.assigner,name)
            self.originals[name]=(own,self.assigner.__dict__.get(name),original)
            def wrapper(*args,_name=name,_original=original,**kwargs):
                self.calls[_name]+=1
                if _name=='select_highest_overlaps':
                    self.data['pre_conflict']=args[0].detach().clone()
                out=_original(*args,**kwargs)
                if _name=='select_candidates_in_gts': self.data['legal']=out.detach().clone().bool()
                elif _name=='select_topk_candidates': self.data['topk']=out.detach().clone().bool()
                elif _name=='get_pos_mask':
                    self.data['alignment']=out[1].detach().clone()
                    self.data['tal_quality']=out[2].detach().clone()
                elif _name=='select_highest_overlaps': self.data['final_pairs']=out[2].detach().clone().bool()
                return out
            setattr(self.assigner,name,wrapper)
        self.handles=[self.assigner.register_forward_pre_hook(self.pre),self.assigner.register_forward_hook(self.post),
                      criterion.bbox_loss.register_forward_pre_hook(self.bbox_pre)]

    def reset(self): self.data={}; self.calls=Counter()

    def pre(self,module,args):
        self.calls['TAL_forward']+=1
        self.data['inputs']=tuple(x.detach() for x in args)

    def post(self,module,args,out): self.data['outputs']=tuple(x.detach() for x in out)

    def bbox_pre(self,module,args):
        self.calls['bbox_forward']+=1
        if args and 'bbox_inputs' not in self.data:
            names=list(inspect.signature(type(module).forward).parameters)[1:]
            assert len(args)==len(names)
            self.data['bbox_inputs']=dict(zip(names,args))

    def close(self):
        for h in self.handles: h.remove()
        for name,(own,value,original) in self.originals.items():
            if own: setattr(self.assigner,name,value)
            else: delattr(self.assigner,name)


def matched_gt_indices(validator, pred, gt, classes):
    """Recover GT indices with repository's exact IoU-descending matching; cross-check its TP booleans."""
    overlap=box_iou(gt,pred['bboxes'])
    official=validator.match_predictions(pred['cls'],classes,overlap).cpu().numpy()
    matrix=(overlap*(classes[:,None]==pred['cls'][None,:])).cpu().numpy()
    found={}
    for column,threshold in enumerate(validator.iouv.cpu().tolist()):
        pairs=np.array(np.nonzero(matrix>=threshold)).T
        if len(pairs)>1:
            pairs=pairs[matrix[pairs[:,0],pairs[:,1]].argsort()[::-1]]
            pairs=pairs[np.unique(pairs[:,1],return_index=True)[1]]
            pairs=pairs[np.unique(pairs[:,0],return_index=True)[1]]
        expected=np.zeros(len(pred['conf']),dtype=bool)
        if len(pairs): expected[pairs[:,1]]=True
        assert np.array_equal(expected,official[:,column]), 'GT-index recovery differs from original validator matching'
        if column in (0,5): found[50 if column==0 else 75]={int(gi):int(pi) for gi,pi in pairs}
    return found


def per_gt_loss(criterion, bbox_inputs, image_index, gt_index, final_indices, fg, original_batch):
    if not bool((fg[image_index] & (final_indices[image_index]==gt_index)).any()):
        return dict(box_weighted_numerator=0.0,dfl_weighted_numerator=0.0,
                    box_normalized_before_gain=0.0,dfl_normalized_before_gain=0.0,
                    box_actual_batch_scaled=0.0,dfl_actual_batch_scaled=0.0)
    kwargs=dict(bbox_inputs)
    # Restrict only the foreground mask/image; keep the ORIGINAL batch-global normalizer and anchors.
    for key in ('pred_dist','pred_bboxes','target_bboxes','target_scores'):
        kwargs[key]=kwargs[key][image_index:image_index+1]
    kwargs['fg_mask']=fg[image_index:image_index+1] & (final_indices[image_index:image_index+1]==gt_index)
    box,dfl=criterion.bbox_loss(**kwargs)  # Original BboxLoss, no new loss formula, NO TAL call.
    denominator=float(bbox_inputs['target_scores_sum'])
    return dict(box_weighted_numerator=float(box)*denominator,dfl_weighted_numerator=float(dfl)*denominator,
        box_normalized_before_gain=float(box),dfl_normalized_before_gain=float(dfl),
        box_actual_batch_scaled=float(box)*criterion.hyp.box*original_batch,
        dfl_actual_batch_scaled=float(dfl)*criterion.hyp.dfl*original_batch)


def group_summary(rows, minimum):
    n=len(rows)
    if n<minimum: return dict(n=n,insufficient=True)
    predicates={
        'no_legal_anchor':lambda r:r['legal_total']==0,
        'legal_but_no_positive':lambda r:r['legal_total']>0 and r['positive_count']==0,
        'best_iou_lt050':lambda r:r['best_all_iou']<.5,
        'best_iou_050_075':lambda r:.5<=r['best_all_iou']<.75,
        'best_iou_ge075':lambda r:r['best_all_iou']>=.75,
        'high_geometry_but_no_high_assigned':lambda r:r['best_all_iou']>=.75 and r['assigned_iou75_count']==0,
        'legal_high_geometry_but_no_high_assigned':lambda r:r['best_legal_iou'] is not None and r['best_legal_iou']>=.75 and r['assigned_iou75_count']==0,
        'best_global_owned_by_other':lambda r:r['best_owner_other'],
        'best_global_owned_by_overlapping_other':lambda r:r['best_owner_other'] and r['best_owner_gt_iou']>0,
        'best_global_owned_by_nearest_other':lambda r:r['best_owner_other'] and r['best_owner_is_nearest'],
        'best_global_lost_after_own_preconflict_claim':lambda r:r['best_owner_other'] and r['best_all_pre_conflict'],
        'best_legal_not_assigned':lambda r:r['best_legal_anchor'] is not None and not r['best_legal_assigned'],
    }
    result=dict(n=n,insufficient=False,events={k:dict(count=sum(fn(r) for r in rows),denominator=n,
        fraction=sum(fn(r) for r in rows)/n) for k,fn in predicates.items()})
    for field in ('area','legal_total','legal_P3','legal_P4','legal_P5','pre_conflict_positive_count',
                  'positive_count','positive_P3','positive_P4','positive_P5','W','mean_positive_weight','max_weight_fraction',
                  'assigned_iou_mean','assigned_iou_max','best_all_iou','best_legal_iou',
                  'box_actual_batch_scaled','dfl_actual_batch_scaled','conflict_claims_lost','conflict_claims_gained'):
        result[field]=describe([r[field] for r in rows])
    result['positive_count_bins']=dict(Counter('0' if r['positive_count']==0 else '1-4' if r['positive_count']<5
        else '5-9' if r['positive_count']<10 else '>=10' for r in rows))
    result['detection50']=dict(Counter(r['detection_status50'] for r in rows))
    result['detection75']=dict(Counter(r['detection_status75'] for r in rows))
    for threshold in (50,75):
        field=f'detected_source_level{threshold}'
        result[f'final_detection_source{threshold}']=dict(Counter(r[field] for r in rows if r.get(field)))
    result['high_geometry_owner_other']=dict(n=sum(r['best_all_iou']>=.75 for r in rows),
        count=sum(r['best_all_iou']>=.75 and r['best_owner_other'] for r in rows))
    return result


def area_quantiles(rows, field):
    edges=np.quantile([r['area'] for r in rows],[.25,.5,.75])
    for r in rows: r[field]='Q'+str(int(np.searchsorted(edges,r['area'],side='right'))+1)
    return edges.tolist()


def summarize_conflicts(rows,positives):
    return dict(GT=len(rows),GT_with_lost_claims=sum(r['conflict_claims_lost']>0 for r in rows),
        lost_GT_anchor_claims=sum(r['conflict_claims_lost'] for r in rows),
        GT_with_gained_claims=sum(r['conflict_claims_gained']>0 for r in rows),
        resolved_conflicting_anchors=sum(str(r['anchor_had_conflict']).lower()=='true' for r in positives),
        total_final_positive_anchors=len(positives),
        note='Lost claims count GT-anchor pairs; multi-way conflicts can have several losing claims. Conflicting anchors counted once by final owner. No severity cutoff.')


def make_summary(rows,minimum,topk):
    summary=dict(all=group_summary(rows,minimum),area={},classes={},global_area_quartiles={},crowding={},
                 small_AB={},small_AB_by_class={},small_AB_matched_strata={},detection_association={},
                 small_fixed_positive_count={},area_quantile_edges={})
    summary['area_quantile_edges']['global']=area_quantiles(rows,'global_area_quartile')
    for cls in sorted(set(r['class_id'] for r in rows)):
        rs=[r for r in rows if r['class_id']==cls]
        summary['classes'][str(cls)]=group_summary(rs,minimum)
        # Within-class size bins avoid interpreting comparisons between unrelated class/size distributions.
        if len(rs)>=minimum*4:
            edges=area_quantiles(rs,'class_area_quartile')
            summary['area_quantile_edges'][str(cls)]=edges
        else:
            for r in rs: r['class_area_quartile']='insufficient'
    for family,field,values in [('area','area_group',['small','medium','large']),
        ('global_area_quartiles','global_area_quartile',['Q1','Q2','Q3','Q4']),
        ('crowding','crowd_group',['none','IoU_(0,.1)','IoU_[.1,.5)','IoU_[.5,1]'])]:
        summary[family]={v:group_summary([r for r in rows if r[field]==v],minimum) for v in values}
    small=[r for r in rows if r['area_group']=='small']
    def compare(rs):
        a=[r for r in rs if r['best_all_iou']<.75]; b=[r for r in rs if r['best_all_iou']>=.75]
        if len(a)<minimum or len(b)<minimum:
            return dict(n=len(rs),A_n=len(a),B_n=len(b),insufficient=True)
        return dict(n=len(rs),A_n=len(a),B_n=len(b),insufficient=False,A=group_summary(a,minimum),B=group_summary(b,minimum))
    summary['small_AB']=compare(small)
    def quantity(rs):
        n=len(rs)
        return dict(n=n,legal_lt_topk=sum(r['legal_total']<topk for r in rs),
            legal_ge_topk_but_positive_lt_topk=sum(r['legal_total']>=topk and r['positive_count']<topk for r in rs),
            positive_equal_topk=sum(r['positive_count']==topk for r in rs),
            no_positive=sum(r['positive_count']==0 for r in rs),reference_topk=topk)
    summary['small_quantity_reference']={key:quantity(rs) for key,rs in
        [('all',small),('A',[r for r in small if r['best_all_iou']<.75]),('B',[r for r in small if r['best_all_iou']>=.75])]}
    for cls in sorted(set(r['class_id'] for r in small)):
        cr=[r for r in small if r['class_id']==cls]
        summary['small_AB_by_class'][str(cls)]=compare(cr)
        if len(cr)<minimum*4:
            summary['small_AB_matched_strata'][f'class{cls}:not_split']=dict(n=len(cr),insufficient=True)
            continue
        summary['area_quantile_edges']['small_class_'+str(cls)]=area_quantiles(cr,'small_class_area_quartile')
        for q in ('Q1','Q2','Q3','Q4'):
            qr=[r for r in cr if r['small_class_area_quartile']==q]
            summary['small_AB_matched_strata'][f'class{cls}:{q}:all_crowding']=compare(qr)
            if len(qr)<minimum: continue
            for crowd in ('none','IoU_(0,.1)','IoU_[.1,.5)','IoU_[.5,1]'):
                rs=[r for r in qr if r['crowd_group']==crowd]
                summary['small_AB_matched_strata'][f'class{cls}:{q}:{crowd}']=compare(rs)
    for npos in sorted(set(r['positive_count'] for r in small)):
        rs=[r for r in small if r['positive_count']==npos]
        summary['small_fixed_positive_count'][str(npos)]=compare(rs)
    summary['small_exact_topk_positive_count']=compare([r for r in small if r['positive_count']==topk])
    for threshold in (50,75):
        for state in ('no_qualified_geometric_candidate','qualified_candidate_but_missed','correctly_detected'):
            rs=[r for r in rows if r[f'detection_status{threshold}']==state]
            summary['detection_association'][f'IoU{threshold}:{state}']=group_summary(rs,minimum)
            if len(rs)>=minimum:
                for cls in sorted(set(r['class_id'] for r in rs)):
                    cr=[r for r in rs if r['class_id']==cls]
                    if len(cr)<minimum:
                        summary['detection_association'][f'IoU{threshold}:{state}:class{cls}']=dict(n=len(cr),insufficient=True)
                        continue
                    for q in sorted(set(r['class_area_quartile'] for r in cr)):
                        summary['detection_association'][f'IoU{threshold}:{state}:class{cls}:{q}']=group_summary(
                            [r for r in cr if r['class_area_quartile']==q],minimum)
    return summary


def run(args):
    out=Path(args.output).resolve(); out.mkdir(parents=True,exist_ok=False)
    manifest_path=Path(args.samples).resolve(); manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    assert manifest['split']=='train' and manifest['batch']==args.batch==8 and manifest['imgsz']==640
    assert len(manifest['images'])==256 and not manifest['augment'] and not manifest['shuffle']
    assert Path(manifest['data']).resolve()==Path(args.data).resolve()
    write_json(out/'samples.json',manifest)
    init_seeds(42,deterministic=True); torch.set_num_threads(1)
    device=torch.device('cpu' if args.device=='cpu' else f'cuda:{args.device}')
    data=check_det_dataset(args.data,autodownload=False)
    ds=YOLODataset(img_path=data['train'],data=data,imgsz=640,batch_size=8,hyp=get_cfg(),augment=False,
                   rect=False,cache=False,stride=32,pad=0.0,task='detect',prefix='GT audit train only: ')
    lookup={str(Path(f).resolve()).casefold():i for i,f in enumerate(ds.im_files)}
    indices=[]
    for entry in manifest['images']:
        assert file_sha(entry['path'])==entry['sha256'], 'Fixed sample image changed'
        indices.append(lookup[str(Path(entry['path']).resolve()).casefold()])
    loader=DataLoader(Subset(ds,indices),batch_size=8,shuffle=False,num_workers=0,collate_fn=ds.collate_fn)
    weight=Path(args.weights).resolve(); checksum=file_sha(weight)
    model,ckpt=load_checkpoint(str(weight),device=device,fuse=False); model.float().eval()
    canonical=YAML.load(ROOT/args.model_config)
    assert all(model.yaml[k]==canonical[k] for k in ('backbone','head','scales'))
    assert model.yaml.get('p3_reg_width')==canonical.get('p3_reg_width')
    assert type(model.model[-1]) is Detect and not model.model[-1].end2end
    assert getattr(model,'uapc',None) is None and getattr(model,'unit_module',None) is None
    assert not any(isinstance(v,dict) and v.get('enabled',False) for v in model.yaml.values())
    model.args=get_cfg(overrides={k:v for k,v in ckpt['train_args'].items() if k in vars(get_cfg())})
    criterion=model.init_criterion()
    assert type(criterion) is v8DetectionLoss and criterion.cls_loss_type=='bce'
    assert not criterion.fps_enabled and not criterion.high_iou_enabled and not criterion.cdpa_enabled
    assert not any(m.training for m in model.modules() if isinstance(m,torch.nn.modules.batchnorm._BatchNorm))
    before=state_sha(model); flags={n:m.training for n,m in model.named_modules()}
    v=DetectionValidator(args=dict(data=args.data,split='train',imgsz=640,batch=8,rect=False,conf=.001,
        iou=.7,max_det=300,half=False,plots=False,workers=0),save_dir=out/'postprocess')
    v.device=device; v.data=data; v.training=False; v.init_metrics(model)
    capture=OriginalCapture(criterion)
    methods={name:inspect.getsource(original) for name,(_,_,original) in capture.originals.items()}
    write_json(out/'tal_source.json',dict(methods=methods,forward=inspect.getsource(type(criterion.assigner)._forward)))
    rows=[]; positives=[]; batches=[]
    try:
        with torch.no_grad(), torch.autocast(device_type=device.type,enabled=False):
            for bi,batch in enumerate(loader):
                if args.limit_batches and bi>=args.limit_batches: break
                expected=[r['path'] for r in manifest['images'][bi*8:(bi+1)*8]]
                assert list(batch['im_file'])==expected
                batch=v.preprocess(batch); assert list(batch['img'].shape)==[8,3,640,640]
                capture.reset()
                decoded,raw=model(batch['img'])
                assert isinstance(raw,dict) and {'boxes','scores','feats'}.issubset(raw)
                assert raw['boxes'].dtype==raw['scores'].dtype==torch.float32
                losses,items=criterion(raw,batch)
                c=capture.data
                assert capture.calls['TAL_forward']==1 and all(capture.calls[k]==1 for k in capture.METHODS)
                assert capture.calls['bbox_forward']==1
                pd_scores,pd_boxes,anchors,gt_labels,gt_boxes,valid=c['inputs']
                _,target_boxes,target_scores,fg,owners=c['outputs']; fg=fg.bool()
                torch.testing.assert_close(c['final_pairs'].sum(1),fg.long(),rtol=0,atol=0)
                predictions=v.postprocess(decoded.clone())
                level_lengths=[f.shape[-2]*f.shape[-1] for f in raw['feats']]
                assert len(level_lengths) in (2,3)
                level_ids=np.repeat(np.arange(len(level_lengths)),level_lengths)
                # Keep the historical P5 CSV columns as zero counts for a genuinely absent scale.
                cuts=np.cumsum([0]+level_lengths+[0]*(3-len(level_lengths)))
                from ultralytics.utils.nms import non_max_suppression
                indexed,kept=non_max_suppression(decoded.clone(),.001,.7,multi_label=True,
                    max_det=300,return_idxs=True)
                for si,prediction in enumerate(predictions):
                    torch.testing.assert_close(indexed[si][:,:4],prediction['bboxes'],rtol=0,atol=0)
                    torch.testing.assert_close(indexed[si][:,4],prediction['conf'],rtol=0,atol=0)
                    torch.testing.assert_close(indexed[si][:,5],prediction['cls'],rtol=0,atol=0)
                batch_rows=[]
                for si,path in enumerate(batch['im_file']):
                    valid_ids=valid[si,:,0].bool().nonzero().flatten(); n=len(valid_ids)
                    assert valid_ids.tolist()==list(range(n)), 'Unexpected GT padding/order'
                    gt=gt_boxes[si,:n]; classes=gt_labels[si,:n,0].long()
                    xyxy=xywh2xyxy(batch['bboxes'][batch['batch_idx']==si])*640
                    torch.testing.assert_close(gt,xyxy,rtol=1e-6,atol=1e-4)
                    assert torch.equal(classes,batch['cls'][batch['batch_idx']==si].flatten().long())
                    overlap=box_iou(gt,pd_boxes[si]); crowd=box_iou(gt,gt)
                    if n: crowd.fill_diagonal_(0)
                    centers=(gt[:,:2]+gt[:,2:])/2
                    distances=torch.cdist(centers,centers)
                    if n: distances.fill_diagonal_(float('inf'))
                    matched=matched_gt_indices(v,predictions[si],gt,classes)
                    operating={k:val[predictions[si]['conf']>=.25] for k,val in predictions[si].items()}
                    matched025=matched_gt_indices(v,operating,gt,classes)
                    for gi in range(n):
                        legal=c['legal'][si,gi].bool() & valid[si,gi,0].bool()
                        assigned=fg[si] & (owners[si]==gi)
                        assert torch.equal(assigned,c['final_pairs'][si,gi])
                        pos=assigned.nonzero().flatten(); count=len(pos)
                        w=target_scores[si,pos].sum(-1)
                        W=float(w.double().sum())
                        ordinary=overlap[gi]
                        best=int(ordinary.argmax()); best_iou=float(ordinary[best])
                        legal_best=int(ordinary.masked_fill(~legal,-1).argmax()) if legal.any() else None
                        owner=int(owners[si,best]) if fg[si,best] else None
                        best_other=owner is not None and owner!=gi
                        side=gt[gi,2:]-gt[gi,:2]; area=float(side.prod()); crowded=float(crowd[gi].max()) if n>1 else 0.0
                        pre=c['pre_conflict'][si,gi].bool()
                        conflicts=c['pre_conflict'][si].sum(0)>1
                        loss=per_gt_loss(criterion,c['bbox_inputs'],si,gi,owners,fg,8)
                        row=dict(batch=bi,image_path=path,gt_index=gi,class_id=int(classes[gi]),class_name=data['names'][int(classes[gi])],
                            xyxy=gt[gi].cpu().tolist(),width=float(side[0]),height=float(side[1]),area=area,
                            area_group='small' if area<1024 else 'medium' if area<9216 else 'large',
                            max_other_gt_iou=crowded,crowd_group='none' if crowded==0 else 'IoU_(0,.1)' if crowded<.1 else 'IoU_[.1,.5)' if crowded<.5 else 'IoU_[.5,1]',
                            legal_total=int(legal.sum()),legal_P3=int(legal[cuts[0]:cuts[1]].sum()),
                            legal_P4=int(legal[cuts[1]:cuts[2]].sum()),legal_P5=int(legal[cuts[2]:cuts[3]].sum()),
                            positive_count=count,positive_P3=int(assigned[cuts[0]:cuts[1]].sum()),
                            positive_P4=int(assigned[cuts[1]:cuts[2]].sum()),positive_P5=int(assigned[cuts[2]:cuts[3]].sum()),
                            pre_conflict_positive_count=int(pre.sum()),conflict_claims_lost=int((pre & ~assigned & conflicts).sum()),
                            conflict_claims_gained=int((assigned & ~pre & conflicts).sum()),
                            W=W,mean_positive_weight=W/count if count else None,
                            max_weight_fraction=float(w.max())/W if W>0 else None,
                            assigned_iou_mean=float(ordinary[pos].mean()) if count else None,
                            assigned_iou_max=float(ordinary[pos].max()) if count else None,
                            assigned_iou75_count=int((ordinary[pos]>=.75).sum()),
                            best_all_iou=best_iou,best_legal_iou=float(ordinary[legal_best]) if legal_best is not None else None,
                            best_all_anchor=best,best_all_level='P'+str(level_ids[best]+3),
                            best_all_trueclass_score=float(pd_scores[si,best,int(classes[gi])]),
                            best_all_legal=bool(legal[best]),best_all_pre_conflict=bool(pre[best]),
                            best_all_in_topk=bool(c['topk'][si,gi,best]),best_all_assigned=bool(assigned[best]),
                            best_all_tie_count=int((ordinary==ordinary[best]).sum()),
                            any_best_all_tie_assigned=bool(((ordinary==ordinary[best]) & assigned).any()),
                            best_owner_gt_index=owner,best_owner_other=best_other,
                            best_owner_gt_iou=float(crowd[gi,owner]) if best_other else None,
                            best_owner_center_distance=float(distances[gi,owner]) if best_other else None,
                            best_owner_is_nearest=bool(owner==int(distances[gi].argmin())) if best_other else False,
                            best_legal_anchor=legal_best,best_legal_assigned=bool(assigned[legal_best]) if legal_best is not None else None,
                            batch_target_scores_sum_raw=float(target_scores.sum()),batch_loss_denominator=float(c['bbox_inputs']['target_scores_sum']),**loss)
                        for label,threshold in ((50,.5),(75,.75)):
                            good=ordinary>=threshold
                            for level in range(3): row[f'all_iou{label}_P{level+3}_count']=int(good[cuts[level]:cuts[level+1]].sum())
                            row[f'all_iou{label}_total_count']=int(good.sum())
                            row[f'legal_iou{label}_count']=int((good&legal).sum())
                            detected=gi in matched[label]
                            if detected: assert best_iou>=threshold-1e-5
                            row[f'detection_status{label}']='correctly_detected' if detected else 'no_qualified_geometric_candidate' if best_iou<threshold else 'qualified_candidate_but_missed'
                            row[f'matched_prediction{label}']=matched[label].get(gi)
                            pi=matched[label].get(gi)
                            row[f'detected_source_level{label}']=('P'+str(level_ids[int(kept[si][pi])]+3)
                                if pi is not None else None)
                            row[f'detected_conf025_iou{label}']=gi in matched025[label]
                        rows.append(row); batch_rows.append(row)
                        for anchor,weight_,iou_ in zip(pos.cpu().tolist(),w.cpu().tolist(),ordinary[pos].cpu().tolist()):
                            positives.append(dict(batch=bi,image_path=path,gt_index=gi,anchor=anchor,level='P'+str(level_ids[anchor]+3),
                                weight=weight_,ordinary_iou=iou_,tal_clamped_ciou=float(c['tal_quality'][si,gi,anchor]),
                                alignment=float(c['alignment'][si,gi,anchor]),trueclass_score=float(pd_scores[si,anchor,int(classes[gi])]),
                                was_pre_conflict=bool(pre[anchor]),anchor_had_conflict=bool(conflicts[anchor])))
                actual_box=sum(r['box_actual_batch_scaled'] for r in batch_rows)
                actual_dfl=sum(r['dfl_actual_batch_scaled'] for r in batch_rows)
                raw_W=sum(r['W'] for r in batch_rows)
                torch.testing.assert_close(torch.tensor([actual_box,actual_dfl],device=device),losses[[0,2]],rtol=2e-5,atol=2e-5)
                assert np.isclose(raw_W,float(target_scores.double().sum()),rtol=1e-9,atol=1e-12)
                assert sum(r['positive_count'] for r in batch_rows)==int(fg.sum())
                assert capture.calls['TAL_forward']==1, 'Per-GT diagnostic must never re-run TAL'
                batches.append(dict(batch=bi,paths=expected,TAL_calls=1,internal_calls={k:capture.calls[k] for k in capture.METHODS},
                    bbox_forward_calls_including_diagnostic=capture.calls['bbox_forward'],original_loss=losses.cpu().tolist(),
                    sum_GT_box=actual_box,sum_GT_DFL=actual_dfl,box_sum_abs_error=abs(actual_box-float(losses[0])),
                    dfl_sum_abs_error=abs(actual_dfl-float(losses[2])),sum_W=raw_W,fg_count=int(fg.sum())))
                print(f'{weight.parent.parent.name}: batch {bi+1}/32; GT={len(batch_rows)}, loss closure passed',flush=True)
    finally: capture.close()
    assert before==state_sha(model) and file_sha(weight)==checksum
    assert flags=={n:m.training for n,m in model.named_modules()}
    assert all(p.grad is None for p in model.parameters())
    summary=make_summary(rows,args.min_stratum,criterion.assigner.topk)
    summary['conflict_summary']=summarize_conflicts(rows,positives)
    summary['metadata']=dict(weights=str(weight),checkpoint_sha256=checksum,manifest=str(manifest_path),manifest_sha256=file_sha(manifest_path),
        images=sum(len(b['paths']) for b in batches),images_with_GT=len({r['image_path'] for r in rows}),
        GT=len(rows),batches=len(batches),batch=8,imgsz=640,FP32=True,
        model_config=args.model_config,prediction_levels=len(model.model[-1].stride),
        state_unchanged=True,checkpoint_unchanged=True,no_optimizer=True,test_read=False,
        topk=criterion.assigner.topk,topk2=criterion.assigner.topk2,alpha=criterion.assigner.alpha,beta=criterion.assigner.beta,
        stride=criterion.assigner.stride,eps=criterion.assigner.eps,min_stratum=args.min_stratum,
        matching='Original DetectionValidator.match_predictions IoU-descending unique detection then unique GT; recovered GT pairs cross-checked for all 10 thresholds; normal NMS conf.001/iou.7/max_det300, secondary conf.25',
        legal_rule='Captured actual select_candidates_in_gts: width/height<stride[0] independently replaced by stride_val; strict minimum center-to-expanded-boundary distance > eps.',
        quality='TAL uses clamp(CIoU, min=0), alignment=class_score**alpha * quality**beta; ordinary IoU used separately in diagnostic.',
        conflict='Captured original pre-conflict mask. Multi-claimed anchors resolved by max clamped CIoU across GT; possible topk2 filtering follows actual instance setting. No replacement/replay TAL.',
        ties='best ordinary-IoU anchor uses first argmax; tie count and any-tied-best-assigned also recorded.',
        losses='Per-GT contributions call original BboxLoss with restricted foreground and original batch-global denominator; then original box/dfl gains and B=8. No new loss and no second TAL.',
        caveat='W is TAL soft-target mass, not full classification BCE, loss gradient, or causal supervision effect. BCE includes background and other class channels.',
        causal_limit='Current prediction quality affects both TAL weights and final detections; lower failure weights do not establish that low weight caused failure. Frozen checkpoint snapshot only.')
    write_json(out/'summary.json',summary); write_json(out/'batch_checks.json',batches)
    save_csv(out/'GT_supervision.csv',rows); save_csv(out/'positive_weights.csv',positives)
    with (out/'GT_supervision.jsonl').open('w',encoding='utf-8') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    write_report(out,summary)


def write_report(out,s):
    # Flat companion for inspecting A/B comparisons without conflating class/area/crowding strata.
    comparison_rows=[]
    families={'global_small':{'all':s['small_AB']},'class_small':s['small_AB_by_class'],
              'matched_class_area_crowd':s['small_AB_matched_strata'],
              'fixed_positive_count':s['small_fixed_positive_count']}
    for family,groups in families.items():
        for label,g in groups.items():
            row=dict(family=family,stratum=label,n=g['n'],A_n=g.get('A_n'),B_n=g.get('B_n'),
                     insufficient=g['insufficient'])
            if not g['insufficient']:
                for ab in ('A','B'):
                    for metric in ('area','legal_total','positive_count','W','mean_positive_weight','max_weight_fraction',
                                   'box_actual_batch_scaled','dfl_actual_batch_scaled'):
                        for value in ('n','mean','q25','median','q75'):
                            row[f'{ab}_{metric}_{value}']=g[ab][metric][value]
            comparison_rows.append(row)
    save_csv(out/'small_AB_strata.csv',comparison_rows)
    def f(value): return '缺失' if value is None else f'{value:.5g}'
    lines=['# 逐GT监督分配与定位质量诊断','',f"{s['metadata']['images']}张固定train图，{s['metadata']['GT']}个GT；原TAL topk={s['metadata']['topk']}，topk2={s['metadata']['topk2']}。",'',
        '## 尺度分组：分母为该组全部GT','',
        '| 面积组 | GT数 | 无合法anchor | 合法但无正样本 | best IoU<.50 | [.50,.75) | ≥.75 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for key,g in s['area'].items():
        if g['insufficient']: lines.append(f"| {key} | {g['n']} | 样本不足 | — | — | — | — |"); continue
        cells=[]
        for ev in ('no_legal_anchor','legal_but_no_positive','best_iou_lt050','best_iou_050_075','best_iou_ge075'):
            e=g['events'][ev]; cells.append(f"{e['count']}/{e['denominator']} ({e['fraction']:.2%})")
        lines.append('| '+key+f" | {g['n']} | "+' | '.join(cells)+' |')
    lines+=['','## 小目标A/B：A best IoU<.75，B best IoU≥.75','',
        '| 组 | GT数 | 正样本数中位数 | W中位数 | 平均权重中位数 | 最大权重/W中位数 |',
        '|---|---:|---:|---:|---:|---:|']
    ab=s['small_AB']
    if ab.get('insufficient'): lines.append(f"A={ab['A_n']}，B={ab['B_n']}，不足阈值，仅报告数量。")
    else:
        for label in ('A','B'):
            g=ab[label]; lines.append(f"| {label} | {g['n']} | "+' | '.join(f(g[x]['median']) for x in ('positive_count','W','mean_positive_weight','max_weight_fraction'))+' |')
    fixed=s['small_exact_topk_positive_count']
    lines+=['','同为topk个正样本的小目标（仅数量条件，不定义为“正常/最优监督”）：','',
        '| 组 | GT数 | W中位数 | 平均权重中位数 | 最大权重/W中位数 | 加权box贡献中位数 | 加权DFL贡献中位数 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    if fixed['insufficient']: lines.append(f"A={fixed['A_n']}，B={fixed['B_n']}，只展示数量。")
    else:
        for label in ('A','B'):
            g=fixed[label]; lines.append(f"| {label} | {g['n']} | "+' | '.join(f(g[x]['median']) for x in
                ('W','mean_positive_weight','max_weight_fraction','box_actual_batch_scaled','dfl_actual_batch_scaled'))+' |')
    lines+=['','最大权重/W本身随正样本数变化，不直接把不同正样本数下的占比差异称为异常集中。贡献的batch分母可能不同，也不把跨batch贡献比较解释为梯度大小。',
        '', '## 与正常检测结果关联（conf=.001，原标准一对一匹配）','',
        '| IoU | 缺少合格几何候选 | 有合格候选但漏检 | 正确检出 |','|---|---:|---:|---:|']
    for threshold in (50,75):
        counts=[s['detection_association'][f'IoU{threshold}:{key}']['n'] for key in
                ('no_qualified_geometric_candidate','qualified_candidate_but_missed','correctly_detected')]
        lines.append(f"| {threshold/100:.2f} | "+' | '.join(map(str,counts))+' |')
    lines+=['','全局A/B不是因果比较。summary.json另有按类别、类内面积四分位、拥挤程度联合分层；A/B任一不足min_stratum则只给数量。另报告固定正样本数和n_pos=topk时的A/B，避免把数量不足与低平均质量混为一谈。',
        '', '## 分配与权重解释','',
        '合法候选由实际TAL方法捕获，不等同于最终归属。最终GT关系只由fg_mask及图内target_gt_idx建立。小于8像素的宽/高在合法筛选时各自扩到16，GT坐标/面积本身不变。',
        'TAL质量是非负截断CIoU；本报告的几何覆盖与定位均为普通IoU。topk依对齐指标而非普通IoU排序；多GT冲突按原实现最大截断CIoU处理，未替换其forward。',
        '最佳候选未选不等于没有优质监督：另统计是否有其他IoU≥.75的候选最终归属该GT、最佳合法候选归属及最佳候选被其他/重叠/最近GT拥有的比例。',
        'W是最终正样本soft-target权重总和，不是完整分类BCE、损失梯度或有效学习次数。W/正样本数在无正样本时缺失；max(weight)/W在W=0时缺失，均不强填0。',
        '', '## 损失贡献及检测关联','',
        '原BboxLoss仅限制GT前景掩码并沿用原batch全局分母，数值乘原损失系数和batch8；batch_checks.json核验逐GT加和恢复原box/DFL损失。weighted_numerator由原归一化返回值乘分母恢复，保留FP32舍入误差。该过程不会重跑TAL。加权损失贡献不称为梯度贡献。',
        '分类BCE还包含背景和其他类别通道，未用W冒充该GT完整分类损失。',
        '检测状态使用原NMS和原验证器标准一对一匹配，IoU.50/.75分别记录；高几何候选可能因类别分数、NMS/截断或一对一竞争而未成为检出，不能直接归咎于TAL。',
        '', '## 因果边界和状态检查','',s['metadata']['causal_limit'],
        '参数、BN buffers、模型模式与checkpoint文件哈希前后一致。未创建优化器、未更新EMA、未读取test。原始值、缺失值、每batch一次TAL计数及损失闭合误差均已保留。']
    lines+=['','## 最佳候选归属与实际冲突','']
    for key in ('best_global_owned_by_other','best_global_owned_by_overlapping_other',
                'best_global_owned_by_nearest_other','best_global_lost_after_own_preconflict_claim'):
        e=s['all']['events'][key]; lines.append(f"- {key}: {e['count']}/{e['denominator']} ({e['fraction']:.3%})")
    if 'conflict_summary' in s:
        c=s['conflict_summary']; lines.append(f"\n存在任意认领损失的GT：{c['GT_with_lost_claims']}/{c['GT']}；"
            f"发生多GT认领并消解的anchor：{c['resolved_conflicting_anchors']}/{c['total_final_positive_anchors']}个最终正样本。分母及含义不同，不混为一个比例。")
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',required=True); p.add_argument('--data',required=True); p.add_argument('--samples',required=True)
    p.add_argument('--model-config',default='yolo11n-uddca-srcf-p5p4-only.yaml',
        help='Explicit expected graph; P3/P4 variants use their own YAML. No graph check is skipped.')
    p.add_argument('--device',default='0'); p.add_argument('--batch',type=int,default=8)
    p.add_argument('--output',required=True); p.add_argument('--min-stratum',type=int,default=20)
    p.add_argument('--limit-batches',type=int,default=0,help='smoke only; 0 runs all 32 fixed batches')
    run(p.parse_args())
