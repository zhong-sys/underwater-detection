"""Read-only PDC-LR path/photometry/BN audit and val-only bypass probe. Never train or read test images."""
from __future__ import annotations

import argparse
import csv
import inspect
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from run_pdc_lr import (ROOT, DetectionValidator, check_model, init_seeds, load_checkpoint,
    state_hash, tensor_stats, torch, write_json)
import cv2
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.autobackend import AutoBackend
from diagnose_uddca_srcf_gradients import file_sha


def native_args(saved):
    return get_cfg(overrides={k:v for k,v in saved.items() if k in vars(get_cfg())})


def metric_report(validator):
    b=validator.metrics.box
    return dict(P=float(b.mp),R=float(b.mr),mAP50=float(b.map50),mAP50_95=float(b.map),
        AP75=float(b.map75),AP90=float(b.all_ap[:,8].mean()),
        per_class=[dict(id=int(c),name=validator.names[int(c)],AP50=float(b.all_ap[i,0]),
            AP50_95=float(b.all_ap[i].mean()),AP75=float(b.all_ap[i,5]),AP90=float(b.all_ap[i,8]))
            for i,c in enumerate(b.ap_class_index)])


def trainer_stub(model,data,device,amp):
    return SimpleNamespace(device=device,data=data,amp=amp,ema=SimpleNamespace(ema=model),model=model,
        args=SimpleNamespace(compile=False),loss_items=torch.zeros(3,device=device),
        stopper=SimpleNamespace(possible_stop=False),epoch=237,epochs=300,world_size=1,
        label_loss_items=lambda values,prefix:dict(zip([prefix+'/'+x for x in ('box','cls','dfl')],values)))


def protocol(data,device,batch,half=False):
    return dict(data=data,task='detect',mode='val',split='val',imgsz=640,batch=batch,device=device,
        half=half,rect=True,conf=.001,iou=.7,max_det=300,augment=False,plots=False,workers=0,seed=42,
        save_json=False,save_txt=False,verbose=False)


class Trace:
    def __init__(self,model):
        self.active=False;self.values={k:[] for k in ('input','output','first_layer')}
        self.handles=[model.pdc_lr.register_forward_pre_hook(self.pre),
            model.pdc_lr.register_forward_hook(self.post),model.model[0].register_forward_pre_hook(self.first)]
    def pre(self,m,a):
        if self.active:self.values['input'].append(a[0].detach().cpu().float().clone())
    def post(self,m,a,o):
        if self.active:self.values['output'].append(o.detach().cpu().float().clone())
    def first(self,m,a):
        if self.active:self.values['first_layer'].append(a[0].detach().cpu().float().clone())
    def begin(self,v):self.active=True
    def end(self,v):self.active=False
    def close(self):
        for h in self.handles:h.remove()


@torch.no_grad()
def trace_paths(model,ckpt,data,device,loader,args,out):
    results={}; tensors={}
    for label in ('training_val_fp32','standalone_val_fp32','standalone_test_entry_fp32','training_val_fp16'):
        current=deepcopy(model)
        current.args=native_args(ckpt['train_args']);current.criterion=None
        trace=Trace(current)
        options=protocol(args.data,args.device,args.batch)
        # Explicitly supply the SAME VAL loader to the test-entry tracer; no test image is opened.
        if label=='standalone_test_entry_fp32':options['split']='test'
        v=DetectionValidator(dataloader=loader,args=options,save_dir=out/label)
        v.add_callback('on_val_batch_start',trace.begin);v.add_callback('on_val_batch_end',trace.end)
        training=label.startswith('training_')
        if training:
            v(trainer=trainer_stub(current,data,device,label.endswith('fp16')))
        else:
            # Real standalone __call__ branch, with fusion disabled solely for exact controlled path comparison.
            backend_constructor=AutoBackend
            def unfused_backend(*a,**kw):
                kw['fuse']=False
                return backend_constructor(*a,**kw)
            with patch('ultralytics.engine.validator.AutoBackend',unfused_backend):v(model=current)
        trace.close()
        assert all(len(items)==1 for items in trace.values.values()),(label,{k:len(v) for k,v in trace.values.items()})
        assert torch.equal(trace.values['output'][0],trace.values['first_layer'][0])
        assert state_hash(current.pdc_lr)==state_hash(model.pdc_lr) or label.endswith('fp16')
        tensors[label]={k:items[0] for k,items in trace.values.items()}
        results[label]=dict(frontend_calls=1,first_layer_calls=1,
            tensors={k:tensor_stats(items[0]) for k,items in trace.values.items()},
            frontend_output_equals_detector_input=True,
            frontend_state_exact=state_hash(current.pdc_lr)==state_hash(model.pdc_lr),
            split_used='same fixed val images, including standalone test-entry tracer')
    reference=tensors['training_val_fp32']
    for label in ('standalone_val_fp32','standalone_test_entry_fp32'):
        results[label]['max_abs_diff_vs_training_val_fp32']={k:float((t-reference[k]).abs().max())
            for k,t in tensors[label].items()}
        assert all(torch.equal(t,reference[k]) for k,t in tensors[label].items())
    results['training_val_fp16']['max_abs_diff_vs_fp32']={k:float((t-reference[k]).abs().max())
        for k,t in tensors['training_val_fp16'].items()}
    results['training_val_fp16']['note']='Actual AMP training validation is FP16, standalone test FP32; dtype conversion is expected, not missing weights'
    write_json(out/'trace.json',results)
    write_json(out/'source_paths.json',dict(
        validator=inspect.getsource(DetectionValidator.__call__.__wrapped__) if hasattr(DetectionValidator.__call__,'__wrapped__') else inspect.getsource(DetectionValidator.__call__),
        preprocess=inspect.getsource(DetectionValidator.preprocess),
        enhance=inspect.getsource(type(model).enhance),predict_once=inspect.getsource(type(model)._predict_once),
        pdc=inspect.getsource(type(model.pdc_lr).forward)))
    return results


def map_stats(x):
    x=x.detach().float();flat=x.flatten()
    q=torch.quantile(flat,torch.tensor([.05,.5,.95],device=x.device)).cpu().tolist()
    return dict(mean=float(x.mean()),std=float(x.std(unbiased=False)),min=float(x.min()),max=float(x.max()),
        p5=q[0],p50=q[1],p95=q[2],channel_mean=x.mean((-2,-1)).cpu().tolist())


def applied_stats(x):
    return dict(mean=float(x.mean()),std=float(x.std(unbiased=False)),min=float(x.min()),max=float(x.max()),
        channel_mean=x.mean((-2,-1)).cpu().tolist())


@torch.no_grad()
def statistics(model,loaders,manifests,out,device):
    pdc=model.pdc_lr.eval();bn_probe=deepcopy(pdc).train()
    for m in bn_probe.modules():
        if isinstance(m,torch.nn.BatchNorm2d):m.track_running_stats=False
    probe_hash=state_hash(bn_probe)
    rows=[]; summary={};bn_rows=[]
    for split,loader in loaders.items():
        for bi,batch in enumerate(loader):
            x=batch['img'].to(device).float()/255
            seen={};bn_inputs={}
            hooks=[pdc.gain_head.register_forward_hook(lambda m,a,o:seen.__setitem__('gain_logits',o)),
                pdc.bias_head.register_forward_hook(lambda m,a,o:seen.__setitem__('bias_logits',o))]
            for name,bn in pdc.encoder.named_children():
                if isinstance(bn,torch.nn.BatchNorm2d):
                    hooks.append(bn.register_forward_pre_hook(lambda m,a,n=name:bn_inputs.__setitem__(n,a[0])))
            y=pdc(x)
            for h in hooks:h.remove()
            dg_low=.3*seen['gain_logits'].tanh();bias_low=.1*seen['bias_logits'].tanh()
            gain=1+F.interpolate(dg_low,size=x.shape[-2:],mode='bilinear',align_corners=False)
            bias=F.interpolate(bias_low,size=x.shape[-2:],mode='bilinear',align_corners=False)
            torch.testing.assert_close(y,x*gain+bias,rtol=0,atol=0)
            train_bn_y=bn_probe(x)
            for name,activations in bn_inputs.items():
                bn=pdc.encoder[int(name)]
                mu=activations.mean((0,2,3));var=activations.var((0,2,3),unbiased=False)
                bn_rows.append(dict(split=split,batch=bi,layer=name,
                    mean_shift_in_running_std=((mu-bn.running_mean)/(bn.running_var+bn.eps).sqrt()).cpu().tolist(),
                    batch_running_std_ratio=((var+bn.eps)/(bn.running_var+bn.eps)).sqrt().cpu().tolist()))
            for i,path in enumerate(batch['im_file']):
                original=x[i];processed=y[i];change=processed-original;bn_change=train_bn_y[i]-processed
                low=processed<0;high=processed>1;outside=low|high
                row=dict(split=split,batch=bi,path=path,
                    input=applied_stats(original),output=applied_stats(processed),
                    delta_gain_low64=map_stats(dg_low[i]),bias_low64=map_stats(bias_low[i]),
                    applied_gain640=applied_stats(gain[i]),applied_bias640=applied_stats(bias[i]),
                    below_zero_values=int(low.sum()),above_one_values=int(high.sum()),value_count=processed.numel(),
                    outside_any_channel_pixels=int(outside.any(0).sum()),pixel_count=processed.shape[-2]*processed.shape[-1],
                    correction_rms=float(change.square().mean().sqrt()),
                    correction_rms_over_input_rms=float(change.square().mean().sqrt()/original.square().mean().sqrt().clamp_min(1e-12)),
                    correction_mean_abs=float(change.abs().mean()),
                    bn_mode_output_mean_abs=float(bn_change.abs().mean()),bn_mode_output_max_abs=float(bn_change.abs().max()),
                    bn_mode_output_rms=float(bn_change.square().mean().sqrt()),
                    bn_batchstats_outside_values=int(((train_bn_y[i]<0)|(train_bn_y[i]>1)).sum()))
                rows.append(row)
                if bi==0 and i<2:
                    display=torch.cat((original,processed),dim=2).clamp(0,1)
                    image=(display.cpu().permute(1,2,0).numpy()[...,::-1]*255).round().astype(np.uint8)
                    cv2.imwrite(str(out/f'{split}_{i:02d}_{Path(path).stem}_original_pdc.png'),image)
        selected=[r for r in rows if r['split']==split]
        values=sum(r['value_count'] for r in selected);pixels=sum(r['pixel_count'] for r in selected)
        summary[split]=dict(images=len(selected),scalar_values=values,
            below_zero_fraction=sum(r['below_zero_values'] for r in selected)/values,
            above_one_fraction=sum(r['above_one_values'] for r in selected)/values,
            outside_fraction=sum(r['below_zero_values']+r['above_one_values'] for r in selected)/values,
            any_channel_outside_pixel_fraction=sum(r['outside_any_channel_pixels'] for r in selected)/pixels,
            bn_batchstats_outside_fraction=sum(r['bn_batchstats_outside_values'] for r in selected)/values)
        for field in ('correction_rms','correction_rms_over_input_rms','correction_mean_abs',
                      'bn_mode_output_mean_abs','bn_mode_output_max_abs','bn_mode_output_rms'):
            a=np.array([r[field] for r in selected]);q=np.percentile(a,[5,50,95])
            summary[split][field]=dict(mean=float(a.mean()),p5=float(q[0]),median=float(q[1]),p95=float(q[2]),max=float(a.max()))
        for field in ('delta_gain_low64','bias_low64','applied_gain640','applied_bias640'):
            summary[split][field]=dict(mean=float(np.mean([r[field]['mean'] for r in selected])),
                min=float(min(r[field]['min'] for r in selected)),max=float(max(r[field]['max'] for r in selected)),
                channel_mean=np.mean([r[field]['channel_mean'] for r in selected],axis=0).tolist())
    assert state_hash(bn_probe)==probe_hash,'Batch-stat probe must NOT change BN buffers or parameters'
    write_json(out/'photometry_summary.json',summary);write_json(out/'bn_batch_moments.json',bn_rows)
    write_json(out/'bn_running_state.json',{name:dict(eps=m.eps,momentum=m.momentum,
        running_mean=m.running_mean.cpu().tolist(),running_var=m.running_var.cpu().tolist(),
        affine_weight=m.weight.cpu().tolist(),affine_bias=m.bias.cpu().tolist(),
        num_batches_tracked=int(m.num_batches_tracked)) for name,m in pdc.named_modules() if isinstance(m,torch.nn.BatchNorm2d)})
    with (out/'per_image.jsonl').open('w',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    return summary


def full_val(model,ckpt,data,device,args,out):
    result={}
    # Reproduce checkpoint's training-time validation (EMA already stored in stripped best.pt).
    training_copy=deepcopy(model);training_copy.args=native_args(ckpt['train_args']);training_copy.criterion=None
    v=DetectionValidator(args=protocol(args.data,args.device,32,True),save_dir=out/'val_training_protocol')
    v.data=data;v.stride=32
    v.dataloader=v.get_dataloader(data['val'],32)
    v(trainer=trainer_stub(training_copy,data,device,True))
    result['training_protocol_fp16_batch32']=metric_report(v)
    for label,bypass in (('normal',False),('bypass',True)):
        current=deepcopy(model)
        h=current.pdc_lr.register_forward_hook(lambda m,a,o:a[0]) if bypass else None
        v=DetectionValidator(args=protocol(args.data,args.device,16),save_dir=out/('val_'+label))
        v(model=current)
        if h is not None:h.remove()
        result[label]=metric_report(v)
        write_json(out/'val_comparison.json',result)
    result['bypass_minus_normal']={k:result['bypass'][k]-result['normal'][k]
        for k in ('P','R','mAP50','mAP50_95','AP75','AP90')}
    write_json(out/'val_comparison.json',result)
    return result


def run(args):
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    init_seeds(42,deterministic=True);torch.set_num_threads(1)
    device=torch.device('cpu' if args.device=='cpu' else 'cuda:'+args.device)
    weight=Path(args.weights).resolve();file_before=file_sha(weight)
    model,ckpt=load_checkpoint(weight,device=device,fuse=False);model.float().eval();check_model(model)
    model.criterion=None
    before=state_hash(model);data=check_det_dataset(args.data,autodownload=False)
    old=json.loads(Path(args.train_samples).read_text(encoding='utf-8'))
    assert old['split']=='train' and len(old['images'])==256 and args.batch==8
    datasets={};loaders={};manifests={}
    for split in ('train','val'):
        ds=YOLODataset(img_path=data[split],data=data,imgsz=640,batch_size=args.batch,hyp=get_cfg(),
            augment=False,rect=False,cache=False,stride=32,pad=0.,task='detect',prefix='PDC diagnostic '+split+': ')
        lookup={str(Path(f).resolve()).casefold():i for i,f in enumerate(ds.im_files)}
        files=[r['path'] for r in old['images']] if split=='train' else sorted(ds.im_files)[:256]
        selected=[lookup[str(Path(f).resolve()).casefold()] for f in files]
        manifest=[dict(path=str(p),sha256=file_sha(p)) for p in files]
        if split=='train':assert [r['sha256'] for r in manifest]==[r['sha256'] for r in old['images']]
        manifests[split]=manifest;datasets[split]=ds
        loaders[split]=DataLoader(Subset(ds,selected),batch_size=args.batch,shuffle=False,num_workers=0,collate_fn=ds.collate_fn)
    write_json(out/'samples.json',dict(manifests=manifests,seed=42,batch=8,imgsz=640,augment=False,rect=False,
        note='Natural train/val images; same fixed train256 as previous diagnostics, val first256 sorted; not training augmentation distribution; no test image reads'))
    # A single genuine val batch through both actual Validator __call__ branches.
    trace_loader=DataLoader(Subset(datasets['val'],[datasets['val'].im_files.index(r['path'])
        for r in manifests['val'][:8]]),batch_size=8,shuffle=False,num_workers=0,collate_fn=datasets['val'].collate_fn)
    trace=trace_paths(model,ckpt,data,device,trace_loader,args,out)
    stats=statistics(model,loaders,manifests,out,device)
    metrics=full_val(model,ckpt,data,device,args,out)
    csv_path=weight.parent.parent/'results.csv'
    logs=[{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(csv_path.open(encoding='utf-8-sig'))]
    best=max(logs,key=lambda r:float(r['metrics/mAP50-95(B)']))
    log_metric=float(best['metrics/mAP50-95(B)'])
    assert state_hash(model)==before and file_sha(weight)==file_before
    metadata=dict(weights=str(weight),checkpoint_sha256=file_before,model_state_unchanged=True,
        checkpoint_file_unchanged=True,test_images_read=False,optimizer_steps=0,
        input_processor=model.yaml['input_processor'],head_nonzero={n:int(torch.count_nonzero(p))
            for n,p in model.pdc_lr.named_parameters() if 'head' in n},
        checkpoint_has_ema=ckpt.get('ema') is not None,
        checkpoint_model_note='Native stripped best.pt stores selected EMA as model; ema=None does not imply non-EMA weights',
        best_log_epoch=int(best['epoch']),best_log_val_map=log_metric,
        training_protocol_reproduction_delta=metrics['training_protocol_fp16_batch32']['mAP50_95']-log_metric,
        primary_protocol='val only; normal vs temporary output-hook bypass; same best.pt FP32 batch16 rect=True conf.001 iou.7 max_det300',
        bn_probe='Duplicate PDC uses train batch statistics with track_running_stats=False; parameters/BN buffers unchanged; detector remains eval',
        preview='First2 train/val images; clipping ONLY for PNG display, never before detector; per_image.jsonl keeps raw output statistics',
        caveat='Bypassing a jointly trained frontend changes its detector input distribution; it is a dependency probe, NOT an independently retrained ablation or baseline')
    write_json(out/'metadata.json',metadata)
    print(json.dumps(dict(metadata=metadata,photometry=stats,val=metrics),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',default=str(ROOT/'runs/pdc_lr/duo_pdc_lr_seed42/weights/best.pt'))
    p.add_argument('--data',default=str(ROOT/'duo.yaml'));p.add_argument('--device',default='0')
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--train-samples',default=str(ROOT/'reports/gradient_fusion_diagnosis/duo/samples.json'))
    p.add_argument('--output',default=str(ROOT/'reports/pdc_lr/duo/diagnosis'))
    run(p.parse_args())
