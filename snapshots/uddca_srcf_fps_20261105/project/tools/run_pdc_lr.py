"""Standalone PDC-LR ablation: short verification, matched cost, scratch training and evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

from train_unitmodule import (ROOT, YOLO, DetectionModel, DetectionTrainer, DetectionValidator,
    audit_baseline, init_seeds, load_checkpoint, load_experiment, norm, tensor_stats, torch, write_json)
from summarize_unitmodule import training_metadata
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.modules.pdc_lr import PixelDegradationCorrection
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import initialize_weights

CANONICAL = ROOT / 'yolo11n-uddca-srcf-p5p4-only.yaml'


def state_hash(model, prefix=''):
    h = hashlib.sha256()
    for k,v in model.state_dict().items():
        if k.startswith(prefix):
            h.update(k.encode())
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def check_model(model):
    import yaml
    baseline = yaml.safe_load(CANONICAL.read_text(encoding='utf-8'))
    assert all(model.yaml[k] == baseline[k] for k in ('backbone','head','scales'))
    assert model.yaml.get('p3_reg_width') is None and model.stride.tolist() == [8.,16.,32.]
    assert isinstance(model.pdc_lr, PixelDegradationCorrection)
    assert model.yaml['input_processor'] == 'pdc_lr'
    assert getattr(model,'uapc',None) is None and getattr(model,'unit_module',None) is None
    assert not any(isinstance(v,dict) and v.get('enabled',False) for v in model.yaml.values())
    assert type(model.model[-1]).__name__ == 'Detect' and not model.end2end


class PDCScratchTrainer(DetectionTrainer):
    """Original trainer/optimizer with read-only checks around native initialization."""
    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is not None or self.args.pretrained is not False or self.args.resume:
            raise ValueError('PDC experiment requires pretrained=False, resume=False and no checkpoint initialization')
        model = super().get_model(cfg, weights=None, verbose=verbose)
        check_model(model)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.args.seed)
            baseline = DetectionModel(str(CANONICAL), nc=self.data['nc'], verbose=False)
        assert all(torch.equal(v,model.state_dict()[k]) for k,v in baseline.state_dict().items())
        for head in (model.pdc_lr.gain_head,model.pdc_lr.bias_head):
            assert torch.count_nonzero(head.weight) == torch.count_nonzero(head.bias) == 0
        self._initial_state = state_hash(model)
        report = dict(seed=self.args.seed, pretrained=False, resume=False, detector_shared_exact=True,
            detector_state_sha256=state_hash(model,'model.'), state_sha256=self._initial_state,
            initialization='Native detector first, then native encoder + zero gain/bias heads; no trained weights read')
        write_json(self.save_dir/'initialization.json',report)
        return model

    def _setup_train(self):
        super()._setup_train()
        assert state_hash(self.model) == self._initial_state, 'Training setup changed the initialized model'
        report=json.loads((self.save_dir/'initialization.json').read_text(encoding='utf-8'))
        report.update(state_preserved_before_first_step=True, optimizer=type(self.optimizer).__name__,
            optimizer_groups=[dict(lr=g['lr'],weight_decay=g.get('weight_decay',0),
                parameters=sum(p.numel() for p in g['params'])) for g in self.optimizer.param_groups])
        write_json(self.save_dir/'initialization.json',report)


def verify(cfg, settings, batch_size, output):
    short = dict(settings, batch=batch_size, workers=0, plots=False, name=cfg['dataset']+'_pdc_lr_smoke')
    trainer=PDCScratchTrainer(overrides=short)
    trainer._setup_train()  # Native setup only, NO epoch loop; also checks the real pre-first-step state hash.
    model=trainer.model
    pdc=model.pdc_lr
    probe=deepcopy(pdc)
    initialize_weights(probe)
    for head in (probe.gain_head,probe.bias_head):
        assert torch.count_nonzero(head.weight) == torch.count_nonzero(head.bias) == 0
    pixels=torch.rand(3,3,43,71,device=trainer.device)
    pixels[0].zero_(); pixels[1].fill_(1)
    identity={}
    with torch.no_grad():
        for training in (True,False):
            probe.train(training)
            y=probe(pixels)
            assert torch.equal(y,pixels)
            identity['train' if training else 'eval']=float((y-pixels).abs().max())
        # Explicitly verify the experiment's permitted negative/>1 outputs on an isolated copy.
        probe.eval()
        probe.gain_head.bias.fill_(1.)
        probe.bias_head.bias.fill_(1.)
        high=float(probe(torch.ones(1,3,43,71,device=trainer.device)).max())
        probe.bias_head.bias.fill_(-1.)
        low=float(probe(torch.zeros(1,3,43,71,device=trainer.device)).min())
        assert high>1 and low<0
    del probe

    train,val=trainer.train_loader,trainer.test_loader
    transforms=[type(t).__name__ for t in train.dataset.transforms.transforms]
    assert 'UnderwaterColorRandomTransfer' not in transforms
    assert trainer.loss_names == ('box_loss','cls_loss','dfl_loss')
    for n,p in model.named_parameters():
        p.requires_grad_('.dfl.' not in n)
    optimizer=trainer.optimizer
    included={id(p) for g in optimizer.param_groups for p in g['params']}
    assert all(id(p) in included for p in pdc.parameters()) and not optimizer.state
    batch=trainer.preprocess_batch(next(iter(train)))
    calls=[]; conv_shapes={}
    handle=pdc.register_forward_hook(lambda m,a,o: calls.append(o.detach().clone()))
    conv_hooks=[m.register_forward_pre_hook(lambda m,a,n=n:conv_shapes.__setitem__(n,list(a[0].shape)))
                for n,m in pdc.named_modules() if isinstance(m,torch.nn.Conv2d)]
    before={k:p.detach().clone() for k,p in model.named_parameters() if p.requires_grad}
    model.train()
    objective,items=model(batch)  # FP32 connectivity verification, no AMP.
    assert len(calls)==1 and objective.numel()==items.numel()==3
    assert torch.equal(calls[0],batch['img'])
    c=model.criterion
    assert type(c) is v8DetectionLoss and c.cls_loss_type=='bce'
    assert not c.fps_enabled and not c.high_iou_enabled and not c.cdpa_enabled
    objective.sum().backward()
    first={name:norm(p.grad for p in module.parameters()) for name,module in
        [('gain_head',pdc.gain_head),('bias_head',pdc.bias_head),('encoder',pdc.encoder)]}
    assert first['gain_head']>0 and first['bias_head']>0 and first['encoder']==0
    groups=[dict(group=g['param_group'],lr=g['lr'],weight_decay=g.get('weight_decay',0),
        gradient_l2=norm(p.grad for p in g['params'])) for g in optimizer.param_groups]
    torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
    optimizer.step()
    updates={prefix:norm(p.detach()-before[n] for n,p in model.named_parameters()
        if n in before and n.startswith(prefix)) for prefix in ('pdc_lr.','model.')}
    del before
    optimizer.zero_grad(set_to_none=True)
    calls.clear()
    second,_=model(batch)
    second.sum().backward()
    after={name:norm(p.grad for p in layer.parameters()) for name,layer in pdc.encoder.named_children()
        if isinstance(layer,(torch.nn.Conv2d,torch.nn.BatchNorm2d))}
    assert len(calls)==1 and all(v>0 for v in after.values())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert all(shape[-2]<=128 and shape[-1]<=128 for shape in conv_shapes.values())
    for h in conv_hooks: h.remove()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    raw_val=next(iter(val)); uint8=raw_val['img'].clone()
    vb=trainer.preprocess_batch(raw_val)
    calls.clear()
    with torch.no_grad():
        pred=model(vb['img'])
        assert len(calls)==1
        processed=calls[0]
        manual=super(DetectionModel,model)._predict_once(processed)
        torch.testing.assert_close(pred[0],manual[0],rtol=0,atol=0)
        calls.clear()
        vl,vi=model.loss(vb,pred)
        assert not calls and vi.numel()==3 and torch.isfinite(vl).all()
    handle.remove()
    output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/'short_roundtrip.pt'
    saved=deepcopy(model).cpu().float().eval(); saved.criterion=None
    torch.save(dict(model=saved,ema=None,train_args=vars(trainer.args),epoch=-1),checkpoint)
    restored,_=load_checkpoint(checkpoint,device=trainer.device,fuse=False)
    restored.float().eval()
    with torch.no_grad():
        enhanced,_=restored.enhance(vb['img'])
        restored_pred=restored(vb['img'])[0]
    assert torch.equal(enhanced,processed) and torch.equal(restored_pred,pred[0])
    assert all(torch.equal(v,restored.pdc_lr.state_dict()[k]) for k,v in pdc.state_dict().items())
    assert restored.yaml['input_processor']=='pdc_lr'
    paths={}
    for split in ('val','test'):
        backend=AutoBackend(model=deepcopy(restored),device=trainer.device,fp16=False,fuse=False,verbose=False)
        v=DetectionValidator(args=dict(data=settings['data'],split=split,plots=False),save_dir=output/(split+'_entry'))
        v.device=trainer.device;v.args.half=False
        normalized=v.preprocess({'img':uint8.clone()})['img']
        seen=[];inputs=[]
        h=backend.model.pdc_lr.register_forward_hook(lambda m,a,o:seen.append(o.detach().clone()))
        d=backend.model.model[0].register_forward_pre_hook(lambda m,a:inputs.append(a[0].detach().clone()))
        with torch.no_grad():
            path_pred=backend(normalized)[0]
        h.remove();d.remove()
        assert len(seen)==len(inputs)==1 and torch.equal(seen[0],inputs[0])
        assert torch.equal(seen[0],processed) and torch.equal(path_pred,pred[0])
        paths[split]=dict(frontend_calls=1,frontend_max_abs_diff=0.,detector_input_max_abs_diff=0.)
    api=YOLO(str(checkpoint))
    api.predict(source=vb['img'],device=settings['device'],imgsz=640,save=False,verbose=False)  # warmup
    seen=[]
    h=api.predictor.model.model.pdc_lr.register_forward_hook(lambda m,a,o:seen.append(o.detach().clone()))
    api.predict(source=vb['img'],device=settings['device'],imgsz=640,save=False,verbose=False)
    h.remove()
    assert len(seen)==1 and torch.equal(seen[0],processed)
    if trainer.device.type=='cuda':
        with torch.no_grad():
            half=deepcopy(pdc).half().eval()(vb['img'].half())
        assert half.dtype==torch.float16 and torch.isfinite(half).all()
    report=dict(dataset=cfg['dataset'],formal_batch=16,short_batch=batch_size,FP32=True,
        identity_max_abs=identity,zero_heads_survive_project_initialization=True,
        permitted_unclamped_range_probe=dict(min=low,max=high),
        detector_initialization_shared=True,actual_training_setup_preserves_initialization=True,
        first_backward_gradient_l2=first,
        after_one_update_encoder_gradient_l2=after,optimizer_groups=groups,update_l2=updates,
        losses=dict(zip(trainer.loss_names,items.detach().cpu().tolist())),TAL_topk=c.assigner.topk,
        train_calls_per_forward=1,val_calls=1,predict_calls_excluding_warmup=1,val_test_paths=paths,
        val_loss_does_not_reprocess=True,save_reload_max_abs_diff=0.,save_reload_frontend_max_abs_diff=0.,
        conv_input_shapes=conv_shapes,input=tensor_stats(vb['img']),output=tensor_stats(processed),
        train_files=batch['im_file'],val_files=vb['im_file'],train_transforms=transforms,
        checkpoint=str(checkpoint),optimizer_steps=1,note='One diagnostic clipped SGD update at lr0; not a trained result; do not resume from it')
    write_json(output/'verification.json',report)
    print(json.dumps(report,indent=2))


@torch.no_grad()
def profile(cfg,settings,output,device,warmup,repeats):
    import numpy as np
    import thop
    from thop.vision.basic_hooks import count_normalization
    target=torch.device('cpu' if device=='cpu' else 'cuda:'+device)
    data=check_det_dataset(settings['data'],autodownload=False)
    reports={}; detector_hash=None
    # Same device-resident normalized tensor, native unfused FP32 models and synchronized timing.
    init_seeds(42)
    x=torch.rand(1,3,640,640,device=target)
    for variant in ('A','B'):
        init_seeds(42)
        model=DetectionModel(str(ROOT/cfg['model_'+variant.lower()]),nc=data['nc'],verbose=False).float().eval().to(target)
        current=state_hash(model,'model.')
        if detector_hash is None:detector_hash=current
        assert detector_hash==current
        custom={torch.nn.GroupNorm:count_normalization}
        macs=thop.profile(deepcopy(model),inputs=(x,),verbose=False,custom_ops=custom)[0]
        pdc=getattr(model,'pdc_lr',None)
        frontend_macs=thop.profile(deepcopy(pdc),inputs=(x,),verbose=False)[0] if pdc is not None else 0.
        def sync():
            if target.type=='cuda':torch.cuda.synchronize(target)
        times=[]
        for i in range(warmup+repeats):
            sync();start=time.perf_counter();model(x);sync()
            if i>=warmup:times.append((time.perf_counter()-start)*1000)
        reports[variant]=dict(dataset=cfg['dataset'],variant=variant,
            parameters=sum(p.numel() for p in model.parameters()),
            frontend_parameters=sum(p.numel() for p in pdc.parameters()) if pdc is not None else 0,
            GFLOPs_640=2*macs/1e9,frontend_GFLOPs_640=2*frontend_macs/1e9,
            mean_ms=float(np.mean(times)),p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
            std_ms=float(np.std(times)),warmup=warmup,repeats=repeats,batch=1,imgsz=640,precision='FP32',fused=False,
            device=torch.cuda.get_device_name(target) if target.type=='cuda' else 'cpu',
            detector_state_sha256=current,same_detector_initialization=True,
            THOP='2*MACs; actual640 input; functional operations not completely counted',
            uncounted_frontend_operations=['128x128 bilinear resize','gain-map bilinear upsample',
                'bias-map bilinear upsample','tanh/scalar multiply','1+delta_gain','full-resolution multiply/add']
                if pdc is not None else [],
            timing='Device-resident RGB [0,1] -> complete frontend + detector + decode; all resize/affine operations included; excludes disk/letterbox/H2D/NMS',
            initialization='scratch; zero heads; no trained weights; train/auxiliary branches absent')
        write_json(output/(variant+'_performance.json'),reports[variant])
    reports['increment']=dict(parameters=reports['B']['parameters']-reports['A']['parameters'],
        GFLOPs=reports['B']['GFLOPs_640']-reports['A']['GFLOPs_640'])
    write_json(output/'performance_comparison.json',reports)
    print(json.dumps(reports,indent=2))


def evaluate(cfg,settings,checkpoint,split,device,output):
    checkpoint=Path(checkpoint) if checkpoint else Path(settings['project'])/settings['name']/'weights/best.pt'
    model=YOLO(str(checkpoint));check_model(model.model)
    metrics=model.val(data=settings['data'],split=split,imgsz=640,batch=16,device=device,half=False,
        rect=True,conf=.001,iou=.7,max_det=300,augment=False,workers=0,plots=False,seed=42,
        project=str(output),name=split,exist_ok=False)
    b=metrics.box
    report=dict(checkpoint=str(checkpoint),split=split,P=float(b.mp),R=float(b.mr),mAP50=float(b.map50),
        mAP50_95=float(b.map),AP75=float(b.map75),AP90=float(b.all_ap[:,8].mean()),
        per_class=[dict(id=int(c),name=metrics.names[int(c)],AP50=float(b.all_ap[i,0]),
            AP75=float(b.all_ap[i,5]),AP90=float(b.all_ap[i,8]),AP50_95=float(b.all_ap[i].mean()))
            for i,c in enumerate(b.ap_class_index)],training=training_metadata(checkpoint))
    write_json(output/(split+'_metrics.json'),report)
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['verify','profile','train','val','test'])
    p.add_argument('--config',required=True);p.add_argument('--device',default='0')
    p.add_argument('--smoke-batch',type=int,default=2)
    p.add_argument('--warmup',type=int,default=30);p.add_argument('--repeats',type=int,default=100)
    p.add_argument('--checkpoint');args=p.parse_args()
    if args.checkpoint and args.action not in ('val','test'):
        raise ValueError('--checkpoint is for val/test only; train/verify/profile use fresh initialization')
    cfg,settings,recipe=load_experiment(args.config,'B',args.device)
    # Baselines already use BCE; do not silently override a differing saved recipe.
    assert settings.get('cls_loss_type','bce')=='bce' and settings.get('cls_pw',0)==0
    output=ROOT/'reports/pdc_lr'/cfg['dataset'];output.mkdir(parents=True,exist_ok=True)
    if args.action=='verify':
        write_json(output/'A_reuse.json',audit_baseline(cfg,recipe))
        verify(cfg,settings,args.smoke_batch,output)
    elif args.action=='profile':profile(cfg,settings,output,args.device,args.warmup,args.repeats)
    elif args.action=='train':
        trainer=PDCScratchTrainer(overrides=settings)
        trainer.train()
        write_json(trainer.save_dir/'completion.json',training_metadata(trainer.best))
    else:evaluate(cfg,settings,args.checkpoint,args.action,args.device,output)


if __name__=='__main__':main()
