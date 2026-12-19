"""Gamma dual-view DUO ablation entry and standalone short checks; verify never starts an epoch loop."""
from __future__ import annotations
import argparse
import json
import random
from copy import deepcopy
from pathlib import Path

from train_unitmodule import ROOT,DetectionTrainer,DetectionModel,torch,write_json,norm
import numpy as np
import yaml
from ultralytics.cfg import get_cfg
from ultralytics.utils.gamma_consistency import GammaDualDetectionLoss,consistency_terms,checkpoint_rng
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.torch_utils import get_flops
from run_pdc_lr import state_hash


def settings_from(config,device):
    cfg=yaml.safe_load((ROOT/config).read_text(encoding='utf-8'))
    recipe=yaml.safe_load((ROOT/cfg['baseline_recipe']).read_text(encoding='utf-8'))
    for k,v in dict(epochs=300,batch=16,imgsz=640,seed=42,optimizer='SGD',pretrained=False).items():assert recipe[k]==v
    settings={k:v for k,v in recipe.items() if k not in ('task','mode','model','save_dir')}
    settings.update(model=str(ROOT/cfg['model']),project=cfg['project'],name=cfg['name'],device=device,
        resume=False,exist_ok=False,**{k:cfg[k] for k in ('consistency_mode','consistency_lambda','gamma_min',
            'gamma_max','consistency_seed','consistency_cls','consistency_box')})
    return cfg,settings,recipe


def synthetic(out):
    torch.manual_seed(42)
    shape=(2,5,4)
    z0=torch.randn(shape,requires_grad=True);z1=z0.detach().clone().requires_grad_()
    b0=torch.randn(2,5,4,requires_grad=True);b1=b0.detach().clone().requires_grad_()
    stride=torch.tensor([8.,8.,16.,16.,32.]).view(-1,1)
    fg=torch.ones(2,5,dtype=torch.bool);gt=torch.zeros(2,5,dtype=torch.long);q=torch.rand(shape)
    def terms(a,b,c,d,f0=fg,f1=fg,g0=gt,g1=gt):return consistency_terms(a,b,c,d,stride,f0,f1,g0,g1,q,q)
    cls,box,_,_=terms(z0,z1,b0,b1)
    assert abs(float(cls))<1e-7 and float(box)==0
    zz=z1.detach().add(.7).requires_grad_();bb=b1.detach().add(4).requires_grad_()
    cls2,box2,_,_=terms(z0,zz,b0,bb)
    grads=torch.autograd.grad(cls2+box2,(z0,zz,b0,bb))
    assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grads)
    extreme=torch.tensor([1000.,-1000.,100.,-100.]).view(1,1,4).expand(shape).clone().requires_grad_()
    ec,eb,_,_=terms(extreme,-extreme,b0,bb)
    eg=torch.autograd.grad(ec,(extreme,),retain_graph=True)[0]
    assert torch.isfinite(ec) and torch.isfinite(eg).all()
    empty=torch.zeros_like(fg)
    nc,nb,mask,_=terms(z0,zz,b0,bb,empty,empty)
    zg=torch.autograd.grad(nc+nb,(z0,zz,b0,bb))
    assert float(nc)==float(nb)==0 and not mask.any() and all(torch.equal(g,torch.zeros_like(g)) for g in zg)
    _,_,m,_=terms(z0,zz,b0,bb,g1=gt+1);assert not m.any()
    zc=torch.zeros_like(q,requires_grad=True)
    qc,qb,_,_=consistency_terms(z0,zz,b0,bb,stride,fg,fg,gt,gt,zc,zc)
    assert float(qc)==float(qb)==0
    assert torch.autograd.grad(qc+qb,zc,allow_unused=True)[0] is None
    # Pixel boxes moved exactly one stride => delta=1 at every scale => SmoothL1=.5.
    shift=stride.view(1,5,1).expand_as(b0)
    _,scale_loss,_,_=terms(z0,zz,b0,b0+shift)
    torch.testing.assert_close(scale_loss,torch.tensor(.5))
    report=dict(identity_cls=float(cls),identity_box=float(box),changed_cls=float(cls2),changed_box=float(box2),
        both_view_gradient_l2=[norm([g]) for g in grads],extreme_logits_finite=True,empty_graph_zero=True,
        mismatched_GT_excluded=True,zero_quality_finite=True,quality_has_no_gradient=True,
        one_stride_box_shift_loss=float(scale_loss))
    write_json(out/'synthetic.json',report)


def verify(cfg,settings,out):
    out.mkdir(parents=True,exist_ok=True);synthetic(out)
    records={};fixture=None;initial_hash=None;bn_reference=None;gamma_reference=None;supervised_reference=None
    resume_path=None;resume_expected=None
    for mode in ('off','dual_sup','dual_cons'):
        short=dict(settings,consistency_mode=mode,workers=0,plots=False,name='duo_'+mode+'_smoke',batch=16)
        trainer=DetectionTrainer(overrides=short);trainer._setup_train()
        # The original OFF model overflows at default scale65536 on this first scratch batch.
        # Short checks only: same fixed diagnostic scale for all modes; formal train remains native/default.
        trainer.scaler=torch.cuda.amp.GradScaler(init_scale=1024.,enabled=trainer.amp)
        model=trainer.model
        assert len(model.model)==24 and model.stride.tolist()==[8.,16.,32.]
        assert all(getattr(model,n,None) is None for n in ('uapc','pdc_lr','unit_module'))
        assert model.yaml.get('input_processor','none')=='none'
        current=state_hash(model)
        if initial_hash is None:initial_hash=current
        assert current==initial_hash
        if fixture is None:fixture=deepcopy(next(iter(trainer.train_loader)))
        batch=trainer.preprocess_batch(deepcopy(fixture));b=batch['img'].shape[0];assert b==16
        snapshots={k:batch[k].clone() for k in ('batch_idx','cls','bboxes')}
        model.criterion=model.init_criterion();criterion=model.criterion
        if mode=='off':assert type(criterion) is v8DetectionLoss
        else:criterion.debug=True
        tal=[];forwards=[]
        h=criterion.assigner.register_forward_hook(lambda m,a,o:tal.append(dict(
            bs=a[0].shape[0],n=a[0].shape[1],labels=a[3].detach().clone(),boxes=a[4].detach().clone(),
            fg=o[3].detach().clone(),gt=o[4].detach().clone())))
        f=model.model[-1].register_forward_pre_hook(lambda m,a:forwards.append(a[0][0].shape[0]))
        if trainer.device.type=='cuda':torch.cuda.reset_peak_memory_stats(trainer.device)
        model.train()
        with torch.autocast(device_type=trainer.device.type,enabled=trainer.amp):objective,items=model(batch)
        assert forwards==[b if mode=='off' else 2*b]
        assert len(tal)==(1 if mode=='off' else 2) and all(t['bs']==b and t['n']==8400 for t in tal)
        assert all(torch.equal(batch[k],v) for k,v in snapshots.items())
        retained=[]
        if mode!='off':
            assert torch.equal(tal[0]['labels'],tal[1]['labels']) and torch.equal(tal[0]['boxes'],tal[1]['boxes'])
            debug=criterion.last_debug
            assert debug['batch0']['img'].shape==debug['batch1']['img'].shape==batch['img'].shape
            for k in snapshots:
                assert torch.equal(debug['batch0'][k],snapshots[k]) and torch.equal(debug['batch1'][k],snapshots[k])
            for t in tal:
                counts=torch.bincount(batch['batch_idx'].long(),minlength=b)
                assert (t['gt'][t['fg']]>=0).all()
                assert (t['gt']<counts[:,None])[t['fg']].all()
            c0,c1=debug['c0'],debug['c1']
            assert torch.equal(c0['stride'],c1['stride']) and torch.equal(c0['anchors'],c1['anchors'])
            assert [(c0['stride']==s).sum().item() for s in (8,16,32)]==[6400,1600,400]
            assert torch.equal(debug['mask'],tal[0]['fg'] & tal[1]['fg'] & (tal[0]['gt']==tal[1]['gt']))
            assert not c0['quality'].requires_grad and not c1['quality'].requires_grad
            torch.testing.assert_close(objective,b*items[:3].sum()+items[-1],rtol=1e-5,atol=1e-4)
            torch.testing.assert_close(.5*(debug['loss0']+debug['loss1']).sum(),criterion.last_dual_stats['supervised'])
            gamma=criterion.last_dual_stats['gamma']
            assert gamma.min()>=.8 and gamma.max()<=1.25
            bn_hash=state_hash_bn(model)
            if mode=='dual_sup':
                gamma_reference=gamma;bn_reference=bn_hash;supervised_reference=items[:3].clone()
            else:
                assert torch.equal(gamma,gamma_reference) and bn_hash==bn_reference
                torch.testing.assert_close(items[:3],supervised_reference,rtol=0,atol=0)
                expected=b*.1*(trainer.args.cls*items[3]+trainer.args.box*items[4])
                torch.testing.assert_close(items[5],expected)
                for context in (c0,c1):
                    for key in ('logits','boxes_pixels'):
                        context[key].retain_grad();retained.append(context[key])
                # RNG must leave all normal augmentation/global random streams untouched.
                rng=criterion.rng_state();global_state=torch.get_rng_state().clone();py=random.getstate();np_state=np.random.get_state()
                g=criterion.sample_gamma(16,trainer.device)
                assert torch.equal(global_state,torch.get_rng_state()) and py==random.getstate()
                assert all(np.array_equal(a,b) for a,b in zip(np_state,np.random.get_state()))
                criterion.restore_rng(rng)
                assert torch.equal(g,criterion.sample_gamma(16,trainer.device));criterion.restore_rng(rng)
        else:
            torch.testing.assert_close(objective.sum(),b*items.sum())
            # Off's supervised output is exactly the original criterion on the SAME raw forward.
            assert items.numel()==3
        total=objective.sum();scale=trainer.scaler.get_scale()
        trainer.scaler.scale(total).backward()
        view_gradients=[norm([x.grad.float()/scale]) for x in retained]
        assert all(v>0 for v in view_gradients)
        grads=dict(backbone=norm(p.grad.float()/scale for p in model.model[0].parameters() if p.grad is not None),
                   head=norm(p.grad.float()/scale for p in model.model[-1].parameters() if p.grad is not None))
        assert all(np.isfinite(v) and v>0 for v in grads.values()), (mode,scale,grads,float(total.detach()))
        trainer.optimizer_step()  # Original unscale/clip/SGD/EMA path, one update only.
        peak=torch.cuda.max_memory_allocated(trainer.device)/1024**3 if trainer.device.type=='cuda' else None
        h.remove();f.remove()
        if mode!='off':criterion.last_debug=None;criterion.debug=False
        model.eval();draws=getattr(criterion,'gamma_draws',None)
        vb=trainer.preprocess_batch(next(iter(trainer.test_loader)))
        calls=[];single_tal=[]
        hf=model.model[-1].register_forward_pre_hook(lambda m,a:calls.append(a[0][0].shape[0]))
        ht=criterion.assigner.register_forward_hook(lambda m,a,o:single_tal.append(1))
        with torch.no_grad(),torch.autocast(device_type=trainer.device.type,enabled=trainer.amp):
            predictions=model(vb['img']);vl,vi=model.loss(vb,predictions)
        hf.remove();ht.remove()
        assert calls==[vb['img'].shape[0]] and len(single_tal)==1
        assert getattr(criterion,'gamma_draws',None)==draws and torch.isfinite(vl).all()
        if mode!='off':assert torch.equal(vi[3:],torch.zeros_like(vi[3:]))
        # Save with the REAL native checkpoint writer, including independent Gamma RNG snapshot.
        trainer.epoch=0;trainer.fitness=trainer.best_fitness=.1;trainer.metrics={}
        if mode!='off':trainer._gamma_rng_checkpoint=checkpoint_rng(model)
        trainer.save_model()
        saved,_=load_checkpoint(trainer.last,device=trainer.device,fuse=False)
        saved.float().eval()
        reference=deepcopy(trainer.ema.ema).half().float().eval()
        with torch.no_grad():
            x=vb['img'].float()
            a=reference(x)[0];z=saved(x)[0]
        torch.testing.assert_close(a,z,rtol=0,atol=0)
        params=sum(p.numel() for p in saved.parameters())
        assert params==2649623
        if mode=='dual_cons':
            resume_path=str(trainer.last)
            resume_expected=criterion.sample_gamma(16,trainer.device).cpu()
        records[mode]=dict(batch=b,actual_forward_batch=forwards[0],TAL_calls_training=len(tal),
            diagnostic_initial_amp_scale=scale,formal_training_initial_amp_scale_unchanged=True,
            supervised_logs=items[:3].detach().float().cpu().tolist(),
            consistency_logs=items[3:].detach().float().cpu().tolist(),total=float(total.detach()),
            same_initial_state=current,gradients=grads,consistency_both_view_gradient_l2=view_gradients,
            peak_allocated_GiB=peak,optimizer_steps=1,single_view_validation=True,TAL_calls_val=1,
            validation_does_not_advance_Gamma=True,native_checkpoint_roundtrip_max_abs=0.,parameters=params,
            checkpoint=str(trainer.last),gamma=gamma.flatten().tolist() if mode!='off' else None,
            warning='Scratch smoke checkpoint with one diagnostic step; not a trained experiment')
        write_json(out/'real_batch.json',records)
        del trainer,model,criterion,saved,reference,batch,vb,predictions,objective,total,tal,retained
        if mode!='off':del debug,c0,c1
        if torch.cuda.is_available():torch.cuda.empty_cache()
    # Exercise native resume setup, not just a manually reconstructed generator.
    resumed=DetectionTrainer(overrides=dict(resume=resume_path,device=settings['device'],workers=0,plots=False))
    resumed._setup_train()
    actual=resumed.model.criterion.sample_gamma(16,resumed.device).cpu()
    assert torch.equal(actual,resume_expected)
    records['resume']=dict(native_resume_setup=True,exact_next_gamma=True,start_epoch=resumed.start_epoch,
        note='Resumed setup only; NO training epoch run')
    write_json(out/'real_batch.json',records)
    print(json.dumps(records,indent=2))


def state_hash_bn(model):
    import hashlib
    h=hashlib.sha256()
    for name,bn in model.named_modules():
        if isinstance(bn,torch.nn.BatchNorm2d):
            for x in (bn.running_mean,bn.running_var,bn.num_batches_tracked):h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def verify_aux(settings,out):
    """Two real-batch checks for original full supervision plus fixed .5 Gamma auxiliary supervision."""
    import hashlib
    from ultralytics.utils.gamma_consistency import restore_checkpoint_rng
    out.mkdir(parents=True,exist_ok=True)
    records={};reference=None
    # Separate processes keep third-party initialization/augmentation RNG side effects identical.
    # Run full first, then cls; do not compare sequential trainers' workers=0 augmentation streams.
    for mode in (settings['consistency_mode'],):
        if mode=='dual_aux_cls':reference=torch.load(out/'full_reference.pt',map_location='cpu')
        short=dict(settings,consistency_mode=mode,consistency_cls=False,consistency_box=False,
            workers=0,plots=False,name='verify_'+mode)
        trainer=DetectionTrainer(overrides=short);trainer._setup_train()
        # Same diagnostic-only scale as prior checks; formal training keeps native GradScaler.
        trainer.scaler=torch.cuda.amp.GradScaler(init_scale=1024.,enabled=trainer.amp)
        model=trainer.model;initial=state_hash(model)
        batch=trainer.preprocess_batch(next(iter(trainer.train_loader)));b=batch['img'].shape[0]
        fixture_hash=hashlib.sha256(batch['img'].cpu().numpy().tobytes()).hexdigest()
        labels={k:batch[k].detach().cpu().clone() for k in ('batch_idx','cls','bboxes')}
        model.criterion=model.init_criterion();criterion=model.criterion;criterion.debug=True
        tal=[];forward=[]
        ht=criterion.assigner.register_forward_hook(lambda m,a,o:tal.append((a[3].clone(),a[4].clone())))
        hf=model.model[-1].register_forward_pre_hook(lambda m,a:forward.append(a[0][0].shape[0]))
        model.train()
        with torch.autocast(device_type=trainer.device.type,enabled=trainer.amp):loss,items=model(batch)
        ht.remove();hf.remove();debug=criterion.last_debug
        assert forward==[2*b] and len(tal)==2
        assert all(torch.equal(tal[0][i],tal[1][i]) for i in (0,1))
        for k in labels:
            assert torch.equal(debug['batch0'][k].cpu(),labels[k]) and torch.equal(debug['batch1'][k].cpu(),labels[k])
        l0,l1=debug['loss0'],debug['loss1']
        expected=l0.sum()+.5*(l1.sum() if mode=='dual_aux_full' else l1[1])
        torch.testing.assert_close(loss,expected)
        torch.testing.assert_close(loss,b*items.sum(),rtol=1e-5,atol=1e-4)
        coefficients=torch.autograd.grad(loss,(l0,l1),retain_graph=True)
        torch.testing.assert_close(coefficients[0],torch.ones_like(l0))
        torch.testing.assert_close(coefficients[1],l1.new_tensor([.5,.5,.5] if mode=='dual_aux_full' else [0,.5,0]))
        gamma_scores=debug['views'][1]['scores'];gamma_boxes=debug['views'][1]['boxes']
        auxiliary_grads=torch.autograd.grad(debug['auxiliary'].sum(),(gamma_scores,gamma_boxes),
            retain_graph=True,allow_unused=True)
        assert auxiliary_grads[0].abs().sum()>0 and torch.isfinite(auxiliary_grads[0]).all()
        box_norm=0. if auxiliary_grads[1] is None else float(auxiliary_grads[1].float().norm())
        if mode=='dual_aux_cls':assert box_norm==0 and items[3]==0 and items[5]==0
        else:assert box_norm>0
        original_box_grad=torch.autograd.grad(l0[0]+l0[2],debug['views'][0]['boxes'],retain_graph=True)[0]
        assert original_box_grad.abs().sum()>0 and torch.isfinite(original_box_grad).all()
        snapshot=dict(initial=initial,fixture_hash=fixture_hash,paths=batch['im_file'],
            gamma=criterion.last_dual_stats['gamma'].clone(),bn=state_hash_bn(model),
            l0=l0.detach().cpu().clone(),l1=l1.detach().cpu().clone(),labels=labels)
        if reference is None:
            reference=snapshot
            torch.save(snapshot,out/'full_reference.pt')
        else:
            for k in ('initial','fixture_hash','paths','bn'):assert snapshot[k]==reference[k],k
            for k in ('gamma','l0','l1'):torch.testing.assert_close(snapshot[k],reference[k],rtol=0,atol=0)
            for k in labels:assert torch.equal(labels[k],reference['labels'][k])
        trainer.scaler.scale(loss).backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        group_norms=[norm([p.grad.float()/trainer.scaler.get_scale() for p in g['params'] if p.grad is not None])
            for g in trainer.optimizer.param_groups]
        trainer.optimizer_step()
        criterion.last_debug=None;criterion.debug=False
        # Match actual epoch-end order: EMA validation creates criterion, THEN save.
        ema=trainer.ema.ema.float().eval();vb=trainer.preprocess_batch(next(iter(trainer.test_loader)))
        calls=[];h=ema.model[-1].register_forward_pre_hook(lambda m,a:calls.append(a[0][0].shape[0]))
        with torch.no_grad(),torch.autocast(device_type=trainer.device.type,enabled=trainer.amp):
            pred=ema(vb['img']);val_loss,val_items=ema.loss(vb,pred)
        h.remove()
        assert calls==[vb['img'].shape[0]] and ema.criterion.gamma_draws==0
        assert torch.isfinite(val_loss).all() and torch.equal(val_items[3:],torch.zeros_like(val_items[3:]))
        trainer.epoch=0;trainer.fitness=trainer.best_fitness=.1;trainer.metrics={}
        trainer._gamma_rng_checkpoint=checkpoint_rng(model)
        assert trainer.save_model()
        saved,ckpt=load_checkpoint(trainer.last,device=trainer.device,fuse=False);saved.float().eval()
        quantized=deepcopy(ema).half().float().eval()
        with torch.no_grad():
            a=quantized(vb['img'].float())[0];z=saved(vb['img'].float())[0]
        torch.testing.assert_close(a,z,rtol=0,atol=0)
        expected_gamma=criterion.sample_gamma(16,trainer.device)
        restore_checkpoint_rng(saved,ckpt['gamma_rng_state'])
        assert torch.equal(saved.criterion.sample_gamma(16,trainer.device),expected_gamma)
        records[mode]=dict(batch=b,forward_batch=forward[0],TAL_calls=2,initial_hash=initial,
            image_hash=fixture_hash,paths=batch['im_file'],gamma=snapshot['gamma'].flatten().tolist(),
            original_loss_Bscaled=snapshot['l0'].tolist(),gamma_loss_Bscaled=snapshot['l1'].tolist(),
            total=float(loss.detach()),logs=items.detach().cpu().tolist(),
            original_coefficients=coefficients[0].cpu().tolist(),gamma_coefficients=coefficients[1].cpu().tolist(),
            auxiliary_cls_gradient_norm=float(auxiliary_grads[0].float().norm()),
            auxiliary_box_gradient_norm=box_norm,original_box_gradient_norm=float(original_box_grad.float().norm()),
            optimizer_group_gradient_norms=group_norms,optimizer_steps=1,
            same_initialization_images_GT_gamma_BN_and_raw_losses=True,
            EMA_single_view_validation_then_native_save=True,save_reload_max_abs=0.,restored_Gamma_exact=True,
            diagnostic_amp_scale=1024,formal_amp_unchanged=True)
        write_json(out/(mode+'_verification.json'),records[mode])
        del trainer,model,criterion,debug,l0,l1,loss,items,batch,ema,vb,pred,val_loss,val_items
        del saved,ckpt,quantized,a,z,auxiliary_grads,original_box_grad,gamma_scores,gamma_boxes,coefficients
        torch.cuda.empty_cache()
    print(json.dumps(records,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['verify','verify_aux','train']);p.add_argument('--config',default='configs/gamma_consistency/duo_c.yaml')
    p.add_argument('--device',default='0');p.add_argument('--resume')
    args=p.parse_args();cfg,settings,recipe=settings_from(args.config,args.device)
    if args.action=='verify':verify(cfg,settings,ROOT/'reports/gamma_consistency/duo')
    elif args.action=='verify_aux':verify_aux(settings,ROOT/'reports/gamma_aux_supervision/duo')
    elif args.resume:DetectionTrainer(overrides=dict(resume=args.resume,device=args.device)).train()
    else:
        trainer=DetectionTrainer(overrides=settings)
        if settings['consistency_mode'] in {'dual_aux_full','dual_aux_cls'}:
            trainer.add_callback('on_pretrain_routine_end',record_aux_start)
        trainer.train()


def record_aux_start(trainer):
    """Read-only first-batch fingerprint for the paired experiment; consumes no random draws."""
    import hashlib
    model=trainer.model
    record=dict(initial_state_hash=state_hash(model),workers=trainer.args.workers,seed=trainer.args.seed)
    def before(module,inputs):
        batch=inputs[0]
        record['sample_paths']=batch['im_file']
        record['tensor_hashes']={k:hashlib.sha256(batch[k].detach().cpu().numpy().tobytes()).hexdigest()
            for k in ('img','batch_idx','cls','bboxes')}
        handles[0].remove()
    def after(module,inputs,output):
        record['gamma']=module.criterion.last_dual_stats['gamma'].flatten().tolist()
        write_json(trainer.save_dir/'paired_start.json',record)
        handles[1].remove()
    handles=[model.register_forward_pre_hook(before),model.register_forward_hook(after)]


if __name__=='__main__':main()
