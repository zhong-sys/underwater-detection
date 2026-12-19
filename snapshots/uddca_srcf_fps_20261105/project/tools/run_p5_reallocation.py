"""P5 path pruning / P3 regression-width ablation. No training is started by audit or verify."""
from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

from train_unitmodule import (ROOT, YOLO, DetectionModel, DetectionTrainer, DetectionValidator,
                              audit_baseline, load_experiment, torch, write_json)
from summarize_unitmodule import profile, training_metadata
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.loss import v8DetectionLoss

CANONICAL = ROOT / 'yolo11n-uddca-srcf-p5p4-only.yaml'


def state_hash(model):
    digest = hashlib.sha256()
    for key,value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def paired_model(cfg, nc, seed=42, verbose=False):
    """Native scratch initialization, with exactly shared corresponding A/B/C tensors.

    No trained checkpoint is read. Preserve the post-A CPU RNG state so pruning does
    not silently change subsequent randomness. The trainer calls this at its normal
    get_model hook, BEFORE optimizer/EMA construction, not in a temporary wrapper.
    """
    torch.manual_seed(seed)
    reference = DetectionModel(str(CANONICAL), nc=nc, verbose=False)
    after_reference = torch.get_rng_state()
    torch.manual_seed(seed)
    model = DetectionModel(cfg, nc=nc, verbose=verbose)
    source = reference.state_dict()
    target = model.state_dict()
    old_head, new_head = len(reference.model) - 1, len(model.model) - 1
    copied, changed = [], []
    for key, value in target.items():
        parts = key.split('.')
        source_key = key
        if parts[:1] == ['model'] and int(parts[1]) == new_head:
            source_key = '.'.join(['model', str(old_head)] + parts[2:])
        if source_key in source and value.shape == source[source_key].shape:
            value.copy_(source[source_key])
            assert torch.equal(value, source[source_key])
            copied.append(key)
        else:
            changed.append(key)
    model.load_state_dict(target, strict=True)
    torch.set_rng_state(after_reference)
    model.p5_initialization_report = dict(seed=seed, pretrained=False, resume=False,
        source='fresh canonical A, native PyTorch/project initialization; NO trained weights',
        shared_tensors=len(copied), shared_exact=True, native_new_shape_tensors=changed,
        head_mapping=f'model.{old_head} -> model.{new_head}',
        post_init_rng='same CPU RNG state as freshly built canonical A')
    return model


class PairedScratchTrainer(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        if weights is not None or self.args.pretrained is not False or self.args.resume:
            raise ValueError('This ablation is scratch-only: pretrained=False, resume=False, no weights')
        model = paired_model(cfg, self.data['nc'], self.args.seed, verbose)
        check_model(model)
        self._paired_initial_state = state_hash(model)
        write_json(self.save_dir / 'paired_initialization.json', model.p5_initialization_report)
        return model

    def _setup_train(self):
        super()._setup_train()
        # Detect an accidental reset in the REAL training setup, before the first update.
        assert state_hash(self.model) == self._paired_initial_state, 'Training setup changed scratch initialization'
        report = dict(self.model.p5_initialization_report, state_preserved_before_first_step=True,
            state_sha256=self._paired_initial_state, preprocessing_stride=self.stride,
            optimizer=type(self.optimizer).__name__, optimizer_groups=[
                dict(parameters=sum(p.numel() for p in group['params']), lr=group['lr'],
                     weight_decay=group.get('weight_decay',0.0)) for group in self.optimizer.param_groups])
        write_json(self.save_dir / 'paired_initialization.json', report)


def check_model(model):
    assert getattr(model, 'uapc', None) is None and getattr(model, 'unit_module', None) is None
    assert model.yaml.get('input_processor', 'none') == 'none'
    assert not any(isinstance(v, dict) and v.get('enabled', False) for v in model.yaml.values())
    assert type(model.model[-1]).__name__ == 'Detect' and not model.end2end


def audit(cfg, settings, output, device, warmup, repeats):
    import thop
    import yaml
    from thop.vision.basic_hooks import count_normalization
    output.mkdir(parents=True, exist_ok=True)
    recipe = yaml.safe_load((ROOT / cfg['baseline_recipe']).read_text(encoding='utf-8'))
    reuse = audit_baseline(cfg, recipe)
    write_json(output / 'A_reuse.json', reuse)
    data = check_det_dataset(settings['data'])
    a = paired_model(str(CANONICAL), data['nc']).eval()
    graph = a.yaml['backbone'] + a.yaml['head']
    consumers = {i: [] for i in range(len(graph))}
    for i, layer in enumerate(graph):
        for f in layer[0] if isinstance(layer[0], list) else [layer[0]]:
            actual = i + f if f < 0 else f
            if actual >= 0:
                consumers[actual].append(i)
    assert consumers[20] == [21] and consumers[21] == [22] and consumers[22] == [23]
    assert 11 in consumers[10]  # backbone P5 still supplies the top-down/SRCF route
    b_yaml = yaml.safe_load((ROOT / cfg['model_b']).read_text(encoding='utf-8'))
    c_yaml = yaml.safe_load((ROOT / cfg['model_c']).read_text(encoding='utf-8'))
    assert b_yaml['backbone'] + b_yaml['head'][:-1] == graph[:20]
    assert b_yaml['head'][-1] == [[16, 19], 1, 'Detect', ['nc']]
    assert b_yaml['backbone'] == c_yaml['backbone'] and b_yaml['head'] == c_yaml['head']
    assert c_yaml['p3_reg_width'] == a.model[-1].cv2[0][0].conv.out_channels + 8
    x = torch.zeros(1, 3, 640, 640)
    captured = {}
    handles = [a.model[i].register_forward_pre_hook(
        lambda m, args, i=i: captured.__setitem__(i, args)) for i in (20, 21, 22, 23)]
    with torch.no_grad():
        a(x)
    for handle in handles:
        handle.remove()
    parts = {}
    for i in (20, 21, 22):
        macs = thop.profile(deepcopy(a.model[i]), inputs=captured[i], verbose=False)[0]
        parts[f'layer_{i}'] = dict(parameters=sum(p.numel() for p in a.model[i].parameters()),
                                  GFLOPs=macs * 2 / 1e9, type=type(a.model[i]).__name__)
    p5 = captured[23][0][2]
    for name in ('cv2', 'cv3'):
        branch = getattr(a.model[-1], name)[2]
        macs = thop.profile(deepcopy(branch), inputs=(p5,), verbose=False,
                            custom_ops={torch.nn.GroupNorm: count_normalization})[0]
        parts['P5_' + ('regression' if name == 'cv2' else 'classification')] = dict(
            parameters=sum(p.numel() for p in branch.parameters()), GFLOPs=macs * 2 / 1e9)
    reports = {}
    for variant in 'ABC':
        current = dict(settings, model=str(ROOT / cfg['model_' + variant.lower()]))
        reports[variant] = profile(cfg, current, None, device, output, variant, warmup, repeats, fresh=True)
    baseline = reports['A']
    c = reports['C']
    # A literal original-width override and the default must consume RNG identically.
    from ultralytics.nn.modules.head import Detect
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        default_head = Detect(nc=data['nc'], ch=(64, 128, 256))
        torch.manual_seed(42)
        explicit_head = Detect(nc=data['nc'], ch=(64, 128, 256), p3_reg_width=64)
        assert all(torch.equal(v, explicit_head.state_dict()[k]) for k,v in default_head.state_dict().items())
    accepted = (c['GFLOPs_640'] <= baseline['GFLOPs_640'] and
                c['parameters_inference'] <= baseline['parameters_inference'])
    widths = [a.model[-1].cv2[0][i].conv.out_channels for i in (0, 1)]
    result = dict(dataset=cfg['dataset'], graph_consumers=consumers, removed_components=parts,
        old_0171_scope='Detect P5 cv2+cv3 only; excludes layers20-22 and functional decoding/NMS',
        original_P3_regression=dict(input_channels=a.model[-1].cv2[0][0].conv.in_channels,
            hidden_widths=widths, convolutions='3x3 Conv+BN+SiLU; 3x3 Conv+BN+SiLU; 1x1 Conv2d bias',
            output_channels=a.model[-1].cv2[0][-1].out_channels, reg_max=a.model[-1].reg_max),
        removed_GFLOPs=sum(p['GFLOPs'] for p in parts.values()),
        DFL_shared_decode_GFLOPs_saving=(baseline['GFLOPs_640']-reports['B']['GFLOPs_640']
            -sum(p['GFLOPs'] for p in parts.values())),
        default_head_unchanged=True, unchanged_prefix_layers=list(range(20)),
        full_A_minus_B_GFLOPs=baseline['GFLOPs_640'] - reports['B']['GFLOPs_640'],
        full_A_minus_B_parameters=baseline['parameters_inference'] - reports['B']['parameters_inference'],
        C_budget_pass=accepted, C_training='DEFERRED: inspect B validation result first; never auto launch',
        alignment=dict(preprocessing_stride=32, B_C_prediction_strides=[8, 16],
                       candidates_640=dict(A=8400, B=8000, C=8000)),
        implementation_hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / 'ultralytics/nn/modules/uddca.py', ROOT / 'ultralytics/nn/modules/srcf.py') if p.exists()},
        training_changes=['model YAML', 'output name', 'paired scratch initialization for corresponding head tensors'],
        unchanged='loss/gains/TAL/data/augmentation/optimizer/lr/early stopping/close_mosaic=10; all extras OFF')
    write_json(output / 'budget.json', result)
    print(json.dumps({v: {k: r[k] for k in ('parameters_inference', 'GFLOPs_640', 'frontend_and_detector_forward')}
                      for v, r in reports.items()}, indent=2))
    print('C budget pass:', accepted)


def verify(cfg, settings, variant, batch_size, output):
    settings = dict(settings, batch=batch_size, workers=0, plots=False,
                    name=cfg['dataset'] + '_' + variant + '_smoke', exist_ok=False)
    trainer = PairedScratchTrainer(overrides=settings)
    trainer.setup_model()
    trainer.model.to(trainer.device)
    trainer.set_model_attributes()
    model = trainer.model
    check_model(model)
    head = model.model[-1]
    assert head.stride.tolist() == [8., 16.] and len(model.model) == 21
    for n, p in model.named_parameters():
        p.requires_grad_('.dfl.' not in n)
    train = trainer.get_dataloader(trainer.data['train'], batch_size, rank=-1, mode='train')
    val = trainer.get_dataloader(trainer.data['val'], batch_size, rank=-1, mode='val')
    assert train.dataset.stride == val.dataset.stride == 32
    batch = trainer.preprocess_batch(next(iter(train)))
    model.train()
    raw = model(batch['img'])
    criterion = model.init_criterion()
    assert type(criterion) is v8DetectionLoss and criterion.cls_loss_type == 'bce'
    assert not criterion.fps_enabled and not criterion.cdpa_enabled and not criterion.high_iou_enabled
    calls = []
    n3 = raw['feats'][0].shape[-2] * raw['feats'][0].shape[-1]
    hook = criterion.assigner.register_forward_hook(lambda m, args, out: calls.append(dict(
        total=int(out[3].sum()), P3=int(out[3][:,:n3].sum()), P4=int(out[3][:,n3:].sum()))))
    losses, items = criterion(raw, batch)
    losses.sum().backward()
    hook.remove()
    assert len(calls) == 1 and calls[0]['total'] > 0
    group_norms = {name: sum(float(p.grad.float().square().sum()) for p in module.parameters()
                            if p.grad is not None) ** .5
                   for name, module in [('P3_reg', head.cv2[0]), ('P3_cls', head.cv3[0]),
                                        ('P4_reg', head.cv2[1]), ('P4_cls', head.cv3[1]),
                                        ('UDDCA_P2', model.model[2]), ('UDDCA_P3', model.model[4]),
                                        ('SRCF', model.model[12])]}
    assert torch.isfinite(torch.tensor(list(group_norms.values()))).all()
    for name,value in group_norms.items():
        if name.endswith('_reg') and calls[0][name[:2]] == 0:
            continue  # No assigned GT at this scale: zero box/DFL gradient is normal, not a broken path.
        assert value > 0, (name, calls[0])
    stats = {}
    handles = [model.model[i].register_forward_hook(lambda m, args, out, i=i: stats.__setitem__(str(i),
        dict(shape=list(out.shape), mean=float(out.mean()), std=float(out.std()),
             min=float(out.min()), max=float(out.max())))) for i in (16, 19)]
    model.eval()
    vb = trainer.preprocess_batch(next(iter(val)))
    with torch.no_grad():
        pred, vr = model(vb['img'])
        validator = DetectionValidator(args=dict(conf=.001, iou=.7, max_det=300, task='detect'))
        validator.end2end = False
        detections = validator.postprocess(pred.clone())
    for h in handles:
        h.remove()
    with torch.no_grad():
        square, sr = model(torch.zeros(1, 3, 640, 640, device=trainer.device))
    assert [list(f.shape[-2:]) for f in sr['feats']] == [[80, 80], [40, 40]]
    assert sr['boxes'].shape[-1] == 8000
    output.mkdir(parents=True, exist_ok=True)
    path = output / (variant + '_smoke.pt')
    model.zero_grad(set_to_none=True)
    saved = deepcopy(model).cpu()
    torch.save(dict(model=saved, ema=None, train_args=vars(trainer.args)), path)
    loaded, _ = load_checkpoint(path, device=trainer.device, fuse=False)
    loaded.float().eval()
    with torch.no_grad():
        restored = loaded(vb['img'])[0]
    delta = float((pred - restored).abs().max())
    torch.testing.assert_close(pred, restored, rtol=0, atol=0)
    # Actual independent validation/predict backend keeps the 32-multiple alignment.
    from ultralytics.nn.autobackend import AutoBackend
    backend = AutoBackend(model=path, device=trainer.device, fp16=False, fuse=False, verbose=False)
    assert backend.stride == 32
    with torch.no_grad():
        backend_pred = backend(vb['img'])[0]
    torch.testing.assert_close(pred, backend_pred, rtol=0, atol=0)
    result = dict(dataset=cfg['dataset'], variant=variant, formal_batch=16, verification_batch=batch_size,
        train_images=batch['im_file'], val_images=vb['im_file'], loss_order=['box', 'cls', 'dfl'],
        loss_batch_scaled=losses.detach().cpu().tolist(), loss_items=items.cpu().tolist(),
        gradient_norms=group_norms, TAL_calls=len(calls), positive_anchors=calls[0]['total'],
        positives_by_level={k:calls[0][k] for k in ('P3','P4')},
        TAL_topk=criterion.assigner.topk, TAL_stride=list(criterion.assigner.stride),
        raw_prediction_shapes={k: list(raw[k].shape) for k in ('boxes', 'scores')},
        square_prediction_shapes=[list(f.shape) for f in sr['feats']], candidate_count=8000,
        prediction_strides=head.stride.tolist(), preprocessing_stride=backend.stride,
        val_input_shape=list(vb['img'].shape), val_detection_counts=[len(d['conf']) for d in detections],
        saved_reload_max_abs_diff=delta, backend_max_abs_diff=float((pred-backend_pred).abs().max()),
        initialization=model.p5_initialization_report, feature_stats=stats,
        layer_count=len(model.model), deleted_tail_executed=False,
        optimizer_steps=0, checkpoint=str(path), note='scratch smoke artifact, NOT trained best.pt')
    write_json(output / (variant + '_verify.json'), result)
    print(json.dumps(result, indent=2))


def evaluate(cfg, settings, variant, weights, split, device, output):
    checkpoint = Path(weights) if weights else ROOT / cfg['baseline_checkpoint'] if variant == 'A' else (
        Path(settings['project']) / settings['name'] / 'weights/best.pt')
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    model = YOLO(str(checkpoint))
    check_model(model.model)
    # Does not choose widths/checkpoints using test: caller must provide the val-selected best.pt.
    m = model.val(data=settings['data'], split=split, imgsz=640, batch=16, device=device, workers=0,
        conf=.001, iou=.7, max_det=300, rect=True, half=False, augment=False, plots=False,
        project=str(output), name=variant + '_' + split, exist_ok=False, seed=42)
    b = m.box
    per_class = [dict(class_id=int(c), name=m.names[int(c)], AP50=float(b.all_ap[i, 0]),
        AP75=float(b.all_ap[i, 5]), AP90=float(b.all_ap[i, 8]), AP50_95=float(b.all_ap[i].mean()))
        for i, c in enumerate(b.ap_class_index)]
    report = dict(variant=variant, split=split, checkpoint=str(checkpoint), P=float(b.mp), R=float(b.mr),
        mAP50=float(b.map50), mAP50_95=float(b.map), AP75=float(b.map75),
        AP90=float(b.all_ap[:, 8].mean()), per_class=per_class, training=training_metadata(checkpoint))
    write_json(output / (variant + '_' + split + '_metrics.json'), report)
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['audit', 'verify', 'train', 'eval'])
    p.add_argument('--config', required=True)
    p.add_argument('--variant', choices=list('ABC'), default='B')
    p.add_argument('--device', default='0')
    p.add_argument('--batch', type=int, default=2, help='short verification only; formal batch remains16')
    p.add_argument('--warmup', type=int, default=30)
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--weights')
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--output')
    p.add_argument('--approve-c-after-b', action='store_true', help='explicit decision after examining B val result')
    args = p.parse_args()
    cfg, settings, recipe = load_experiment(args.config, args.variant, args.device)
    output = Path(args.output) if args.output else ROOT / 'reports/p5_reallocation' / cfg['dataset']
    if args.action == 'audit':
        audit(cfg, settings, output, args.device, args.warmup, args.repeats)
    elif args.action == 'verify':
        if args.variant == 'A':
            raise ValueError('A is reused, verify B or C')
        verify(cfg, settings, args.variant, args.batch, output)
    elif args.action == 'eval':
        evaluate(cfg, settings, args.variant, args.weights, args.split, args.device, output)
    else:
        if args.variant == 'A':
            raise ValueError('Reuse existing A, do not retrain')
        budget = json.loads((output / 'budget.json').read_text(encoding='utf-8'))
        if args.variant == 'C' and (not budget['C_budget_pass'] or not args.approve_c_after_b):
            raise ValueError('C requires passing budget AND an explicit decision after B validation results')
        # Direct trainer entry avoids YOLO.train rebuilding a normally initialized temporary model.
        PairedScratchTrainer(overrides=settings).train()


if __name__ == '__main__':
    main()
