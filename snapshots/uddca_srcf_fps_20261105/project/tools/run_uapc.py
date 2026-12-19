"""UAPC-only experiment entry: train, short verification, test, and matched cost measurement."""
from __future__ import annotations

import argparse
import csv
import json
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

# Reuse existing recipe, fixed-image preview and measurement utilities, not UnitModule networks.
from train_unitmodule import (ROOT, YOLO, DetectionModel, DetectionTrainer, DetectionValidator,
                              audit_baseline, fixed_manifest, init_seeds, load_checkpoint,
                              load_experiment, norm, save_previews, tensor_stats, torch, write_json)
from summarize_unitmodule import evaluate, profile, resolve_checkpoint, summarize
from ultralytics.nn.modules.uapc import UAPC
from ultralytics.utils.torch_utils import initialize_weights


def validate_settings(settings, model):
    assert settings["pretrained"] is False and settings["resume"] is False
    assert getattr(model, "unit_module", None) is None
    assert not (model.yaml.get("fps", {}) or {}).get("enabled", False)
    assert not (model.yaml.get("cdpa", {}) or {}).get("enabled", False)
    assert not (model.yaml.get("high_iou", {}) or {}).get("enabled", False)
    assert settings.get("cls_loss_type", "bce") == "bce"


def short_verify(cfg, settings, batch_size):
    settings = dict(settings, name=cfg.get("smoke_name", cfg["dataset"] + "_uapc_smoke"),
                    batch=batch_size, workers=0, plots=False)
    trainer = DetectionTrainer(overrides=settings)
    trainer.setup_model()
    trainer.model.to(trainer.device)
    trainer.set_model_attributes()
    model, out = trainer.model, trainer.save_dir
    validate_settings(settings, model)
    uapc = model.uapc
    assert torch.count_nonzero(uapc.predictor[-1].weight) == 0
    assert torch.count_nonzero(uapc.predictor[-1].bias) == 0
    # The project initializer must leave the zero head intact, even if called again.
    initialized_copy = deepcopy(uapc)
    initialize_weights(initialized_copy)
    assert torch.count_nonzero(initialized_copy.predictor[-1].weight) == 0
    assert torch.count_nonzero(initialized_copy.predictor[-1].bias) == 0
    del initialized_copy
    pixels = torch.rand(3, 3, 40, 64, device=trainer.device)
    pixels[0].zero_()
    pixels[1].fill_(1)
    pixels[2, :, 0, :4] = torch.tensor([0, 1e-9, 1e-7, 1e-6], device=trainer.device)
    uapc.eval()
    with torch.no_grad():
        identity_output = uapc(pixels)
    torch.testing.assert_close(identity_output, pixels, rtol=1e-6, atol=1e-6)
    assert torch.equal(identity_output[0], pixels[0]) and torch.equal(identity_output[1], pixels[1])
    # Ablation switches retain all 5 predictor outputs and exactly neutral parameter values.
    switches = deepcopy(uapc)
    switches.color_enabled = switches.gamma_enabled = switches.contrast_enabled = False
    with torch.no_grad():
        switches.predictor[-1].bias.copy_(torch.tensor([2., -3., 1., -2., 3.], device=trainer.device))
        g, gamma, alpha = switches.parameters_for_image(pixels)
        torch.testing.assert_close(switches(pixels), pixels, rtol=1e-6, atol=1e-6)
    assert torch.equal(g, torch.ones_like(g)) and torch.equal(gamma, torch.ones_like(gamma))
    assert torch.equal(alpha, torch.zeros_like(alpha)) and switches.predictor[-1].out_features == 5
    del switches

    init_seeds(42)
    a = DetectionModel(str(ROOT / cfg["model_a"]), nc=trainer.data["nc"], verbose=False)
    init_seeds(42)
    b = DetectionModel(settings["model"], nc=trainer.data["nc"], verbose=False)
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert torch.equal(a.stride, b.stride)
    del a
    source, _ = load_checkpoint(ROOT / cfg["baseline_checkpoint"], device="cpu", fuse=False)
    b.load(source)
    transfer = b.weight_load_report
    assert all(transfer[k]["loaded"] == transfer[k]["total"] for k in ("backbone", "head"))
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in source.float().state_dict().items() if k.startswith("model."))
    del b, source
    # Also check stock pretrained transfer against the exact same baseline architecture.
    pretrained = ROOT / "yolo11n.pt"
    stock_report = None
    if pretrained.exists():
        source, _ = load_checkpoint(pretrained, device="cpu", fuse=False)
        a = DetectionModel(str(ROOT / cfg["model_a"]), nc=trainer.data["nc"], verbose=False)
        b = DetectionModel(settings["model"], nc=trainer.data["nc"], verbose=False)
        a.load(source, verbose=False)
        b.load(source, verbose=False)
        keys = [k for k, v in source.state_dict().items() if k in a.state_dict() and v.shape == a.state_dict()[k].shape]
        assert all(torch.equal(a.state_dict()[k], b.state_dict()[k]) for k in keys)
        stock_report = dict(matched_detector_items=len(keys), unchanged_by_frontend=True)
        del a, b, source

    for name, p in model.named_parameters():
        if ".dfl" in name:
            p.requires_grad_(False)
    train_loader = trainer.get_dataloader(trainer.data["train"], batch_size, rank=-1, mode="train")
    val_loader = trainer.get_dataloader(trainer.data["val"], batch_size, rank=-1, mode="val")
    transforms = [type(t).__name__ for t in train_loader.dataset.transforms.transforms]
    assert "UnderwaterColorRandomTransfer" not in transforms
    trainer.test_loader = val_loader
    validator = trainer.get_validator()
    assert trainer.loss_names == ("box_loss", "cls_loss", "dfl_loss")
    optimizer = trainer.build_optimizer(model, name=trainer.args.optimizer, lr=trainer.args.lr0,
                                        momentum=trainer.args.momentum, decay=trainer.args.weight_decay)
    ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert all(id(p) in ids for p in uapc.parameters()) and not optimizer.state
    raw_batch = next(iter(train_loader))
    batch = trainer.preprocess_batch(raw_batch)
    model.train()
    uapc.reset_parameter_stats()
    calls = []
    handle = uapc.register_forward_hook(lambda module, args, output: calls.append(list(output.shape)))
    before = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    amp = trainer.device.type == "cuda" and trainer.args.amp
    with torch.autocast(device_type=trainer.device.type, enabled=amp):
        objective, items = model(batch)
    assert len(calls) == 1 and calls[0] == list(batch["img"].shape)
    assert objective.numel() == 3 and items.numel() == 3
    assert model.criterion.cls_loss_type == "bce" and not model.criterion.fps_enabled
    assert not model.criterion.cdpa_enabled and not model.criterion.high_iou_enabled
    assert type(model.criterion.assigner).__name__ == "TaskAlignedAssigner"
    assert torch.isfinite(objective).all()
    objective.sum().backward()
    first_head_gradient = norm(p.grad for p in uapc.predictor[-1].parameters())
    first_upstream_gradient = norm(p.grad for p in uapc.predictor[:-1].parameters())
    assert first_head_gradient > 0 and first_upstream_gradient == 0
    operation_gradients = {
        "color": norm([uapc.predictor[-1].weight.grad[:3], uapc.predictor[-1].bias.grad[:3]]),
        "gamma": norm([uapc.predictor[-1].weight.grad[3:4], uapc.predictor[-1].bias.grad[3:4]]),
        "contrast": norm([uapc.predictor[-1].weight.grad[4:5], uapc.predictor[-1].bias.grad[4:5]]),
    }
    if not uapc.color_enabled:
        assert operation_gradients["color"] == 0
        assert operation_gradients["gamma"] > 0 and operation_gradients["contrast"] > 0
    group_stats = [dict(group=g["param_group"], lr=g["lr"],
                        gradient_l2=norm(p.grad for p in g["params"])) for g in optimizer.param_groups]
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    updates = {}
    for prefix in ("uapc.", "model."):
        keys = [k for k in before if k.startswith(prefix)]
        updates[prefix] = norm(dict(model.named_parameters())[k].detach() - before[k] for k in keys) / max(norm(before[k] for k in keys), 1e-12)
    del before
    optimizer.zero_grad()
    calls.clear()
    with torch.autocast(device_type=trainer.device.type, enabled=amp):
        second_objective, _ = model(batch)
    second_objective.sum().backward()
    upstream_gradients = {k: norm(p.grad for p in layer.parameters()) for k, layer in uapc.predictor.named_children()
                          if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear))}
    assert len(calls) == 1 and all(v > 0 for v in upstream_gradients.values())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.zero_grad()
    color_bypass = None
    if not uapc.color_enabled:
        # Capture the operand immediately entering Gamma's numerical clamp_min,
        # and count clamp calls inside the real UAPC forward (only final clamp remains).
        gamma_inputs, clamp_calls = [], []
        clamp_min, clamp = torch.Tensor.clamp_min, torch.Tensor.clamp
        def capture_gamma_input(value, *args, **kwargs):
            gamma_inputs.append(value.detach().clone())
            return clamp_min(value, *args, **kwargs)
        def capture_clamp(value, *args, **kwargs):
            clamp_calls.append(1)
            return clamp(value, *args, **kwargs)
        with torch.no_grad(), patch.object(torch.Tensor, "clamp_min", capture_gamma_input), \
                patch.object(torch.Tensor, "clamp", capture_clamp):
            train_output = uapc(batch["img"])
        assert torch.equal(gamma_inputs[0], batch["img"].float()) and len(clamp_calls) == 1
        with torch.no_grad():
            gain, gamma, alpha = uapc.parameters_for_image(batch["img"])
            uapc.eval()
            eval_output = uapc(batch["img"])
            uapc.train()
        assert torch.equal(train_output, eval_output)
        assert torch.equal(gain, torch.ones_like(gain))
        color_bypass = dict(gain_exactly_one=True, gamma_input_exactly_original=True,
            color_multiply_and_clamp_bypassed=True, clamp_calls=len(clamp_calls),
            train_eval_max_abs_diff=0.0,
            gamma_after_update=gamma.flatten().cpu().tolist(), alpha_after_update=alpha.flatten().cpu().tolist())
    logged_stats = uapc.parameter_stats()
    trainer.epoch, trainer.train_time_start = 0, time.time()
    trainer.csv = out / "short_metrics.csv"
    trainer.save_metrics(trainer.label_loss_items(items))
    logged_row = list(csv.DictReader(trainer.csv.open(encoding="utf-8-sig")))[0]
    assert all(k in logged_row for k in logged_stats)
    assert float(uapc.image_count) == 0

    model.eval()
    raw_val = next(iter(val_loader))
    raw_val_uint8 = raw_val["img"].clone()  # trainer.preprocess_batch mutates the batch dictionary.
    val_batch = trainer.preprocess_batch(raw_val)
    calls.clear()
    with torch.no_grad():
        predictions = model(val_batch["img"])
        assert len(calls) == 1
        enhanced, _ = model.enhance(val_batch["img"])
        manual = super(DetectionModel, model)._predict_once(enhanced)
        assert torch.equal(predictions[0], manual[0])
        calls.clear()
        val_loss, val_items = model.loss(val_batch, predictions)
        assert not calls and val_items.numel() == 3 and torch.isfinite(val_loss).all()
    handle.remove()
    saved = deepcopy(model).cpu().float().eval()
    saved.criterion = None
    checkpoint = out / "short_roundtrip.pt"
    torch.save(dict(model=saved, train_args=vars(trainer.args), epoch=-1), checkpoint)
    restored = YOLO(str(checkpoint)).model.to(trainer.device).float().eval()
    with torch.no_grad():
        restored_enhanced, _ = restored.enhance(val_batch["img"])
        restored_predictions = restored(val_batch["img"])
    assert torch.equal(enhanced, restored_enhanced) and torch.equal(predictions[0], restored_predictions[0])
    assert restored.yaml["input_processor"] == "uapc"
    assert all(torch.equal(v, restored.uapc.state_dict()[k]) for k, v in model.uapc.state_dict().items())
    assert restored.uapc.color_enabled == uapc.color_enabled
    assert restored.uapc.gamma_enabled == uapc.gamma_enabled and restored.uapc.contrast_enabled == uapc.contrast_enabled
    # Both val and test use this same normalized tensor/model entry. Exclude warmup.
    from ultralytics.nn.autobackend import AutoBackend
    path_outputs = {}
    path_calls = {}
    for split in ("val", "test"):
        backend = AutoBackend(model=deepcopy(restored), device=trainer.device, fp16=False, fuse=False)
        v = DetectionValidator(args={"data": settings["data"], "split": split, "plots": False},
                               save_dir=out / (split + "_entry"))
        v.device, v.args.half = trainer.device, False
        normalized = v.preprocess({"img": raw_val_uint8.clone()})["img"]
        outputs = []
        hook = backend.model.uapc.register_forward_hook(lambda m,a,o: outputs.append(o.detach().clone()))
        with torch.no_grad():
            backend(normalized)
        hook.remove()
        assert len(outputs) == 1
        path_outputs[split], path_calls[split] = outputs[0], len(outputs)
        del backend
    assert torch.equal(path_outputs["val"], path_outputs["test"])
    assert torch.equal(path_outputs["val"], enhanced)
    api = YOLO(str(checkpoint))
    api_outputs = api.predict(source=val_batch["img"], device=settings["device"], imgsz=640, verbose=False, save=False)
    assert len(api_outputs) == batch_size
    manifest = fixed_manifest(val_loader.dataset, cfg)
    save_previews(restored, manifest, out / "previews")
    report = dict(dataset=cfg["dataset"], initialization_identity_max_abs=float((identity_output-pixels).abs().max()),
                  black_white_exact=True, all_operations_disabled_neutral=True, zero_head_survives_initialization=True,
                  same_detector_initialization=True, detector_transfer=transfer, stock_pretrained_transfer=stock_report,
                  train_files=raw_batch["im_file"], val_files=raw_val["im_file"], train_shape=list(batch["img"].shape),
                  val_shape=list(val_batch["img"].shape), losses=dict(zip(trainer.loss_names, items.detach().cpu().tolist())),
                  first_head_gradient_l2=first_head_gradient, first_upstream_gradient_l2=first_upstream_gradient,
                  after_one_update_layer_gradient_l2=upstream_gradients, optimizer_groups=group_stats,
                  operation_gradient_l2=operation_gradients, color_bypass=color_bypass,
                  val_test_frontend_calls=path_calls, val_test_frontend_max_abs_diff=0.0,
                  relative_update_l2=updates, parameter_mean_logging=logged_stats,
                  validation_once=True, validation_loss_does_not_reprocess=True, exact_roundtrip=True,
                  standard_predict_passed=True, train_transforms=transforms, input=tensor_stats(val_batch["img"]),
                  output=tensor_stats(enhanced), diagnostic_note="One clipped SGD update at recipe lr0; no epoch loop or scheduler advancement")
    write_json(out / "verification.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def train(cfg, settings):
    validate = YOLO(settings.pop("model"))
    validate_settings(settings, validate.model)

    def initialized(trainer):
        trainer.model.uapc.reset_parameter_stats()
        write_json(trainer.save_dir / "initialization.json", dict(detector="scratch; pretrained=false; no checkpoint loaded",
                   uapc="project Conv/Linear initialization; last Linear weight/bias zero", recipe=cfg["baseline_recipe"]))
        save_previews(trainer.model, fixed_manifest(trainer.test_loader.dataset, cfg), trainer.save_dir / "previews_initial")

    def finished(trainer):
        rows = list(csv.DictReader(trainer.csv.open(encoding="utf-8-sig")))
        write_json(trainer.save_dir / "completion.json", dict(actual_epochs=len(rows), requested_epochs=300,
                   early_stopped=len(rows)<300, selection="unchanged validation fitness; test excluded"))
        if trainer.best.exists():
            best = YOLO(str(trainer.best)).model.to(trainer.device).float().eval()
            save_previews(best, fixed_manifest(trainer.test_loader.dataset, cfg), trainer.save_dir / "previews_best")

    validate.add_callback("on_pretrain_routine_end", initialized)
    validate.add_callback("on_train_end", finished)
    validate.train(**settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "train", "profile", "test", "summary"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--variant", choices=("A", "B"), default="B")
    parser.add_argument("--checkpoint")
    parser.add_argument("--smoke-batch", type=int, default=2)
    args = parser.parse_args()
    cfg, settings, recipe = load_experiment(args.config, args.variant, args.device)
    settings.update(cfg.get("train_overrides", {}))
    settings["cls_loss_type"] = "bce"
    output = ROOT / cfg.get("report_dir", "reports/uapc_work3/" + cfg["dataset"])
    output.mkdir(parents=True, exist_ok=True)
    if args.mode == "verify":
        assert args.variant == "B"
        short_verify(cfg, settings, args.smoke_batch)
    elif args.mode == "train":
        if args.variant == "A":
            write_json(output / "A_reuse.json", audit_baseline(cfg, recipe))
        else:
            train(cfg, settings)
    elif args.mode == "profile":
        # Fresh A/B, same seed and detector tensors, never trained checkpoint vs random predictor.
        if args.checkpoint:
            raise ValueError("Use the existing summary tool for checkpoint profiling; this A/B command compares fresh models.")
        report = profile(cfg, settings, None, args.device, output, args.variant, 30, 100, fresh=True)
        baseline_file = output / "A_performance.json"
        if args.variant == "B" and baseline_file.exists():
            baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
            assert report["detector_state_sha256"] == baseline["detector_state_sha256"]
            increment = report["GFLOPs_640"] - baseline["GFLOPs_640"]
            report.update(GFLOPs_increment=increment, GFLOPs_increment_percent=100*increment/baseline["GFLOPs_640"],
                          within_five_percent=increment <= 0.05*baseline["GFLOPs_640"])
            write_json(output / "B_performance.json", report)
        print(json.dumps(report, indent=2))
    elif args.mode == "test":
        checkpoint = resolve_checkpoint(cfg, args.variant, args.checkpoint)
        print(json.dumps(evaluate(cfg, settings, checkpoint, args.device, output, args.variant), indent=2))
    else:
        summarize(cfg, output)


if __name__ == "__main__":
    main()
