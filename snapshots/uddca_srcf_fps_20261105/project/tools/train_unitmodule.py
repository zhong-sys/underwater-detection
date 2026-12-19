"""UnitModule A/B training preparation and real-batch integration verification."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.modules.unitmodule import AUX_NAMES
from ultralytics.nn.tasks import DetectionModel, load_checkpoint
from ultralytics.utils.torch_utils import init_seeds


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def load_experiment(path, variant="B", device="0"):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    recipe = yaml.safe_load((ROOT / cfg["baseline_recipe"]).read_text(encoding="utf-8"))
    expected = dict(epochs=300, batch=16, imgsz=640, seed=42, optimizer="SGD", pretrained=False)
    for key, value in expected.items():
        if recipe[key] != value:
            raise ValueError(f"Baseline {key}={recipe[key]!r}, expected {value!r}; audit recipe before use.")
    settings = dict(recipe)
    for key in ("task", "mode", "model", "save_dir"):
        settings.pop(key, None)
    settings.update(model=str(ROOT / cfg[f"model_{variant.lower()}"]), device=device,
                    project=str(ROOT / cfg["project"]), name=cfg[f"name_{variant.lower()}"],
                    exist_ok=False, resume=False)
    return cfg, settings, recipe


def audit_baseline(cfg, recipe):
    """Reuse A only after comparing saved settings and the checkpoint's detector graph."""
    checkpoint = ROOT / cfg["baseline_checkpoint"]
    if not checkpoint.is_file():
        return {"reusable": False, "reason": "Checkpoint missing", "checkpoint": str(checkpoint)}
    model, ckpt = load_checkpoint(checkpoint, device="cpu", fuse=False)
    expected = yaml.safe_load((ROOT / cfg["model_a"]).read_text(encoding="utf-8"))
    graph_keys = ("backbone", "head", "scales")
    if any(model.yaml.get(k) != expected.get(k) for k in graph_keys):
        raise ValueError("A checkpoint graph differs from the current UDDCA+SRCF graph.")
    if (model.yaml.get("fps", {}) or {}).get("enabled", False):
        raise ValueError("Existing A enables FPS.")
    if getattr(model, "unit_module", None) is not None:
        raise ValueError("Existing A already contains a frontend.")
    saved = ckpt.get("train_args", {})
    def equivalent(key, a, b):
        if key in {"data", "project"} and isinstance(a, str) and isinstance(b, str):
            return Path(a).resolve() == Path(b).resolve()
        return a == b

    differences = {k: (v, saved.get(k)) for k, v in recipe.items()
                   if k not in {"save_dir", "model"} and k in saved and not equivalent(k, saved[k], v)}
    if differences:
        raise ValueError(f"A checkpoint/settings mismatch: {differences}")
    # Missing keys in older checkpoints are not silently accepted as strict matches.
    required = ("data", "epochs", "batch", "imgsz", "seed", "optimizer", "pretrained", "lr0",
                "lrf", "momentum", "weight_decay", "patience", "hsv_h", "hsv_s", "hsv_v", "mosaic")
    if any(k not in saved for k in required):
        raise ValueError("A checkpoint lacks required training metadata for strict reuse.")
    results = checkpoint.parent.parent / "results.csv"
    rows = list(csv.DictReader(results.open(encoding="utf-8-sig")))
    return {"reusable": True, "checkpoint": str(checkpoint), "actual_epochs": len(rows),
            "recipe": cfg["baseline_recipe"], "test_record": cfg["baseline_test_record"],
            "initialization": "scratch; pretrained=false; no detector checkpoint loaded",
            "graph_match": True, "settings_match": True, "fps": False}


def tensor_stats(x):
    x = x.detach().float()
    return {"shape": list(x.shape), "mean": x.mean().item(), "std": x.std().item(),
            "min": x.min().item(), "max": x.max().item()}


def norm(values):
    return sum(float(x.detach().float().square().sum()) for x in values if x is not None) ** 0.5


def fixed_manifest(dataset, cfg):
    path = ROOT / "reports/unitmodule_work3" / cfg["dataset"] / "fixed_val_images.json"
    chosen = sorted(dataset.im_files)[:4]
    manifest = [{"path": str(p), "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()} for p in chosen]
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Fixed validation preview manifest changed; audit the data split.")
    if not path.exists():
        write_json(path, manifest)
    return manifest


@torch.no_grad()
def save_previews(model, manifest, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    previous = model.training
    model.eval()
    parameter = next(model.parameters())
    summaries = []
    for i, item in enumerate(manifest):
        original = cv2.imread(item["path"])
        if original is None:
            raise FileNotFoundError(item["path"])
        image = LetterBox((640, 640), auto=False)(image=original)
        rgb = torch.from_numpy(np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1)))
        rgb = rgb.unsqueeze(0).to(parameter.device, dtype=parameter.dtype) / 255
        enhanced, _ = model.enhance(rgb)
        processed = (enhanced[0].float().clamp(0, 1).cpu().permute(1, 2, 0).numpy()[..., ::-1] * 255).round().astype(np.uint8)
        cv2.imwrite(str(output / f"{i:02d}_{Path(item['path']).stem}_original_enhanced.jpg"),
                    np.concatenate((image, processed), axis=1))
        summaries.append({**item, "input_rgb": tensor_stats(rgb), "output_rgb": tensor_stats(enhanced)})
    write_json(output / "preview_manifest.json", summaries)
    model.train(previous)


def verify(cfg, settings, recipe, batch_size, variant="B"):
    """One diagnostic update; never starts the epoch training loop."""
    settings = dict(settings)
    smoke_name = cfg["dataset"] + ("_C_smoke" if variant == "C" else "_smoke")
    settings.update(name=cfg.get("smoke_name", smoke_name), batch=batch_size, workers=0, plots=False)
    trainer = DetectionTrainer(overrides=settings)
    trainer.setup_model()
    trainer.model.to(trainer.device)
    trainer.set_model_attributes()
    model = trainer.model
    out = trainer.save_dir
    init_seeds(recipe["seed"])
    a = DetectionModel(str(ROOT / cfg["model_a"]), nc=trainer.data["nc"], verbose=False)
    init_seeds(recipe["seed"])
    b = DetectionModel(settings["model"], nc=trainer.data["nc"], verbose=False)
    same_init = all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert same_init, "A/B detector initialization differs"
    del a, b

    # Test transfer on an isolated model; B used below remains freshly initialized.
    transfer = DetectionModel(settings["model"], nc=trainer.data["nc"], verbose=False)
    source, _ = load_checkpoint(ROOT / cfg["baseline_checkpoint"], device="cpu", fuse=False)
    transfer.load(source)
    transferred = transfer.weight_load_report
    assert all(transferred[k]["loaded"] == transferred[k]["total"] for k in ("backbone", "head"))
    assert all(torch.equal(v, transfer.state_dict()[k]) for k, v in source.float().state_dict().items()
               if k.startswith("model."))
    del transfer, source

    for name, p in model.named_parameters():
        if ".dfl" in name:
            p.requires_grad_(False)  # existing trainer's fixed DFL projection
    train_loader = trainer.get_dataloader(trainer.data["train"], batch_size, rank=-1, mode="train")
    val_loader = trainer.get_dataloader(trainer.data["val"], batch_size, rank=-1, mode="val")
    trainer.test_loader = val_loader
    validator = trainer.get_validator()
    manifest = fixed_manifest(val_loader.dataset, cfg)
    transforms_before = [type(t).__name__ for t in train_loader.dataset.transforms.transforms]
    assert "UnderwaterColorRandomTransfer" in transforms_before
    before = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    optimizer = trainer.build_optimizer(model, name=trainer.args.optimizer, lr=trainer.args.lr0,
                                        momentum=trainer.args.momentum, decay=trainer.args.weight_decay)
    optimizer_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert all(id(p) in optimizer_ids for p in model.unit_module.parameters())
    assert not optimizer.state
    raw_batch = next(iter(train_loader))
    batch = trainer.preprocess_batch(raw_batch)
    # Audit every convolution's input: C must keep all front-end convolutions on small images/features.
    conv_shapes = {}
    def record_shape(name):
        def hook(module, inputs):
            conv_shapes.setdefault(name, list(inputs[0].shape))
        return hook

    handles = [module.register_forward_pre_hook(record_shape(name))
               for name, module in model.unit_module.named_modules() if isinstance(module, torch.nn.Conv2d)]
    model.train()
    use_amp = bool(trainer.args.amp and trainer.device.type == "cuda")
    with torch.autocast(device_type=trainer.device.type, enabled=use_amp):
        objective, items = model(batch)
    for handle in handles:
        handle.remove()
    pred_scale = getattr(model.unit_module, "unit_pred_scale", 1.0)
    assert all(shape[-2] <= batch["img"].shape[-2] * pred_scale and
               shape[-1] <= batch["img"].shape[-1] * pred_scale for shape in conv_shapes.values())
    assert not model.criterion.fps_enabled
    assert objective.numel() == 8 and items.numel() == 9
    assert torch.isfinite(objective).all()
    parameters = list(model.unit_module.unit_backbone.parameters())
    det_grads = torch.autograd.grad(objective[:3].sum(), parameters, retain_graph=True, allow_unused=True)
    det_gradient_norm = norm(det_grads)
    assert det_gradient_norm > 0, "Detector loss has no gradient into UnitModule"
    objective.sum().backward()
    gradient_norms = {}
    update_norms = {}
    for prefix in ("unit_module.unit_backbone", "unit_module.t_head", "unit_module.loss_acc", "model."):
        params = [p for k, p in model.named_parameters() if k.startswith(prefix) and p.requires_grad]
        gradient_norms[prefix] = norm(p.grad for p in params)
        assert gradient_norms[prefix] > 0
        assert all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
    group_stats = [{"group": g["param_group"], "lr": g["lr"], "weight_decay": g.get("weight_decay", 0),
                    "gradient_norm": norm(p.grad for p in g["params"])} for g in optimizer.param_groups]
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    for prefix in gradient_norms:
        keys = [k for k in before if k.startswith(prefix)]
        delta = norm(dict(model.named_parameters())[k].detach() - before[k] for k in keys)
        update_norms[prefix] = {"l2": delta, "relative_l2": delta / max(norm(before[k] for k in keys), 1e-12)}
    optimizer.zero_grad()
    del before

    raw_val = next(iter(val_loader))
    validator.device = trainer.device
    validator.data = trainer.data
    validator.stride = 32
    validator.init_metrics(model)
    val_batch = validator.preprocess(raw_val)
    model.eval()
    with torch.no_grad():
        enhanced, eval_aux = model.enhance(val_batch["img"])
        unit_input = val_batch["img"][:, [2, 1, 0]]
        t_native, a_native = model.unit_module._forward(unit_input)
        restored_t = model.unit_module._restore_parameter(t_native.clamp_min(model.unit_module.t_min), unit_input)
        expected_enhanced = model.unit_module.denoise(unit_input, restored_t, a_native).clamp(0, 1)[:, [2, 1, 0]]
        assert torch.equal(enhanced, expected_enhanced), "Restoration must use the original-resolution input"
        assert enhanced.shape == val_batch["img"].shape
        assert a_native.shape == (batch_size, 3, 1, 1)
        predictions = model(val_batch["img"])
        manual = super(DetectionModel, model)._predict_once(enhanced)
        assert torch.equal(predictions[0], manual[0]), "Validation frontend applied inconsistently"
        val_objective, val_items = model.loss(val_batch, predictions)
        assert val_items.numel() == 9 and torch.isfinite(val_objective).all()
        assert not eval_aux
        # NMS converts xywh to xyxy in-place; retain raw predictions for round-trip comparison.
        postprocessed = validator.postprocess((predictions[0].clone(), predictions[1]))
        validator.update_metrics(postprocessed, val_batch)
    # FP32 checkpoint for exact round-trip check; never used as formal B initialization.
    saved_model = deepcopy(model).cpu().float().eval()
    saved_model.criterion = None
    checkpoint = out / "smoke_roundtrip.pt"
    torch.save({"model": saved_model, "train_args": vars(trainer.args), "epoch": -1}, checkpoint)
    reloaded = YOLO(str(checkpoint)).model.to(trainer.device).float().eval()
    with torch.no_grad():
        roundtrip_enhanced, _ = reloaded.enhance(val_batch["img"])
        roundtrip_pred = reloaded(val_batch["img"])
    enhancement_delta = float((enhanced - roundtrip_enhanced).abs().max())
    prediction_delta = float((predictions[0] - roundtrip_pred[0]).abs().max())
    print(f"Roundtrip maximum differences: enhancement={enhancement_delta}, detection={prediction_delta}", flush=True)
    torch.testing.assert_close(enhanced, roundtrip_enhanced, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(predictions[0], roundtrip_pred[0], rtol=1e-5, atol=1e-4)
    # Exercise standard predict/AutoBackend path after save/load too.
    prediction_api = YOLO(str(checkpoint))
    result = prediction_api.predict(source=val_batch["img"], device=trainer.args.device,
                                    imgsz=640, verbose=False, save=False)
    assert len(result) == val_batch["img"].shape[0]
    save_previews(reloaded, manifest, out / "previews")
    train_loader.dataset.close_mosaic(deepcopy(trainer.args))
    transforms_after = [type(t).__name__ for t in train_loader.dataset.transforms.transforms]
    assert "UnderwaterColorRandomTransfer" in transforms_after
    report = dict(dataset=cfg["dataset"], variant=variant, real_train_files=raw_batch["im_file"],
                  real_val_files=raw_val["im_file"], batch=batch_size, imgsz=640, amp_forward=use_amp,
                  same_detector_initialization=same_init, detector_transfer=transferred,
                  unit_pred_scale=pred_scale, frontend_convolution_input_shapes=conv_shapes,
                  native_t_shape=list(t_native.shape), global_a_shape=list(a_native.shape),
                  restored_t_shape=list(restored_t.shape), full_resolution_restoration_verified=True,
                  initialization="fresh detector + official fresh frontend; A checkpoint used only on isolated transfer probe",
                  losses=dict(zip(trainer.loss_names, items.detach().cpu().tolist())),
                  total_equals_detector_plus_aux=bool(torch.allclose(objective.sum(), items[-1])),
                  detector_only_frontend_gradient_norm=det_gradient_norm, gradient_norms=gradient_norms,
                  optimizer_groups=group_stats, update_norms=update_norms,
                  diagnostic_update="One clipped SGD update at recipe lr0; scheduler/warmup not advanced. Not a formal training step.",
                  validation_shape=list(predictions[0].shape), validation_loss_items=val_items.cpu().tolist(),
                  enhancement_roundtrip_max_abs=enhancement_delta, detection_roundtrip_max_abs=prediction_delta,
                  exact_enhancement_roundtrip=torch.equal(enhanced, roundtrip_enhanced),
                  exact_detection_roundtrip=torch.equal(predictions[0], roundtrip_pred[0]),
                  standard_predict_passed=True, train_transforms=transforms_before,
                  after_close_mosaic=transforms_after, input_stats=tensor_stats(val_batch["img"]),
                  enhanced_stats=tensor_stats(enhanced), torch=torch.__version__,
                  device=torch.cuda.get_device_name(trainer.device) if trainer.device.type == "cuda" else "cpu")
    write_json(out / "verification.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print(f"Verification: {out / 'verification.json'}", flush=True)


def train(cfg, settings, recipe, variant):
    audit = audit_baseline(cfg, recipe)
    if variant == "A" and audit["reusable"]:
        path = ROOT / "reports/unitmodule_work3" / cfg["dataset"] / "A_reuse.json"
        write_json(path, audit)
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        print(f"A reused; no duplicate training. Record: {path}")
        return
    model_path = settings.pop("model")
    model = YOLO(model_path)

    def initialized(trainer):
        initial = {"detector": "scratch; pretrained=false; zero checkpoint tensors loaded",
                   "frontend": "official ConvModule MSRA + GN defaults; auxiliary raw Conv/Linear PyTorch defaults",
                   "recipe": cfg["baseline_recipe"], "commit": cfg["official_commit"], "A_audit": audit}
        initial["unit_pred_scale"] = getattr(getattr(trainer.model, "unit_module", None), "unit_pred_scale", None)
        write_json(trainer.save_dir / "initialization.json", initial)
        print(json.dumps(initial, indent=2, ensure_ascii=False), flush=True)
        if variant in {"B", "C"}:
            ids = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
            assert all(id(p) in ids for p in trainer.model.unit_module.parameters())
            manifest = fixed_manifest(trainer.test_loader.dataset, cfg)
            save_previews(trainer.model, manifest, trainer.save_dir / "previews_initial")

    def finished(trainer):
        rows = list(csv.DictReader(trainer.csv.open(encoding="utf-8-sig")))
        write_json(trainer.save_dir / "completion.json", {"actual_epochs": len(rows), "requested_epochs": 300,
                   "early_stopped": len(rows) < 300, "best_checkpoint": str(trainer.best),
                   "selection": "unchanged Ultralytics validation fitness; test excluded"})
        if variant in {"B", "C"} and trainer.best.exists():
            best = YOLO(str(trainer.best)).model.to(trainer.device).float().eval()
            save_previews(best, fixed_manifest(trainer.test_loader.dataset, cfg), trainer.save_dir / "previews_best")

    model.add_callback("on_pretrain_routine_end", initialized)
    model.add_callback("on_train_end", finished)
    model.train(**settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "verify", "audit"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--variant", choices=("A", "B", "C"), default="B")
    parser.add_argument("--device", default="0")
    parser.add_argument("--smoke-batch", type=int, default=2)
    args = parser.parse_args()
    cfg, settings, recipe = load_experiment(args.config, args.variant, args.device)
    if args.mode == "audit":
        audit = audit_baseline(cfg, recipe)
        write_json(ROOT / "reports/unitmodule_work3" / cfg["dataset"] / "A_reuse.json", audit)
        print(json.dumps(audit, indent=2, ensure_ascii=False))
    elif args.mode == "verify":
        if args.variant not in {"B", "C"}:
            raise ValueError("Integration verification requires variant B or C.")
        verify(cfg, settings, recipe, args.smoke_batch, args.variant)
    else:
        train(cfg, settings, recipe, args.variant)


if __name__ == "__main__":
    main()
