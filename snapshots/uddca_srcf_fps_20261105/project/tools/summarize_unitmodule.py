"""Test-set metrics, full-model 640 FLOPs/latency, and A/B result tables."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

from train_unitmodule import ROOT, YOLO, DetectionModel, cv2, init_seeds, load_experiment, np, torch, write_json
from ultralytics.data.augment import LetterBox
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect import DetectionValidator


def resolve_checkpoint(cfg, variant, explicit):
    if explicit:
        return Path(explicit).resolve()
    if variant == "A":
        return ROOT / cfg["baseline_checkpoint"]
    return ROOT / cfg["project"] / cfg[f"name_{variant.lower()}"] / "weights/best.pt"


def training_metadata(checkpoint):
    path = checkpoint.parent.parent / "results.csv"
    if not path.exists():
        return {"actual_epochs": None, "note": "No training CSV (e.g. smoke checkpoint)"}
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    best_row = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    return {"actual_epochs": len(rows), "best_validation_epoch": int(float(best_row["epoch"])),
            "selection": "Existing validation fitness; test does not select weights", "results_csv": str(path)}


def evaluate(cfg, settings, checkpoint, device, output, variant):
    model = YOLO(str(checkpoint))
    metric = model.val(data=settings["data"], split="test", imgsz=640, batch=16, device=device,
                       workers=0, conf=0.001, iou=0.7, max_det=300, rect=True, half=False,
                       augment=False, plots=False, seed=42, project=str(output), name="test", exist_ok=False)
    box = metric.box
    classes = [{"class_id": int(c), "class_name": metric.names[int(c)],
                "P": float(box.p[i]), "R": float(box.r[i]),
                "AP50": float(box.ap50[i]), "AP50_95": float(box.ap[i])}
               for i, c in enumerate(box.ap_class_index)]
    report = {"dataset": cfg["dataset"], "variant": variant, "checkpoint": str(checkpoint),
              "P": float(box.mp), "R": float(box.mr), "mAP50": float(box.map50), "mAP50_95": float(box.map),
              "per_class": classes, "training": training_metadata(checkpoint),
              "protocol": "test;640;batch16;conf0.001;iou0.7;max_det300;rect=true;fp32;no TTA;seed42"}
    write_json(output / f"{variant}_test.json", report)
    return report


@torch.no_grad()
def profile(cfg, settings, checkpoint, device, output, variant, warmup, repeats, fresh=False):
    # Do not silently publish incomplete 0 GFLOPs when the profiler is unavailable.
    import thop
    from thop.vision.basic_hooks import count_normalization

    target = torch.device("cpu" if device == "cpu" else f"cuda:{device}")
    data = check_det_dataset(settings["data"])
    if fresh:
        init_seeds(settings["seed"])
        model = DetectionModel(settings["model"], nc=data["nc"], verbose=False).float().eval().to(target)
        model.names = data["names"]
    else:
        model = YOLO(str(checkpoint)).model.float().eval().to(target)
    detector_hash = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.startswith("model."):
            detector_hash.update(name.encode())
            detector_hash.update(value.cpu().contiguous().numpy().tobytes())
    all_parameters = sum(p.numel() for p in model.parameters())
    auxiliary_parameters = sum(p.numel() for k, p in model.named_parameters() if k.startswith("unit_module.loss_acc."))
    # Always benchmark the same lexically selected validation image, never a test statistic.
    manifest = ROOT / "reports/unitmodule_work3" / cfg["dataset"] / "fixed_val_images.json"
    if manifest.exists():
        image_path = json.loads(manifest.read_text(encoding="utf-8"))[0]["path"]
    else:
        folder = Path(data["val"])
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        image_path = str(files[0])
    image = LetterBox((640, 640), auto=False)(image=cv2.imread(image_path))
    image = np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1))
    x = torch.from_numpy(image).unsqueeze(0).to(target).float() / 255
    # Actual 640 shape, not a scaled 32x32 estimate; auxiliary branch is never executed in eval.
    macs, _ = thop.profile(deepcopy(model), inputs=(x,), verbose=False,
                            custom_ops={torch.nn.GroupNorm: count_normalization})
    unit = getattr(model, "unit_module", None)
    is_uapc = getattr(model, "uapc", None) is not None
    if is_uapc:
        unit = model.uapc
    frontend_input = x if is_uapc else x[:, [2, 1, 0]]
    frontend_macs = thop.profile(deepcopy(unit), inputs=(frontend_input,), verbose=False,
                                 custom_ops={torch.nn.GroupNorm: count_normalization})[0] if unit is not None else 0
    validator = DetectionValidator(args=dict(conf=0.001, iou=0.7, max_det=300, task="detect"))
    validator.end2end = model.end2end

    def synchronize():
        if target.type == "cuda":
            torch.cuda.synchronize(target)

    def measure(with_nms):
        times = []
        for i in range(warmup + repeats):
            synchronize()
            start = time.perf_counter()
            preds = model(x)
            if with_nms:
                validator.postprocess(preds)
            synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000)
        return {"mean_ms": float(np.mean(times)), "p50_ms": float(np.median(times)),
                "p95_ms": float(np.percentile(times, 95)), "std_ms": float(np.std(times)),
                "fps_from_mean": float(1000 / np.mean(times))}

    forward = measure(False)
    with_nms = measure(True)
    report = {"dataset": cfg["dataset"], "variant": variant, "checkpoint": None if fresh else str(checkpoint),
              "fresh_initialization": fresh, "detector_state_sha256": detector_hash.hexdigest(),
              "unit_pred_scale": getattr(unit, "unit_pred_scale", 1.0) if unit is not None else None,
              "input_processor": "uapc" if is_uapc else ("unitmodule" if unit is not None else "none"),
              "prediction_size": [128, 128] if is_uapc else None,
              "frontend_parameters": sum(p.numel() for p in unit.parameters()) if unit is not None else 0,
              "uapc_parameters": sum(p.numel() for p in unit.parameters()) if is_uapc else 0,
              "parameters_with_training_auxiliary": all_parameters,
              "parameters_inference": all_parameters - auxiliary_parameters,
              "training_only_parameters": auxiliary_parameters, "GFLOPs_640": float(macs * 2 / 1e9),
              "frontend_GFLOPs_640": float(frontend_macs * 2 / 1e9),
              "detector_GFLOPs_640": float((macs - frontend_macs) * 2 / 1e9),
              "within_7_80_GFLOPs_budget": bool(macs * 2 / 1e9 <= 7.80),
              "functional_input_resize_counted": False, "functional_parameter_upsample_counted": False,
              "functional_restoration_counted": False,
              "interpolation_counting": "THOP counts THead nn.Upsample; functional input resize and t-map upsample are not counted. All are included in latency.",
              "FLOPs_convention": "THOP 2*MACs, actual 1x3x640x640, explicit GroupNorm counting; unsupported functional pixel arithmetic not included",
              "batch": 1, "imgsz": 640, "precision": "FP32", "fused": False,
              "device": torch.cuda.get_device_name(target) if target.type == "cuda" else "cpu",
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "warmup": warmup, "repeats": repeats, "image": image_path,
              "frontend_and_detector_forward": forward, "frontend_detector_and_nms": with_nms,
              "timing_scope": "Device-resident RGB tensor -> raw detections / NMS detections. Includes frontend, decoder and synchronization; excludes disk, resize, host-to-device transfer.",
              "inference_branches": ("UnitBackbone + THead + parameter-free AHead + inversion/clamp; no fake image or ACC"
                                     if getattr(model, "unit_module", None) is not None else "Original detector only; no frontend")}
    report["training"] = {"actual_epochs": 0, "note": "Fresh initialization for matched A/B/C cost comparison"} if fresh else training_metadata(checkpoint)
    if is_uapc:
        report["unit_pred_scale"] = None
        report["interpolation_counting"] = "Functional 128x128 bilinear resize is not counted by THOP, but is included in latency."
        report["inference_branches"] = "128x128 5-parameter predictor + full-resolution RGB gain/gamma/contrast + detector"
        report["unprofiled_functional_ops"] = ["bilinear resize", "tanh", "centering of 3 log gains", "exp",
                                                "gain multiply", "clamp", "pow", "where", "luminance weighted sum",
                                                "cos", "divide", "contrast interpolation"]
    write_json(output / f"{variant}_performance.json", report)
    return report


def summarize(cfg, output):
    rows, class_rows = [], []
    variants = ("A", "B", "C") if "model_c" in cfg else ("A", "B")
    for variant in variants:
        test_path = output / f"{variant}_test.json"
        performance_path = output / f"{variant}_performance.json"
        if test_path.exists():
            test = json.loads(test_path.read_text(encoding="utf-8"))
        elif variant == "A" and (ROOT / cfg["baseline_test_record"]).exists():
            raw = json.loads((ROOT / cfg["baseline_test_record"]).read_text(encoding="utf-8"))
            test = dict(P=raw["precision"], R=raw["recall"], mAP50=raw["AP50"], mAP50_95=raw["mAP50_95"],
                        per_class=raw["per_class"], source=cfg["baseline_test_record"])
        else:
            test = {}
        perf = json.loads(performance_path.read_text(encoding="utf-8")) if performance_path.exists() else {}
        row = {"dataset": cfg["dataset"], "variant": variant,
               **{k: test.get(k) for k in ("P", "R", "mAP50", "mAP50_95")},
               **{k: perf.get(k) for k in ("parameters_inference", "parameters_with_training_auxiliary", "GFLOPs_640", "device")},
               "forward_ms": perf.get("frontend_and_detector_forward", {}).get("mean_ms"),
               "with_nms_ms": perf.get("frontend_detector_and_nms", {}).get("mean_ms")}
        checkpoint = resolve_checkpoint(cfg, variant, None)
        row["actual_epochs"] = training_metadata(checkpoint).get("actual_epochs") if checkpoint.exists() else None
        rows.append(row)
        for entry in test.get("per_class", []):
            class_rows.append({"dataset": cfg["dataset"], "variant": variant,
                               "class_id": entry["class_id"], "class_name": entry["class_name"],
                               "AP50": entry["AP50"], "AP50_95": entry["AP50_95"]})
    for filename, content in (("summary.csv", rows), ("per_class.csv", class_rows)):
        if content:
            with (output / filename).open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(content[0]))
                writer.writeheader()
                writer.writerows(content)
    performance_files = [output / f"{v}_performance.json" for v in variants if (output / f"{v}_performance.json").exists()]
    if len(performance_files) > 1:
        a = json.loads(performance_files[0].read_text(encoding="utf-8"))
        keys = ("device", "torch", "cuda", "precision", "fused", "batch", "imgsz", "warmup", "repeats", "image")
        for path in performance_files[1:]:
            b = json.loads(path.read_text(encoding="utf-8"))
            if any(a[k] != b[k] for k in keys):
                raise ValueError("A/B/C performance protocols/devices differ; do not compare these timings.")
            if a.get("fresh_initialization") and b.get("fresh_initialization"):
                if a["detector_state_sha256"] != b["detector_state_sha256"]:
                    raise ValueError("Fresh A/B/C detector initialization differs.")
    print(json.dumps(rows, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("test", "profile", "summary"))
    parser.add_argument("--config", required=True)
    parser.add_argument("--variant", choices=("A", "B", "C"), default="B")
    parser.add_argument("--fresh", action="store_true", help="Profile fresh, seed-matched initialization without loading any checkpoint.")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output", help="Separate output directory for diagnostic checkpoints; does not affect training.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    cfg, settings, _ = load_experiment(args.config, args.variant, args.device)
    checkpoint = resolve_checkpoint(cfg, args.variant, args.checkpoint)
    output = Path(args.output).resolve() if args.output else ROOT / "reports/unitmodule_work3" / cfg["dataset"]
    output.mkdir(parents=True, exist_ok=True)
    if args.fresh and (args.mode != "profile" or args.checkpoint):
        raise ValueError("--fresh is only for profile and cannot be combined with --checkpoint")
    if args.mode != "summary" and not args.fresh and not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if args.mode == "test":
        print(json.dumps(evaluate(cfg, settings, checkpoint, args.device, output, args.variant), indent=2))
    elif args.mode == "profile":
        if args.repeats < 1 or args.warmup < 0:
            raise ValueError("repeats must be positive and warmup nonnegative")
        print(json.dumps(profile(cfg, settings, checkpoint, args.device, output, args.variant,
                                 args.warmup, args.repeats, args.fresh), indent=2))
    else:
        summarize(cfg, output)


if __name__ == "__main__":
    main()
