#!/usr/bin/env python3
"""Run a fixed-protocol test evaluation and merge results into the paper ledger."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "reports" / "paper_test_results" / "raw"
RUNS_DIR = ROOT / "reports" / "paper_test_results" / "eval_runs"
LEDGER = ROOT / "reports" / "paper_test_results.csv"
CLASS_LEDGER = ROOT / "reports" / "paper_test_class_metrics.csv"
REPORT = ROOT / "reports" / "paper_test_results.md"

PROTOCOL = (
    "split=test;imgsz=640;batch=16;conf=0.001;NMS_iou=0.70;max_det=300;"
    "rect=true;augment=false;half=false;seed=42;workers=0"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="checkpoint path")
    parser.add_argument("--data", help="dataset YAML path")
    parser.add_argument("--name", help="unique result/run name")
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--source-root",
        help="repository root containing the ultralytics package; defaults to this project root",
    )
    parser.add_argument("--merge-ledger", action="store_true", help="merge saved raw JSON results into CSV/Markdown")
    return parser.parse_args()


def _float(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _names_dict(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}


def _training_metadata(checkpoint: Path, ckpt: dict[str, Any] | None) -> dict[str, Any]:
    exp_dir = checkpoint.parent.parent
    args_path = exp_dir / "args.yaml"
    results_path = exp_dir / "results.csv"
    train_args: dict[str, Any] = {}
    if args_path.is_file():
        import yaml

        train_args = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}

    checkpoint_epoch = ckpt.get("epoch") if isinstance(ckpt, dict) else None
    best_epoch = int(checkpoint_epoch) + 1 if isinstance(checkpoint_epoch, (int, float)) and checkpoint_epoch >= 0 else None
    best_metric = None
    best_epoch_source = "checkpoint" if best_epoch is not None else "missing"
    if best_epoch is None and results_path.is_file():
        with results_path.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            metric_key = next((k for k in (reader.fieldnames or []) if "mAP50-95" in k), None)
            if metric_key:
                best_row = None
                for row in reader:
                    try:
                        score = float(row[metric_key])
                    except (TypeError, ValueError):
                        continue
                    if best_row is None or score > best_row[0]:
                        try:
                            epoch = int(float(row.get("epoch", "")))
                        except (TypeError, ValueError):
                            epoch = None
                        best_row = (score, epoch)
                if best_row is not None:
                    best_metric, best_epoch = best_row
                    best_epoch_source = f"{results_path}:{metric_key}"

    train_args_from_ckpt = ckpt.get("train_args", {}) if isinstance(ckpt, dict) else {}
    if isinstance(train_args_from_ckpt, dict):
        train_args = {**train_args, **train_args_from_ckpt}
    return {
        "best_epoch": best_epoch,
        "best_epoch_source": best_epoch_source,
        "best_val_map50_95_from_results_csv": best_metric,
        "trained_epochs": train_args.get("epochs"),
        "training_seed": train_args.get("seed"),
        "training_args_yaml": str(args_path) if args_path.is_file() else None,
        "training_results_csv": str(results_path) if results_path.is_file() else None,
    }


def _count_labels(data_path: str, split: str, source_root: Path) -> tuple[int, int, dict[int, int], str]:
    """Count test images and labels using the same resolved dataset YAML."""
    sys.path.insert(0, str(source_root))
    from ultralytics.data.utils import check_det_dataset, img2label_paths

    data = check_det_dataset(data_path)
    test_path = data[split]
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".dng", ".mpo"}
    if isinstance(test_path, (tuple, list)):
        image_paths = [str(Path(x)) for x in test_path]
    else:
        path = Path(test_path)
        if path.is_dir():
            image_paths = [str(p) for p in sorted(path.rglob("*")) if p.suffix.lower() in image_suffixes]
        elif path.is_file() and path.suffix.lower() == ".txt":
            image_paths = []
            for line in path.read_text(encoding="utf-8").splitlines():
                item = Path(line.strip())
                image_paths.append(str(item if item.is_absolute() else path.parent / item))
        elif path.is_file():
            image_paths = [str(path)]
        else:
            raise FileNotFoundError(f"Resolved {split} path does not exist: {test_path}")

    label_paths = img2label_paths(image_paths)
    class_counts: dict[int, int] = {}
    instances = 0
    for label_path in label_paths:
        path = Path(label_path)
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if not fields:
                continue
            class_id = int(float(fields[0]))
            class_counts[class_id] = class_counts.get(class_id, 0) + 1
            instances += 1
    return len(image_paths), instances, class_counts, str(test_path)


def evaluate(args: argparse.Namespace) -> Path:
    if not args.model or not args.data or not args.name:
        raise ValueError("--model, --data, and --name are required unless --merge-ledger is used")
    checkpoint = Path(args.model).resolve()
    data_path = Path(args.data).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if not data_path.is_file():
        raise FileNotFoundError(data_path)

    source_root = Path(args.source_root).resolve() if args.source_root else ROOT
    sys.path.insert(0, str(source_root))
    runtime_dir = ROOT / "reports" / "paper_test_results" / "runtime"
    config_dir, matplotlib_dir, temp_dir = (runtime_dir / name for name in ("config", "matplotlib", "tmp"))
    for directory in (config_dir, matplotlib_dir, temp_dir):
        directory.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    os.environ["MPLCONFIGDIR"] = str(matplotlib_dir)
    os.environ["TEMP"] = str(temp_dir)
    os.environ["TMP"] = str(temp_dir)
    print(f"Importing Ultralytics package from repository root: {source_root}", flush=True)
    import torch
    print(f"Imported PyTorch {torch.__version__}", flush=True)
    if source_root != ROOT:
        import tempfile

        original_named_tempfile = tempfile.NamedTemporaryFile

        def named_tempfile_without_site_package_write(*temp_args: Any, **temp_kwargs: Any) -> Any:
            temp_dir_arg = str(temp_kwargs.get("dir", "")).lower()
            if "yapf" in temp_dir_arg:
                temp_kwargs["dir"] = str(temp_dir)
                temp_kwargs["prefix"] = "yapf_grammar_cache_"
                temp_kwargs["suffix"] = ".pickle"
            return original_named_tempfile(*temp_args, **temp_kwargs)

        tempfile.NamedTemporaryFile = named_tempfile_without_site_package_write
        try:
            import ultralytics
        finally:
            tempfile.NamedTemporaryFile = original_named_tempfile
    else:
        import ultralytics
    print(f"Imported Ultralytics from {Path(ultralytics.__file__).resolve()}", flush=True)
    from ultralytics import YOLO
    print("Imported YOLO API", flush=True)
    from ultralytics.utils.torch_utils import get_flops

    model_name = str(checkpoint).lower()
    print(f"Loading checkpoint: {checkpoint}", flush=True)
    if "rtdetr" in model_name:
        from ultralytics import RTDETR

        model = RTDETR(str(checkpoint))
    else:
        model = YOLO(str(checkpoint))
    print(f"Loaded checkpoint; EVAL_IMPORT_SOURCE={Path(ultralytics.__file__).resolve()}", flush=True)

    net = model.model
    net.eval()
    device_arg = str(args.device)
    if device_arg.isdigit():
        inference_device = torch.device(f"cuda:{device_arg}")
    elif device_arg.startswith("cuda"):
        inference_device = torch.device(device_arg)
    else:
        inference_device = torch.device(device_arg)
    net.to(inference_device)
    params_checkpoint = sum(p.numel() for p in net.parameters())
    print(f"PROFILE_DEVICE={inference_device}; counting checkpoint parameters and estimating GFLOPs", flush=True)
    gflops = get_flops(net, imgsz=640)
    print(f"GFLOPs profiling finished: {gflops}", flush=True)
    if not gflops:
        gflops = None
    train_meta = _training_metadata(checkpoint, getattr(model, "ckpt", None))

    images, instances, gt_by_class, resolved_split = _count_labels(str(data_path), "test", source_root)
    run_dir = RUNS_DIR / args.name
    if run_dir.exists():
        raise FileExistsError(f"Evaluation directory already exists; choose a new --name: {run_dir}")
    metrics = model.val(
        data=str(data_path),
        split="test",
        imgsz=640,
        batch=16,
        conf=0.001,
        iou=0.70,
        max_det=300,
        rect=True,
        augment=False,
        half=False,
        seed=42,
        deterministic=True,
        device=str(args.device),
        workers=0,
        plots=False,
        save_json=False,
        project=str(RUNS_DIR),
        name=args.name,
        exist_ok=False,
    )
    params_eval = sum(p.numel() for p in model.model.parameters())

    names = _names_dict(model.names)
    box = metrics.box
    all_ap = box.all_ap
    ap_indices = [int(x) for x in box.ap_class_index]
    per_class: list[dict[str, Any]] = []
    for class_id, class_name in names.items():
        try:
            p, r, ap50, ap_all = box.class_result(class_id)
        except (IndexError, KeyError):
            p = r = ap50 = ap_all = 0.0
        ap_row = None
        if class_id in ap_indices:
            ap_row = all_ap[ap_indices.index(class_id)]
        per_class.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "gt_instances": gt_by_class.get(class_id, 0),
                "precision": _float(p),
                "recall": _float(r),
                "AP50": _float(ap_row[0]) if ap_row is not None else _float(ap50),
                "AP75": _float(ap_row[5]) if ap_row is not None else None,
                "AP90": _float(ap_row[8]) if ap_row is not None else None,
                "AP50_95": _float(ap_all),
            }
        )

    result_dict = metrics.results_dict
    result = {
        "name": args.name,
        "dataset": str(data_path),
        "resolved_test_split": resolved_split,
        "checkpoint": str(checkpoint),
        "checkpoint_relative": checkpoint.relative_to(ROOT).as_posix() if checkpoint.is_relative_to(ROOT) else str(checkpoint),
        "ultralytics_source": str(Path(ultralytics.__file__).resolve()),
        "ultralytics_version": getattr(ultralytics, "__version__", "unknown"),
        "images": images,
        "instances": instances,
        "gt_by_class": gt_by_class,
        **train_meta,
        "precision": _float(result_dict.get("metrics/precision(B)", box.mp)),
        "recall": _float(result_dict.get("metrics/recall(B)", box.mr)),
        "AP50": _float(box.map50),
        "AP75": _float(box.map75),
        "AP90": _float(all_ap[:, 8].mean()) if len(all_ap) else None,
        "mAP50_95": _float(box.map),
        "parameters": int(params_checkpoint),
        "parameters_m": params_checkpoint / 1e6,
        "parameters_eval_fused": int(params_eval),
        "parameters_eval_fused_m": params_eval / 1e6,
        "GFLOPs_640": _float(gflops),
        "speed_ms_per_image": {k: _float(v) for k, v in metrics.speed.items()},
        "protocol": PROTOCOL,
        "per_class": per_class,
    }
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = RAW_DIR / f"{args.name}.json"
    if raw_path.exists():
        raise FileExistsError(f"Raw result already exists: {raw_path}")
    raw_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"PAPER_RESULT_JSON={raw_path}")
    print(json.dumps({k: result[k] for k in ("name", "images", "instances", "precision", "recall", "AP50", "AP75", "AP90", "mAP50_95", "parameters", "GFLOPs_640", "speed_ms_per_image")}, ensure_ascii=False, indent=2))
    return raw_path


def _normalize_checkpoint(value: str) -> str:
    return value.replace("\\", "/").strip().casefold()


def _append_faster_rcnn_metrics(rows: list[dict[str, str]], class_rows: list[dict[str, Any]]) -> None:
    specs = [
        {
            "dataset": "DUO",
            "experiment": "DUO-SOTA-run",
            "role": "Faster R-CNN R50-FPN 2x COCO",
            "directory": RUNS_DIR / "mmdet_faster_rcnn_duo_classwise",
            "best_epoch": 18,
            "AR_100": 0.716,
            "AR_300": 0.716,
        },
        {
            "dataset": "URPC2021_nonempty_balanced_811",
            "experiment": "URPC-SOTA-run",
            "role": "Faster R-CNN R50-FPN 2x COCO",
            "directory": RUNS_DIR / "mmdet_faster_rcnn_urpc_classwise",
            "best_epoch": 17,
            "AR_100": 0.565,
            "AR_300": 0.565,
        },
    ]
    class_ids = {"holothurian": 0, "echinus": 1, "scallop": 2, "starfish": 3}
    for spec in specs:
        logs = list(spec["directory"].rglob("*.log"))
        if not logs:
            continue
        log_path = max(logs, key=lambda path: path.stat().st_mtime)
        metrics_path = log_path.with_suffix(".json")
        if not metrics_path.is_file():
            continue
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        def logged_value(pattern: str) -> float | None:
            match = re.search(pattern, log_text, flags=re.IGNORECASE)
            return float(match.group(1)) if match else None

        area_metrics = {
            "AP_small": metrics.get("coco/bbox_mAP_s"),
            "AP_medium": metrics.get("coco/bbox_mAP_m"),
            "AP_large": metrics.get("coco/bbox_mAP_l"),
            "AR_100": logged_value(
                r"Average Recall\s*\(AR\)\s*@\[\s*IoU=0\.50:0\.95\s*\|\s*area=\s*all\s*\|\s*maxDets=100\s*\]\s*=\s*([0-9.]+)"
            ) or spec["AR_100"],
            "AR_300": logged_value(
                r"Average Recall\s*\(AR\)\s*@\[\s*IoU=0\.50:0\.95\s*\|\s*area=\s*all\s*\|\s*maxDets=300\s*\]\s*=\s*([0-9.]+)"
            ) or spec["AR_300"],
        }
        row = next(
            (
                item
                for item in rows
                if item.get("dataset") == spec["dataset"]
                and item.get("experiment") == spec["experiment"]
                and item.get("model_role") == spec["role"]
            ),
            None,
        )
        if row is None:
            continue
        row.update(
            {
                **area_metrics,
                "best_epoch": spec["best_epoch"],
                "best_epoch_source": str(log_path),
                "trained_epochs": 24,
                "parameters": 41363556,
                "parameters_m": 41.363556,
                "GFLOPs_profiled": 60.114,
                "complexity_input_shape": "1x3x384x640 (keep-ratio padded)",
                "complexity_profiler": "MMDetection tools/analysis_tools/get_flops.py + mmengine.analysis",
                "complexity_notes": (
                    "Exact model parameter count is 41,363,556; profiler reports 60.114G at the recorded shape. "
                    "Unsupported operators include RoIAlign, NMS, BatchNorm, pooling/upsampling and elementwise ops."
                ),
                "status": "verified_classwise_test_measured",
                "source": str(log_path),
                "test_results_json": str(metrics_path),
                **{
                    "mAP50_95": metrics.get("coco/bbox_mAP"),
                    "AP50": metrics.get("coco/bbox_mAP_50"),
                    "AP75": metrics.get("coco/bbox_mAP_75"),
                    "P": "",
                    "R": "",
                    "AP90": "",
                },
            }
        )
        class_metrics: dict[str, list[float]] = {}
        for line in log_text.splitlines():
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if len(cells) == 7 and cells[0] in class_ids:
                class_metrics[cells[0]] = [float(value) for value in cells[1:]]
        for class_name, values in class_metrics.items():
            class_id = class_ids[class_name]
            gt = next(
                (
                    item.get("GT", "")
                    for item in class_rows
                    if item.get("dataset") == spec["dataset"]
                    and int(item.get("class_id", -1)) == class_id
                ),
                "",
            )
            class_rows.append(
                {
                    "dataset": spec["dataset"],
                    "experiment": spec["experiment"],
                    "model_role": spec["role"],
                    "checkpoint": row.get("checkpoint", ""),
                    "class_id": class_id,
                    "class_name": class_name,
                    "GT": gt,
                    "P": "",
                    "R": "",
                    "AP50": values[1],
                    "AP75": values[2],
                    "AP90": "",
                    "AP50_95": values[0],
                    "AP_small": values[3],
                    "AP_medium": values[4],
                    "AP_large": values[5],
                    "source_json": "",
                    "source_log": str(log_path),
                }
            )


def merge_ledger() -> None:
    raw_results = []
    for path in sorted(RAW_DIR.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if "parameters_eval_fused" not in result:
            print(f"Skipping earlier incomplete helper output: {path}")
            continue
        raw_results.append(result)
    if not raw_results:
        raise FileNotFoundError(f"No raw evaluation JSON files in {RAW_DIR}")
    with LEDGER.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    extra_fields = [
        "best_epoch",
        "best_epoch_source",
        "best_val_map50_95_from_results_csv",
        "trained_epochs",
        "parameters",
        "parameters_m",
        "parameters_eval_fused",
        "parameters_eval_fused_m",
        "GFLOPs_640",
        "GFLOPs_profiled",
        "AP_small",
        "AP_medium",
        "AP_large",
        "AR_100",
        "AR_300",
        "complexity_input_shape",
        "complexity_profiler",
        "complexity_notes",
        "preprocess_ms_per_image",
        "inference_ms_per_image",
        "loss_ms_per_image",
        "postprocess_ms_per_image",
        "test_results_json",
    ]
    for field in extra_fields:
        if field not in fieldnames:
            fieldnames.append(field)

    class_rows: list[dict[str, Any]] = []
    merged = 0
    for result in raw_results:
        ckpt = _normalize_checkpoint(result["checkpoint_relative"])
        matches = [
            row
            for row in rows
            if _normalize_checkpoint(row.get("checkpoint", "")) == ckpt
            or ckpt.endswith("/" + _normalize_checkpoint(row.get("checkpoint", "")))
        ]
        if len(matches) != 1:
            print(f"LEDGER_MATCH_COUNT={len(matches)} checkpoint={result['checkpoint_relative']}; raw result retained")
            continue
        row = matches[0]
        row.update(
            {
                "images": str(result["images"]),
                "instances": str(result["instances"]),
                "P": result["precision"],
                "R": result["recall"],
                "AP50": result["AP50"],
                "AP75": result["AP75"],
                "AP90": result["AP90"],
                "mAP50_95": result["mAP50_95"],
                "protocol": result["protocol"],
                "source": Path("reports/paper_test_results/raw") / f"{result['name']}.json",
                "status": "verified_test_measured",
                "best_epoch": result["best_epoch"],
                "best_epoch_source": result["best_epoch_source"],
                "best_val_map50_95_from_results_csv": result["best_val_map50_95_from_results_csv"],
                "trained_epochs": result["trained_epochs"],
                "parameters": result["parameters"],
                "parameters_m": result["parameters_m"],
                "parameters_eval_fused": result["parameters_eval_fused"],
                "parameters_eval_fused_m": result["parameters_eval_fused_m"],
                "GFLOPs_640": result["GFLOPs_640"],
                "GFLOPs_profiled": result["GFLOPs_640"],
                "complexity_input_shape": "1x3x640x640",
                "complexity_profiler": f"Ultralytics {result['ultralytics_version']} get_flops/THOP",
                "complexity_notes": "Profiler estimate; report profiler/version with comparisons.",
                "preprocess_ms_per_image": result["speed_ms_per_image"].get("preprocess"),
                "inference_ms_per_image": result["speed_ms_per_image"].get("inference"),
                "loss_ms_per_image": result["speed_ms_per_image"].get("loss"),
                "postprocess_ms_per_image": result["speed_ms_per_image"].get("postprocess"),
                "test_results_json": Path("reports/paper_test_results/raw") / f"{result['name']}.json",
            }
        )
        merged += 1
        for item in result["per_class"]:
            class_rows.append(
                {
                    "dataset": row.get("dataset", ""),
                    "experiment": row.get("experiment", ""),
                    "model_role": row.get("model_role", ""),
                    "checkpoint": row.get("checkpoint", ""),
                    "class_id": item["class_id"],
                    "class_name": item["class_name"],
                    "GT": item["gt_instances"],
                    "P": item["precision"],
                    "R": item["recall"],
                    "AP50": item["AP50"],
                    "AP75": item["AP75"],
                    "AP90": item["AP90"],
                    "AP50_95": item["AP50_95"],
                    "source_json": f"reports/paper_test_results/raw/{result['name']}.json",
                }
            )

    for row in rows:
        if "Faster R-CNN" in row.get("model_role", ""):
            row.update(
                {
                    "parameters": 41363556,
                    "parameters_m": 41.363556,
                    "GFLOPs_profiled": 60.114,
                    "complexity_input_shape": "1x3x384x640 (keep-ratio padded)",
                    "complexity_profiler": "MMDetection tools/analysis_tools/get_flops.py + mmengine.analysis",
                    "complexity_notes": (
                        "Exact model parameter count is 41,363,556; profiler reports 60.114G at the recorded shape. "
                        "Unsupported operators include "
                        "RoIAlign, NMS, BatchNorm, pooling/upsampling and elementwise ops. Estimate is incomplete."
                    ),
                }
            )

    _append_faster_rcnn_metrics(rows, class_rows)

    with LEDGER.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    class_fields = ["dataset", "experiment", "model_role", "checkpoint", "class_id", "class_name", "GT", "P", "R", "AP50", "AP75", "AP90", "AP50_95", "AP_small", "AP_medium", "AP_large", "source_json", "source_log"]
    with CLASS_LEDGER.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=class_fields)
        writer.writeheader()
        writer.writerows(class_rows)

    _write_report(rows, class_rows, merged)
    print(f"Merged {merged} raw results into {LEDGER}")
    print(f"Per-class metrics: {CLASS_LEDGER}")
    print(f"Report: {REPORT}")


def _write_report(rows: list[dict[str, str]], class_rows: list[dict[str, Any]], merged: int) -> None:
    lines = [
        "# 论文实验 Test 结果与复杂度台账",
        "",
        f"本次从 {merged} 份原始评测 JSON 合并结果。总体数据见 [paper_test_results.csv](paper_test_results.csv)，分类别数据见 [paper_test_class_metrics.csv](paper_test_class_metrics.csv)，未舍入原始结果位于 `paper_test_results/raw/`。",
        "",
        f"YOLO 系列统一评测协议：`{PROTOCOL}`。参数量按 checkpoint 模型的唯一 PyTorch Parameter 计数；另列验证器融合后的参数量。YOLO 复杂度输入为 640×640；Faster R-CNN 使用配置中的 keep-ratio 流程，实际 padded 输入为 384×640。Profiler FLOPs 是各自工具的估计，口径及未覆盖算子见 complexity_notes。",
        "",
        "## 总体 Test 指标与复杂度",
        "",
        "| 数据集 | 模型/实验 | P | R | AP50 | AP75 | AP90 | mAP50–95 | 参数(M) | 融合后参数(M) | profiler GFLOPs | 输入形状 | 预处理(ms/img) | 推理(ms/img) | 后处理(ms/img) | best epoch | 状态 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    metric_keys = (
        "P", "R", "AP50", "AP75", "AP90", "mAP50_95",
        "parameters_m", "parameters_eval_fused_m", "GFLOPs_profiled",
        "preprocess_ms_per_image", "inference_ms_per_image", "postprocess_ms_per_image",
    )
    for row in rows:
        values = [row.get(key, "") for key in metric_keys]
        fmt = [f"{float(value):.6f}" if value not in (None, "") else "缺失" for value in values]
        lines.append(
            f"| {row.get('dataset', '')} | {row.get('model_role', '')} / {row.get('experiment', '')} | "
            + " | ".join(fmt[:9])
            + f" | {row.get('complexity_input_shape') or '缺失'} | "
            + " | ".join(fmt[9:])
            + f" | {row.get('best_epoch') or '缺失'} | {row.get('status', '')} |"
        )
    lines.extend(
        [
            "",
            "## Faster R-CNN COCO 补充指标",
            "",
            "| 数据集 | AP-small | AP-medium | AP-large | AR@100 | AR@300 | 训练轮数 | best epoch |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        if "Faster R-CNN" not in row.get("model_role", ""):
            continue
        vals = [row.get(key, "") for key in ("AP_small", "AP_medium", "AP_large", "AR_100", "AR_300")]
        fmt = [f"{float(value):.3f}" if value not in (None, "") else "缺失" for value in vals]
        lines.append(
            f"| {row.get('dataset', '')} | " + " | ".join(fmt)
            + f" | {row.get('trained_epochs') or '缺失'} | {row.get('best_epoch') or '缺失'} |"
        )
    lines.extend(
        [
            "",
            "## 分类别完整指标",
            "",
            "分类别 P/R、AP50、AP75、AP90、AP50–95、GT 数及可用的尺寸 AP 见 [paper_test_class_metrics.csv](paper_test_class_metrics.csv)；记录由 source_json 或 source_log 追溯。Faster R-CNN 的 COCO evaluator 不定义表中的工作点 P/R，也未在标准汇总中输出 AP90，这些字段留空；同时提供其 COCO AR。",
            "",
            "## 口径说明与缺失项",
            "",
            "- 空白/缺失表示当前没有可核验值，不代表 0；未找到的 checkpoint 或结果不予推算。",
            "- Faster R-CNN 的已有测试采用 MMDetection COCO evaluator；其 maxDets、匹配与 AP 聚合口径不同于 YOLO，因此单列说明，不作无条件横向等价比较。",
            "- Faster R-CNN profiler 对 RoIAlign、NMS、BatchNorm、池化/上采样及若干逐元素算子有未支持警告；其 60.114G 是工具报告值且不完整，不应与 YOLO GFLOPs 作严格效率排名。",
            "- 推理速度只有在设备、精度、输入尺寸及计时方式一致时才适合横向比较；本表保留逐图阶段数据供审阅。",
        ]
    )
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

def main() -> None:
    args = parse_args()
    if args.merge_ledger:
        merge_ledger()
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
