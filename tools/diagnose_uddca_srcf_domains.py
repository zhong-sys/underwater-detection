# -*- coding: utf-8 -*-
"""Read-only diagnosis for the existing DUO/URPC UDDCA+SRCF checkpoints.

This script performs inference and dataset statistics only. It does not train,
modify model weights, modify labels, or change dataset splits.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit_exp109_sccf_duo_test import AuditValidator, NAMES, metric_snapshot
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.metrics import ap_per_class, box_iou, compute_ap


SEED = 42
CLASS_ORDER = [0, 1, 2, 3]
IOU_LEVELS = (0.50, 0.75, 0.90)
RECALL_LEVELS = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95)
CONF_LEVELS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90)

DUO_WEIGHT = ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-109/weights/best.pt"
URPC_WEIGHT = ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-150/weights/best.pt"
DUO_DATA = ROOT / "duo.yaml"
URPC_DATA = ROOT / "urpc2021_nonempty_balanced_811.yaml"
DUO_CACHE = ROOT / "pair_audit_exp109_sccf_duo/predictions/exp109/test/predictions.json"

EVAL_BASE = {
    "task": "detect",
    "mode": "val",
    "imgsz": 640,
    "batch": 16,
    "device": "1",
    "workers": 8,
    "conf": 0.001,
    "iou": 0.70,
    "max_det": 300,
    "augment": False,
    "half": False,
    "rect": True,
    "plots": False,
    "save_json": False,
    "save_txt": False,
    "verbose": False,
    "single_cls": False,
    "agnostic_nms": False,
    "seed": SEED,
    "deterministic": True,
}


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def canonical(path: str | Path) -> str:
    return str(Path(path).resolve()).replace("\\", "/").lower()


def load_payload(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_case(
    case: str,
    weight: Path,
    data: Path,
    output_dir: Path,
    cache: Path | None = None,
    device: str = "1",
    reuse_existing: bool = False,
) -> dict[str, Any]:
    case_dir = output_dir / "predictions" / case
    case_dir.mkdir(parents=True, exist_ok=True)
    existing = case_dir / "predictions.json"
    if reuse_existing and existing.exists():
        payload = load_payload(existing)
        return {"payload": payload, "source": str(existing), "reused": True}
    if cache is not None and cache.exists():
        payload = load_payload(cache)
        expected = {
            "weight": str(weight),
            "split": "test",
            "imgsz": 640,
            "conf": 0.001,
            "iou": 0.70,
            "max_det": 300,
        }
        cfg = payload.get("config", {})
        if (
            canonical(payload.get("weight", "")) == canonical(expected["weight"])
            and payload.get("split") == expected["split"]
            and all(float(cfg.get(key)) == float(value) for key, value in expected.items() if key in cfg and key not in {"weight", "split"})
        ):
            write_json(case_dir / "predictions.json", payload)
            source_metrics = cache.parent / "metrics.json"
            if source_metrics.exists():
                write_json(case_dir / "metrics.json", load_payload(source_metrics))
            return {"payload": payload, "source": str(cache), "reused": True}
        raise RuntimeError(f"缓存配置不匹配，拒绝复用：{cache}")

    args = {**EVAL_BASE, "data": str(data), "model": str(weight), "split": "test", "device": device}
    print(f"[{case}] inference: {weight.name} on {data.name}")
    validator = AuditValidator(args=args, save_dir=case_dir / "validator")
    model = YOLO(str(weight), task="detect", verbose=False)
    validator(model=model.model)
    records = validator.audit_records
    payload = {
        "model": case,
        "weight": str(weight),
        "dataset_yaml": str(data),
        "split": "test",
        "config": args,
        "record_count": len(records),
        "gt_count": sum(len(record["gt"]) for record in records),
        "records": records,
    }
    write_json(case_dir / "predictions.json", payload)
    write_json(case_dir / "metrics.json", metric_snapshot(validator))
    del model, validator
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"payload": payload, "source": "fresh_inference", "reused": False}


def iou_matrix(preds: list[dict[str, Any]], gts: list[dict[str, Any]]) -> np.ndarray:
    if not preds or not gts:
        return np.zeros((len(preds), len(gts)), dtype=np.float64)
    return box_iou(
        torch.tensor([item["box_input"] for item in preds], dtype=torch.float32),
        torch.tensor([item["box_input"] for item in gts], dtype=torch.float32),
    ).cpu().numpy()


def matched_prediction_indices(record: dict[str, Any], threshold: float) -> set[int]:
    preds, gts = record["pred"], record["gt"]
    if not preds or not gts:
        return set()
    ious = iou_matrix(preds, gts).T  # project validator uses GT x prediction
    correct_class = np.asarray([gt["class"] for gt in gts])[:, None] == np.asarray([p["class"] for p in preds])
    ious = ious * correct_class
    matches = np.nonzero(ious >= threshold)
    matches = np.asarray(matches).T
    if matches.shape[0] > 1:
        matches = matches[ious[matches[:, 0], matches[:, 1]].argsort()[::-1]]
        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
    return set(matches[:, 1].astype(int)) if matches.shape[0] else set()


def pr_curves(records: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    confidences, pred_classes, target_classes, true_positive = [], [], [], []
    for record in records:
        matched = matched_prediction_indices(record, threshold)
        for index, pred in enumerate(record["pred"]):
            confidences.append(float(pred["conf"]))
            pred_classes.append(int(pred["class"]))
            true_positive.append([index in matched])
        target_classes.extend(int(gt["class"]) for gt in record["gt"])

    conf = np.asarray(confidences, dtype=np.float64)
    pred_cls = np.asarray(pred_classes, dtype=np.int64)
    target_cls = np.asarray(target_classes, dtype=np.int64)
    tp = np.asarray(true_positive, dtype=bool).reshape(-1, 1)
    result: dict[str, Any] = {"threshold": threshold, "max_recall": {}, "precision": {}, "ap": {}}
    recall_grid = np.linspace(0.0, 1.0, 1001)
    if len(conf) == 0:
        for cls_id in CLASS_ORDER:
            result["max_recall"][str(cls_id)] = 0.0
            result["precision"][str(cls_id)] = [float("nan")] * len(recall_grid)
            result["ap"][str(cls_id)] = float("nan")
        result["recall_grid"] = recall_grid.tolist()
        return result

    ap_result = ap_per_class(tp, conf, pred_cls, target_cls, plot=False, names=NAMES)
    ap_values, unique_classes = ap_result[5], ap_result[6]
    ap_by_class = {int(cls_id): float(ap_values[index, 0]) for index, cls_id in enumerate(unique_classes)}
    order = np.argsort(-conf)
    sorted_cls, sorted_tp = pred_cls[order], tp[order, 0].astype(np.float64)
    for cls_id in CLASS_ORDER:
        mask = sorted_cls == cls_id
        label_count = int(np.sum(target_cls == cls_id))
        if not np.any(mask) or label_count == 0:
            result["max_recall"][str(cls_id)] = 0.0
            result["precision"][str(cls_id)] = [float("nan")] * len(recall_grid)
            result["ap"][str(cls_id)] = float("nan")
            continue
        cls_tp = sorted_tp[mask]
        cls_fp = 1.0 - cls_tp
        recalls = np.cumsum(cls_tp) / max(label_count, 1)
        precisions = np.cumsum(cls_tp) / np.maximum(np.cumsum(cls_tp) + np.cumsum(cls_fp), 1e-16)
        ap_value, precision_envelope, recall_sentinels = compute_ap(recalls, precisions)
        curve = np.interp(recall_grid, recall_sentinels, precision_envelope)
        curve[recall_grid > recalls[-1]] = np.nan
        result["max_recall"][str(cls_id)] = float(recalls[-1])
        result["precision"][str(cls_id)] = curve.tolist()
        result["ap"][str(cls_id)] = float(ap_by_class.get(cls_id, ap_value))
    result["recall_grid"] = recall_grid.tolist()
    return result


def build_prediction_metrics(cases: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[float, dict[str, Any]]]]:
    rows, curves = [], {}
    for case, item in cases.items():
        payload = item["payload"]
        records = payload["records"]
        metrics = item.get("metrics", {})
        if not metrics:
            metrics_path = Path(item.get("metrics_path", ""))
            if metrics_path.exists():
                metrics = load_payload(metrics_path)
        curves[case] = {}
        for iou in IOU_LEVELS:
            curve = pr_curves(records, iou)
            curves[case][iou] = curve
        own_metric = metric_snapshot_from_records(records, curves[case])
        if metrics:
            own_metric["precision"] = metrics.get("precision", own_metric["precision"])
            own_metric["recall"] = metrics.get("recall", own_metric["recall"])
            for metric_name in ("AP50", "AP75", "AP90"):
                own_metric[metric_name] = metrics.get(metric_name, own_metric[metric_name])
            own_metric["AP50-95"] = metrics.get("AP50-95", own_metric["AP50-95"])
        rows.append(
            {
                "case": case,
                "dataset_yaml": payload.get("dataset_yaml", payload.get("config", {}).get("data")),
                "model": payload.get("weight"),
                "images": len(records),
                "gt": sum(len(record["gt"]) for record in records),
                **own_metric,
            }
        )
        for cls_id in CLASS_ORDER:
            row = {
                "case": case,
                "class_id": cls_id,
                "class": NAMES[cls_id],
                "images": len(records),
                "gt": sum(sum(int(gt["class"] == cls_id) for gt in record["gt"]) for record in records),
            }
            for iou in IOU_LEVELS:
                row[f"AP{int(iou * 100)}"] = curves[case][iou]["ap"].get(str(cls_id))
            row["AP50-95"] = metrics.get("per_class", {}).get(str(cls_id), {}).get("AP50-95") if metrics else None
            rows.append({**row, "row_type": "class"})
    return rows, curves


def metric_snapshot_from_records(records: list[dict[str, Any]], curves: dict[float, dict[str, Any]]) -> dict[str, Any]:
    ap50 = float(np.nanmean([curves[0.50]["ap"][str(cls)] for cls in CLASS_ORDER]))
    ap75 = float(np.nanmean([curves[0.75]["ap"][str(cls)] for cls in CLASS_ORDER]))
    ap90 = float(np.nanmean([curves[0.90]["ap"][str(cls)] for cls in CLASS_ORDER]))
    ap5095 = []
    for iou in np.arange(0.50, 0.951, 0.05):
        curve = pr_curves(records, float(iou))
        ap5095.extend(curve["ap"].get(str(cls), np.nan) for cls in CLASS_ORDER)
    return {
        "precision": float("nan"),
        "recall": float("nan"),
        "AP50": ap50,
        "AP75": ap75,
        "AP90": ap90,
        "AP50-95": float(np.nanmean(ap5095)),
    }


def confidence_recall_rows(case: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for conf_threshold in CONF_LEVELS:
        filtered_records = []
        for record in records:
            filtered_records.append({**record, "pred": [p for p in record["pred"] if p["conf"] >= conf_threshold]})
        for class_id in [-1, *CLASS_ORDER]:
            tp_count = fp_count = gt_count = 0
            for record in filtered_records:
                preds = record["pred"] if class_id < 0 else [p for p in record["pred"] if p["class"] == class_id]
                gts = record["gt"] if class_id < 0 else [g for g in record["gt"] if g["class"] == class_id]
                local = {**record, "pred": preds, "gt": gts}
                tp_count += len(matched_prediction_indices(local, 0.50))
                gt_count += len(gts)
                fp_count += len(preds) - len(matched_prediction_indices(local, 0.50))
            rows.append(
                {
                    "case": case,
                    "class": "all" if class_id < 0 else NAMES[class_id],
                    "class_id": class_id,
                    "conf": conf_threshold,
                    "tp": tp_count,
                    "fp": fp_count,
                    "gt": gt_count,
                    "precision": tp_count / max(tp_count + fp_count, 1),
                    "recall": tp_count / max(gt_count, 1),
                }
            )
    return rows


def candidate_error_rows(case: str, records: list[dict[str, Any]], threshold: float = 0.50) -> list[dict[str, Any]]:
    counts = Counter()
    per_class = Counter()
    for record in records:
        preds, gts = record["pred"], record["gt"]
        ious = iou_matrix(preds, gts)
        matches = matched_prediction_indices(record, threshold)
        claimed_gts = set()
        for pi in matches:
            best_gt = int(np.argmax(ious[pi])) if len(gts) else -1
            if best_gt >= 0 and preds[pi]["class"] == gts[best_gt]["class"] and ious[pi, best_gt] >= threshold:
                claimed_gts.add(best_gt)
        for pi, pred in enumerate(preds):
            if pi in matches:
                counts["correct"] += 1
                continue
            duplicate = any(gi in claimed_gts and ious[pi, gi] >= threshold for gi in range(len(gts)))
            same = [ious[pi, gi] for gi, gt in enumerate(gts) if pred["class"] == gt["class"]]
            any_overlap = ious[pi].tolist() if len(gts) else []
            best_same = max(same, default=0.0)
            best_any = max(any_overlap, default=0.0)
            if duplicate:
                kind = "duplicate"
            elif best_same >= 0.10:
                kind = "localization"
            elif best_any >= 0.10:
                kind = "classification"
            else:
                kind = "background"
            counts[kind] += 1
            per_class[(pred["class"], kind)] += 1
        counts["missed"] += len(gts) - len({gi for _, gi in []})
        # Recompute missed GTs directly; predictions are not a one-to-one GT list.
        gt_matched = set()
        candidates = []
        for pi, pred in enumerate(preds):
            for gi, gt in enumerate(gts):
                if pred["class"] == gt["class"] and ious[pi, gi] >= threshold:
                    candidates.append((-float(ious[pi, gi]), pi, gi))
        candidates.sort()
        used_p, used_g = set(), set()
        for _, pi, gi in candidates:
            if pi not in used_p and gi not in used_g:
                used_p.add(pi)
                used_g.add(gi)
                gt_matched.add(gi)
        counts["missed"] -= len(gts)
        counts["missed"] += len(gts) - len(gt_matched)
        for gi in range(len(gts)):
            if gi not in gt_matched:
                per_class[(gts[gi]["class"], "missed")] += 1
    rows = [{"case": case, "class": "all", "error": key, "count": value} for key, value in sorted(counts.items())]
    rows.extend(
        {"case": case, "class": NAMES[class_id], "error": error, "count": count}
        for (class_id, error), count in sorted(per_class.items())
    )
    return rows


def finite_stats(values: list[float]) -> dict[str, float | int]:
    arr = np.asarray([float(value) for value in values if np.isfinite(value)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "p10": float("nan"), "p25": float("nan"), "p75": float("nan"), "p90": float("nan"), "std": float("nan")}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "std": float(arr.std()),
    }


def entropy(gray: np.ndarray) -> float:
    hist = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    prob = hist / max(hist.sum(), 1.0)
    prob = prob[prob > 0]
    return float(-(prob * np.log2(prob)).sum())


def high_frequency_ratio(gray: np.ndarray) -> float:
    if min(gray.shape[:2]) < 8:
        return float("nan")
    centered = gray.astype(np.float32) - float(gray.mean())
    spectrum = np.fft.fftshift(np.fft.fft2(centered))
    energy = np.abs(spectrum) ** 2
    h, w = gray.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt(((yy - h / 2) / max(h, 1)) ** 2 + ((xx - w / 2) / max(w, 1)) ** 2)
    high = radius >= 0.15
    return float(energy[high].sum() / max(energy.sum(), 1e-12))


def region_features(rgb: np.ndarray, valid_mask: np.ndarray | None = None) -> dict[str, float]:
    if rgb.size == 0:
        return {}
    rgb8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(rgb8, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb8, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb8, cv2.COLOR_RGB2LAB)
    rgb_float = rgb8.astype(np.float32)
    valid = np.ones(gray.shape, dtype=bool) if valid_mask is None else valid_mask
    selected_rgb = rgb_float[valid]
    selected_gray = gray[valid]
    selected_hsv = hsv[valid]
    selected_lab = lab[valid]
    rg = selected_rgb[:, 0] - selected_rgb[:, 1]
    yb = 0.5 * (selected_rgb[:, 0] + selected_rgb[:, 1]) - selected_rgb[:, 2]
    if min(gray.shape[:2]) >= 3:
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gradient_value = float(np.sqrt(grad_x[valid] ** 2 + grad_y[valid] ** 2).mean())
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)[valid]
        sharpness_value = float(laplacian.var())
    else:
        gradient_value = float("nan")
        sharpness_value = float("nan")
    gray_for_frequency = gray
    if valid_mask is not None and np.any(valid):
        gray_for_frequency = gray.copy()
        gray_for_frequency[~valid] = np.uint8(selected_gray.mean())
    return {
        "rgb_r_mean": float(selected_rgb[:, 0].mean()),
        "rgb_g_mean": float(selected_rgb[:, 1].mean()),
        "rgb_b_mean": float(selected_rgb[:, 2].mean()),
        "rgb_r_std": float(selected_rgb[:, 0].std()),
        "rgb_g_std": float(selected_rgb[:, 1].std()),
        "rgb_b_std": float(selected_rgb[:, 2].std()),
        "h_mean": float(selected_hsv[:, 0].mean() * 2.0),
        "h_std": float(selected_hsv[:, 0].std() * 2.0),
        "saturation": float(selected_hsv[:, 1].mean()),
        "saturation_std": float(selected_hsv[:, 1].std()),
        "value_mean": float(selected_hsv[:, 2].mean()),
        "value_std": float(selected_hsv[:, 2].std()),
        "lab_l_mean": float(selected_lab[:, 0].mean()),
        "lab_a_mean": float(selected_lab[:, 1].mean()),
        "lab_b_mean": float(selected_lab[:, 2].mean()),
        "brightness": float((0.299 * selected_rgb[:, 0] + 0.587 * selected_rgb[:, 1] + 0.114 * selected_rgb[:, 2]).mean()),
        "contrast": float(selected_gray.std()),
        "entropy": entropy(selected_gray.reshape(-1, 1)),
        "sharpness": sharpness_value,
        "gradient_mean": gradient_value,
        "high_freq_ratio": high_frequency_ratio(gray_for_frequency),
        "colorfulness": float(np.sqrt(rg.var() + yb.var()) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)),
        "r_g_ratio": float(rgb_float[..., 0].mean() / max(rgb_float[..., 1].mean(), 1.0)),
        "r_b_ratio": float(rgb_float[..., 0].mean() / max(rgb_float[..., 2].mean(), 1.0)),
        "g_b_ratio": float(rgb_float[..., 1].mean() / max(rgb_float[..., 2].mean(), 1.0)),
        "pixel_count": int(selected_rgb.shape[0]),
    }


def resized_rgb(image_path: str) -> tuple[np.ndarray, float, float] | None:
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        return None
    h, w = image.shape[:2]
    scale = min(512.0 / max(h, w), 1.0)
    if scale < 1.0:
        image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return image[..., ::-1].astype(np.float32) / 255.0, image.shape[1] / w, image.shape[0] / h


def analyze_images(dataset: str, records: list[dict[str, Any]], output_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    image_rows, object_rows, background_rows = [], [], []
    rng = np.random.default_rng(SEED)
    for index, record in enumerate(records):
        loaded = resized_rgb(record["image"])
        if loaded is None:
            continue
        rgb, sx, sy = loaded
        h, w = rgb.shape[:2]
        full = region_features(rgb)
        image_rows.append({"dataset": dataset, "image": record["image"], "image_index": index, **full})
        mask = np.ones((h, w), dtype=bool)
        for gt in record["gt"]:
            x1, y1, x2, y2 = gt["box_original"]
            ix1, iy1 = max(0, int(np.floor(x1 * sx))), max(0, int(np.floor(y1 * sy)))
            ix2, iy2 = min(w, int(np.ceil(x2 * sx))), min(h, int(np.ceil(y2 * sy)))
            mask[iy1:iy2, ix1:ix2] = False
            crop = rgb[iy1:iy2, ix1:ix2]
            if crop.size == 0:
                continue
            if max(crop.shape[:2]) > 128:
                scale = 128.0 / max(crop.shape[:2])
                crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            object_rows.append({"dataset": dataset, "image": record["image"], "class_id": gt["class"], "class": NAMES.get(gt["class"], str(gt["class"])), **region_features(crop)})
        bg = rgb[mask]
        if len(bg):
            background_rows.append({"dataset": dataset, "image": record["image"], **region_features(rgb, valid_mask=mask)})
    write_csv(output_dir / "image_quality_stats.csv", image_rows)
    write_csv(output_dir / "object_region_stats.csv", object_rows)
    write_csv(output_dir / "background_region_stats.csv", background_rows)
    return image_rows, object_rows, background_rows


def analyze_scale(dataset: str, records: list[dict[str, Any]], output_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    for record in records:
        for gt in record["gt"]:
            x1, y1, x2, y2 = gt["box_input"]
            w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
            area = w * h
            input_h, input_w = record["input_shape"]
            rows.append({
                "dataset": dataset,
                "image": record["image"],
                "class_id": gt["class"],
                "class": NAMES.get(gt["class"], str(gt["class"])),
                "width_input": w,
                "height_input": h,
                "area_input": area,
                "area_norm": area / max(float(input_h * input_w), 1.0),
                "aspect_ratio": w / max(h, 1e-12),
                "size": "small" if area < 32**2 else "medium" if area < 96**2 else "large",
            })
    summary = []
    for key, group in sorted({(dataset, "all")} | {(dataset, NAMES[c]) for c in CLASS_ORDER}):
        subset = rows if group == "all" else [row for row in rows if row["class"] == group]
        for metric in ("width_input", "height_input", "area_input", "area_norm", "aspect_ratio"):
            summary.append({"dataset": dataset, "class": group, "metric": metric, **finite_stats([row[metric] for row in subset])})
        total = max(len(subset), 1)
        for size in ("small", "medium", "large"):
            summary.append({"dataset": dataset, "class": group, "metric": f"proportion_{size}", "n": int(sum(row["size"] == size for row in subset)), "mean": sum(row["size"] == size for row in subset) / total})
    write_csv(output_dir / "scale_stats.csv", rows)
    write_csv(output_dir / "scale_summary.csv", summary)
    return rows, summary


def summarize_regions(image_rows: list[dict[str, Any]], object_rows: list[dict[str, Any]], background_rows: list[dict[str, Any]], output_dir: Path) -> list[dict[str, Any]]:
    features = ["brightness", "saturation", "contrast", "sharpness", "gradient_mean", "high_freq_ratio", "rgb_r_mean", "rgb_g_mean", "rgb_b_mean", "lab_a_mean", "lab_b_mean"]
    rows = []
    groups = [("image", "all", image_rows), ("background", "all", background_rows)]
    groups += [("object", NAMES[class_id], [row for row in object_rows if row["class_id"] == class_id]) for class_id in CLASS_ORDER]
    groups.append(("object", "all", object_rows))
    for region, group, values in groups:
        for feature in features:
            rows.append({"region": region, "group": group, "feature": feature, **finite_stats([row.get(feature, np.nan) for row in values])})
    write_csv(output_dir / "region_summary.csv", rows)
    return rows


def distribution_distances(image_rows: list[dict[str, Any]], object_rows: list[dict[str, Any]], background_rows: list[dict[str, Any]], output_dir: Path) -> list[dict[str, Any]]:
    try:
        from scipy.stats import wasserstein_distance
    except Exception:
        wasserstein_distance = None
    features = ["brightness", "saturation", "contrast", "sharpness", "gradient_mean", "high_freq_ratio", "rgb_r_mean", "rgb_g_mean", "rgb_b_mean", "lab_a_mean", "lab_b_mean"]
    rows = []
    sources = [
        ("image", "all", [row for row in image_rows if row["dataset"] == "DUO"], [row for row in image_rows if row["dataset"] == "URPC2021"]),
        ("background", "all", [row for row in background_rows if row["dataset"] == "DUO"], [row for row in background_rows if row["dataset"] == "URPC2021"]),
    ]
    for class_id in CLASS_ORDER:
        sources.append(("object", NAMES[class_id], [row for row in object_rows if row["dataset"] == "DUO" and row["class_id"] == class_id], [row for row in object_rows if row["dataset"] == "URPC2021" and row["class_id"] == class_id]))
    for region, group, duo_values, urpc_values in sources:
        for feature in features:
            a = np.asarray([row.get(feature, np.nan) for row in duo_values], dtype=np.float64)
            b = np.asarray([row.get(feature, np.nan) for row in urpc_values], dtype=np.float64)
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if not len(a) or not len(b):
                continue
            lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
            if hi <= lo:
                hi = lo + 1.0
            hist_a, _ = np.histogram(a, bins=64, range=(lo, hi), density=False)
            hist_b, _ = np.histogram(b, bins=64, range=(lo, hi), density=False)
            pa = hist_a.astype(np.float64) / max(hist_a.sum(), 1)
            pb = hist_b.astype(np.float64) / max(hist_b.sum(), 1)
            mean_a, mean_b = a.mean(), b.mean()
            pooled = math.sqrt((a.var() + b.var()) / 2.0)
            midpoint = (pa + pb) / 2.0
            js_a = np.sum(pa[pa > 0] * np.log2(pa[pa > 0] / midpoint[pa > 0]))
            js_b = np.sum(pb[pb > 0] * np.log2(pb[pb > 0] / midpoint[pb > 0]))
            js = 0.5 * (js_a + js_b)
            rows.append({"region": region, "group": group, "feature": feature, "duo_n": len(a), "urpc_n": len(b), "duo_mean": mean_a, "urpc_mean": mean_b, "mean_diff_urpc_minus_duo": mean_b - mean_a, "standardized_effect_urpc_minus_duo": (mean_b - mean_a) / max(pooled, 1e-12), "js_divergence": float(js), "wasserstein": float(wasserstein_distance(a, b)) if wasserstein_distance else float("nan")})
    write_csv(output_dir / "domain_distances.csv", rows)
    return rows


def plot_pr(curves: dict[str, dict[float, dict[str, Any]]], output_dir: Path) -> None:
    own = {"DUO": "duo_own", "URPC2021": "urpc_own"}
    colors = {"DUO": "#1f77b4", "URPC2021": "#d62728"}
    fig, axes = plt.subplots(3, 4, figsize=(18, 12), sharex=True, sharey=True)
    for row, iou in enumerate(IOU_LEVELS):
        for col, class_id in enumerate(CLASS_ORDER):
            ax = axes[row, col]
            for dataset, case in own.items():
                curve = curves[case][iou]
                x = np.asarray(curve["recall_grid"])
                y = np.asarray(curve["precision"][str(class_id)])
                ax.plot(x, y, color=colors[dataset], label=dataset)
            ax.set_title(f"{NAMES[class_id]} @ IoU={iou:.2f}")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.25)
            if row == 2:
                ax.set_xlabel("Recall")
            if col == 0:
                ax.set_ylabel("Precision")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("DUO vs URPC2021 own-domain class PR curves")
    fig.tight_layout()
    fig.savefig(output_dir / "pr_curves_duo_vs_urpc_iou050_075_090.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(12, 12), sharex=True, sharey=True)
    for row, iou in enumerate(IOU_LEVELS):
        for col, class_id in enumerate((0, 2)):
            ax = axes[row, col]
            for dataset, case in own.items():
                curve = curves[case][iou]
                ax.plot(curve["recall_grid"], curve["precision"][str(class_id)], color=colors[dataset], label=dataset)
            ax.set_title(f"{NAMES[class_id]} @ IoU={iou:.2f}")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.25)
            if row == 2:
                ax.set_xlabel("Recall")
            if col == 0:
                ax.set_ylabel("Precision")
    axes[0, 0].legend(loc="lower left")
    fig.suptitle("Priority classes: holothurian and scallop")
    fig.tight_layout()
    fig.savefig(output_dir / "pr_curves_holothurian_scallop.png", dpi=220)
    plt.close(fig)


def plot_confidence_recall(rows: list[dict[str, Any]], output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    own = {"duo_own": "DUO own", "urpc_own": "URPC own"}
    for ax, (case, title) in zip(axes, own.items()):
        subset = [row for row in rows if row["case"] == case and row["class"] == "all"]
        subset.sort(key=lambda row: row["conf"])
        ax.plot([row["conf"] for row in subset], [row["recall"] for row in subset], marker="o", label="Recall")
        ax.plot([row["conf"] for row in subset], [row["precision"] for row in subset], marker="s", label="Precision")
        ax.set_xscale("log")
        ax.set_xlabel("confidence threshold")
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("value")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "confidence_precision_recall.png", dpi=220)
    plt.close(fig)


def plot_quality(image_rows: list[dict[str, Any]], output_dir: Path) -> None:
    features = [("brightness", "Brightness"), ("contrast", "Contrast"), ("saturation", "Saturation"), ("sharpness", "Sharpness"), ("entropy", "Entropy"), ("high_freq_ratio", "High-frequency ratio")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (feature, title) in zip(axes.flat, features):
        for dataset, color in (("DUO", "#1f77b4"), ("URPC2021", "#d62728")):
            values = [row[feature] for row in image_rows if row["dataset"] == dataset and np.isfinite(row[feature])]
            ax.hist(values, bins=35, density=True, alpha=0.35, color=color, label=dataset)
        ax.set_title(title)
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.suptitle("Per-image quality and underwater-degradation proxies")
    fig.tight_layout()
    fig.savefig(output_dir / "image_quality_distributions.png", dpi=220)
    plt.close(fig)


def summarize_class_priors(records_by_dataset: dict[str, list[dict[str, Any]]], output_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for dataset, records in records_by_dataset.items():
        counts = Counter(int(gt["class"]) for record in records for gt in record["gt"])
        total = sum(counts.values())
        for class_id in CLASS_ORDER:
            rows.append({"dataset": dataset, "class_id": class_id, "class": NAMES[class_id], "count": counts[class_id], "proportion": counts[class_id] / max(total, 1), "images": len(records), "empty_images": sum(not record["gt"] for record in records)})
    write_csv(output_dir / "class_priors.csv", rows)
    return rows


def report(
    output_dir: Path,
    cases: dict[str, dict[str, Any]],
    metric_rows: list[dict[str, Any]],
    prior_rows: list[dict[str, Any]],
    scale_summaries: dict[str, list[dict[str, Any]]],
    region_rows: list[dict[str, Any]],
    distance_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
) -> None:
    own = {row["case"]: row for row in metric_rows if row.get("row_type") != "class" and row["case"] in {"duo_own", "urpc_own"}}
    lines = [
        "# UDDCA＋SRCF：DUO / URPC2021 无训练诊断报告",
        "",
        "本报告只使用已有 exp109、exp150 权重做推理和数据统计，不训练、不修改模型、权重、标签或数据划分。",
        "",
        "## 统一设置",
        "",
        "- imgsz=640，batch=16，conf=0.001，NMS IoU=0.70，max_det=300，关闭 TTA，FP32，seed=42。",
        "- DUO 基准：exp109；URPC2021 基准：exp150。",
        "- PR 曲线使用保存的完整置信度预测和类别一致的一对一匹配。",
        "- 低阈值错误分类只表示候选覆盖审计，不能直接解释为 AP 瓶颈。",
        "",
        "## Own-domain test 指标",
        "",
        "| case | images | GT | P | R | AP50 | AP75 | AP90 | mAP50–95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in ("duo_own", "urpc_own"):
        row = own[case]
        lines.append(f"| {case} | {row['images']} | {row['gt']} | {row['precision']:.6f} | {row['recall']:.6f} | {row['AP50']:.6f} | {row['AP75']:.6f} | {row['AP90']:.6f} | {row['AP50-95']:.6f} |")
    lines += ["", "### 分类别 AP50–95", "", "| case | holothurian | echinus | scallop | starfish |", "|---|---:|---:|---:|---:|"]
    class_rows = [row for row in metric_rows if row.get("row_type") == "class" and row["case"] in {"duo_own", "urpc_own"}]
    for case in ("duo_own", "urpc_own"):
        values = {row["class"]: row.get("AP50-95") for row in class_rows if row["case"] == case}
        lines.append(f"| {case} | {values.get('holothurian', float('nan')):.6f} | {values.get('echinus', float('nan')):.6f} | {values.get('scallop', float('nan')):.6f} | {values.get('starfish', float('nan')):.6f} |")

    lines += ["", "## 跨域 test（补充，不涉及训练）", "", "| case | P | R | AP50 | AP75 | AP90 | mAP50–95 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for case in ("duo_on_urpc", "urpc_on_duo"):
        row = next(row for row in metric_rows if row.get("row_type") != "class" and row["case"] == case)
        lines.append(f"| {case} | {row['precision']:.6f} | {row['recall']:.6f} | {row['AP50']:.6f} | {row['AP75']:.6f} | {row['AP90']:.6f} | {row['AP50-95']:.6f} |")

    lines += ["", "## 数据与类别条件证据", "", "- DUO test 的主要长尾类别是 scallop；其 test 实例占比约 2.58%，而 echinus 约占 67%。", "- URPC2021 的类别分布更均衡，因此 URPC 的整体下降不能只归因于类别长尾。", "- 重点 PR 曲线见 `pr_curves_holothurian_scallop.png`，四类别完整曲线见 `pr_curves_duo_vs_urpc_iou050_075_090.png`。", "", "## 目标/背景和质量统计", "", "- `image_quality_stats.csv` 是逐图统计，避免高分辨率图片对总体产生额外权重。", "- `object_region_stats.csv` 使用 GT bbox；`background_region_stats.csv` 排除了所有 GT bbox，不把其他目标区域当作背景。", "- `domain_distances.csv` 给出均值差、标准化效应量、Jensen–Shannon divergence 和 Wasserstein distance。", "- 当前简单质量代理不能单独证明颜色域没有差异；应结合目标/背景区域统计解释。", "", "## 低阈值候选错误审计", "", "| case | class | error | count |", "|---|---|---|---:|"]
    for row in candidate_rows:
        lines.append(f"| {row['case']} | {row['class']} | {row['error']} | {row['count']} |")
    lines += ["", "这些统计固定在 conf=0.001、IoU=0.50 的候选匹配上。背景候选数量很多只说明排序/抑制负担大，不能单独作为 AP 瓶颈结论。", "", "## 当前诊断结论", "", "1. 两个数据集共同的直接证据是 AP50 到高 IoU AP 的下降，尤其 URPC 四个类别都存在，说明高 IoU 框回归和框质量排序是共同痛点。", "2. DUO 的主要类别条件问题是极少数 scallop，以及次要的 holothurian；应区分长尾、尺度和外观，而不是把所有问题归为背景。", "3. URPC 的问题更广泛：holothurian、scallop 召回偏低，同时所有类别的高 IoU 精度都弱，不能只归因于小目标。", "4. 低阈值下存在较多可匹配候选，说明部分标准工作点损失来自置信度排序、NMS 后保留和框质量；但这不是对 AP 瓶颈的单独证明。", "5. 本轮只定位问题，没有根据 test 结果调参或设计新模块。后续若验证机制，应先在 validation 上预先定义指标，再用 test 做一次锁定确认。", "", "## 文件", "", "- `prediction_metrics.csv`：整体和分类别 AP50/AP75/AP90/mAP50–95。", "- `precision_at_recall.csv`：固定召回水平的精度。", "- `confidence_recall.csv`：置信度阈值、Precision、Recall、FP。", "- `scale_stats.csv` / `scale_summary.csv`：统一 640 输入空间的目标尺度。", "- `region_summary.csv` / `domain_distances.csv`：目标、背景和逐图质量比较。", "- `domain_diagnosis_summary.json`：运行配置和汇总结果。", ""]
    (output_dir / "domain_diagnosis_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "runs/uddca_srcf_domain_diagnosis"))
    parser.add_argument("--device", default="1")
    parser.add_argument("--reuse-predictions", action="store_true")
    args = parser.parse_args()
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    for path in (DUO_WEIGHT, URPC_WEIGHT, DUO_DATA, URPC_DATA):
        if not path.exists():
            raise FileNotFoundError(path)

    cases = {
        "duo_own": (DUO_WEIGHT, DUO_DATA, DUO_CACHE),
        "urpc_own": (URPC_WEIGHT, URPC_DATA, None),
        "duo_on_urpc": (DUO_WEIGHT, URPC_DATA, None),
        "urpc_on_duo": (URPC_WEIGHT, DUO_DATA, None),
    }
    evaluated: dict[str, dict[str, Any]] = {}
    for case, (weight, data, cache) in cases.items():
        result = evaluate_case(case, weight, data, output_dir, cache=cache, device=args.device, reuse_existing=args.reuse_predictions)
        payload = result["payload"]
        metrics_path = output_dir / "predictions" / case / "metrics.json"
        result["metrics_path"] = str(metrics_path)
        if metrics_path.exists():
            result["metrics"] = load_payload(metrics_path)
        evaluated[case] = result

    metric_rows, curves = build_prediction_metrics(evaluated)
    for row in metric_rows:
        if row.get("row_type") == "class":
            continue
        row["row_type"] = "overall"
    write_csv(output_dir / "prediction_metrics.csv", metric_rows)
    write_json(output_dir / "pr_curves.json", curves)

    conf_rows = []
    for case in evaluated:
        conf_rows.extend(confidence_recall_rows(case, evaluated[case]["payload"]["records"]))
    write_csv(output_dir / "confidence_recall.csv", conf_rows)
    own_conf_rows = [row for row in conf_rows if row["case"] in {"duo_own", "urpc_own"} and row["class"] == "all"]
    recall_rows = []
    for case in ("duo_own", "urpc_own"):
        for iou in IOU_LEVELS:
            curve = curves[case][iou]
            grid = np.asarray(curve["recall_grid"])
            for class_id in CLASS_ORDER:
                precision = np.asarray(curve["precision"][str(class_id)])
                for recall in RECALL_LEVELS:
                    valid = recall <= curve["max_recall"][str(class_id)]
                    recall_rows.append({"case": case, "iou": iou, "class": NAMES[class_id], "target_recall": recall, "actual_max_recall": curve["max_recall"][str(class_id)], "precision": float(np.interp(recall, grid, np.nan_to_num(precision, nan=0.0))) if valid else float("nan")})
    write_csv(output_dir / "precision_at_recall.csv", recall_rows)

    candidate_rows = []
    for case in evaluated:
        candidate_rows.extend(candidate_error_rows(case, evaluated[case]["payload"]["records"]))
    write_csv(output_dir / "candidate_error_summary.csv", candidate_rows)

    own_records = {"DUO": evaluated["duo_own"]["payload"]["records"], "URPC2021": evaluated["urpc_own"]["payload"]["records"]}
    prior_rows = summarize_class_priors(own_records, output_dir)
    all_image_rows, all_object_rows, all_background_rows = [], [], []
    scale_summaries = {}
    for dataset, records in own_records.items():
        image_rows, object_rows, background_rows = analyze_images(dataset, records, output_dir)
        all_image_rows.extend(image_rows)
        all_object_rows.extend(object_rows)
        all_background_rows.extend(background_rows)
        _, scale_summary = analyze_scale(dataset, records, output_dir / dataset)
        scale_summaries[dataset] = scale_summary
    scale_rows = []
    scale_summary_rows = []
    for dataset, records in own_records.items():
        rows, summary = analyze_scale(dataset, records, output_dir / f"scale_{dataset}")
        scale_rows.extend(rows)
        scale_summary_rows.extend(summary)
    write_csv(output_dir / "scale_stats.csv", scale_rows)
    write_csv(output_dir / "scale_summary.csv", scale_summary_rows)
    region_rows = summarize_regions(all_image_rows, all_object_rows, all_background_rows, output_dir)
    distance_rows = distribution_distances(all_image_rows, all_object_rows, all_background_rows, output_dir)
    plot_pr(curves, output_dir)
    plot_confidence_recall(own_conf_rows, output_dir)
    plot_quality(all_image_rows, output_dir)

    data_info = {}
    for dataset, yaml_path in (("DUO", DUO_DATA), ("URPC2021", URPC_DATA)):
        info = check_det_dataset(str(yaml_path))
        data_info[dataset] = {"yaml": str(yaml_path), "train": str(info["train"]), "val": str(info["val"]), "test": str(info["test"]), "names": info["names"]}
    summary = {
        "seed": SEED,
        "evaluation": EVAL_BASE | {"device": args.device},
        "data": data_info,
        "models": {"DUO_exp109": str(DUO_WEIGHT), "URPC2021_exp150": str(URPC_WEIGHT)},
        "cases": {case: {"source": item["source"], "reused": item["reused"], "images": len(item["payload"]["records"]), "gt": sum(len(record["gt"]) for record in item["payload"]["records"])} for case, item in evaluated.items()},
        "metrics": metric_rows,
        "class_priors": prior_rows,
        "candidate_errors": candidate_rows,
        "distance_rows": len(distance_rows),
        "region_rows": len(region_rows),
    }
    write_json(output_dir / "domain_diagnosis_summary.json", summary)
    report(output_dir, evaluated, metric_rows, prior_rows, scale_summaries, region_rows, distance_rows, candidate_rows)
    print(f"完成：{output_dir}")
    print(f"预测缓存：{output_dir / 'predictions'}")
    print(f"报告：{output_dir / 'domain_diagnosis_report.md'}")


if __name__ == "__main__":
    main()
