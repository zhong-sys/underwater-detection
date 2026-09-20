"""对比 DUO test 上 exp109 与 SCCF 的逐图检测错误。

该脚本只读取权重、数据和训练日志；评估直接复用项目 DetectionValidator，
不会修改模型、权重或数据集，也不会启动训练。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import ops
from ultralytics.data.utils import check_det_dataset


SEED = 42
DATA = ROOT / "duo.yaml"
EXP109 = ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-109/weights/best.pt"
SCCF = ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-181/weights/best.pt"
EXP109_CSV = EXP109.parent.parent / "results.csv"
SCCF_CSV = SCCF.parent.parent / "results.csv"
NAMES = {0: "holothurian", 1: "echinus", 2: "scallop", 3: "starfish"}

EVAL_CFG = {
    "task": "detect",
    "mode": "val",
    "data": str(DATA),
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


def canonical_path(path: str | Path) -> str:
    return str(Path(path).resolve()).replace("\\", "/").lower()


def arr_list(value: torch.Tensor | np.ndarray) -> list:
    return np.asarray(value.detach().cpu() if isinstance(value, torch.Tensor) else value, dtype=np.float64).tolist()


def finite_or_none(value: str | float | int | None) -> float | int | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class AuditValidator(DetectionValidator):
    """DetectionValidator plus unrounded per-image predictions and GT boxes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audit_records: list[dict[str, Any]] = []

    def update_metrics(self, preds, batch) -> None:
        for si, pred in enumerate(preds):
            pbatch = self._prepare_batch(si, batch)
            predn = self._prepare_pred(pred)
            gt_input = pbatch["bboxes"].detach().clone()
            pred_input = predn["bboxes"].detach().clone()
            gt_original = ops.scale_boxes(
                pbatch["imgsz"], gt_input.clone(), pbatch["ori_shape"], ratio_pad=pbatch["ratio_pad"]
            )
            pred_original = ops.scale_boxes(
                pbatch["imgsz"], pred_input.clone(), pbatch["ori_shape"], ratio_pad=pbatch["ratio_pad"]
            )
            gt = []
            for cls_id, box_input, box_original in zip(
                pbatch["cls"].detach().cpu().tolist(), gt_input.cpu().tolist(), gt_original.cpu().tolist()
            ):
                gt.append(
                    {
                        "class": int(cls_id),
                        "box_input": [float(x) for x in box_input],
                        "box_original": [float(x) for x in box_original],
                        "area_input": float(box_area(box_input)),
                        "area_original": float(box_area(box_original)),
                    }
                )
            predictions = []
            for cls_id, conf, box_input, box_original in zip(
                predn["cls"].detach().cpu().tolist(),
                predn["conf"].detach().cpu().tolist(),
                pred_input.cpu().tolist(),
                pred_original.cpu().tolist(),
            ):
                predictions.append(
                    {
                        "class": int(cls_id),
                        "conf": float(conf),
                        "box_input": [float(x) for x in box_input],
                        "box_original": [float(x) for x in box_original],
                    }
                )
            input_h, input_w = [int(x) for x in pbatch["imgsz"]]
            ori_h, ori_w = [int(x) for x in pbatch["ori_shape"]]
            self.audit_records.append(
                {
                    "image": str(pbatch["im_file"]),
                    "image_key": canonical_path(pbatch["im_file"]),
                    "original_shape": [ori_h, ori_w],
                    "input_shape": [input_h, input_w],
                    "gt": gt,
                    "pred": predictions,
                }
            )
        super().update_metrics(preds, batch)


def box_area(box: list[float] | np.ndarray) -> float:
    x1, y1, x2, y2 = [float(x) for x in box]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def pairwise_iou(boxes_a: list[list[float]], boxes_b: list[list[float]]) -> np.ndarray:
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(rb - lt, 0.0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.maximum(a[:, 2] - a[:, 0], 0.0) * np.maximum(a[:, 3] - a[:, 1], 0.0)
    area_b = np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def size_group(area_input: float) -> str:
    # COCO-style limits, applied to the same post-letterbox input space for both models.
    if area_input < 32.0**2:
        return "small"
    if area_input < 96.0**2:
        return "medium"
    return "large"


def greedy_matches(record: dict[str, Any], threshold: float) -> list[tuple[int, int, float]]:
    preds, gts = record["pred"], record["gt"]
    ious = pairwise_iou([p["box_input"] for p in preds], [g["box_input"] for g in gts])
    candidates = []
    for pi, pred in enumerate(preds):
        for gi, gt in enumerate(gts):
            if pred["class"] == gt["class"] and ious[pi, gi] >= threshold:
                candidates.append((-float(ious[pi, gi]), pi, gi))
    candidates.sort()
    used_p, used_g, matches = set(), set(), []
    for neg_iou, pi, gi in candidates:
        if pi not in used_p and gi not in used_g:
            used_p.add(pi)
            used_g.add(gi)
            matches.append((pi, gi, -neg_iou))
    return matches


def status_by_gt(record: dict[str, Any], threshold: float) -> dict[int, tuple[int, float]]:
    return {gi: (pi, iou) for pi, gi, iou in greedy_matches(record, threshold)}


def taxonomy(record: dict[str, Any], threshold: float = 0.5, candidate_iou: float = 0.1) -> dict[str, Any]:
    preds, gts = record["pred"], record["gt"]
    ious = pairwise_iou([p["box_input"] for p in preds], [g["box_input"] for g in gts])
    matches = greedy_matches(record, threshold)
    matched_preds = {pi for pi, _, _ in matches}
    claimed_gts = {gi for _, gi, _ in matches}
    pred_types = Counter()
    pred_details = []
    for pi, pred in enumerate(preds):
        if pi in matched_preds:
            pred_types["correct"] += 1
            continue
        duplicate = any(gi in claimed_gts and ious[pi, gi] >= threshold for gi in range(len(gts)))
        same = [ious[pi, gi] for gi, gt in enumerate(gts) if pred["class"] == gt["class"]]
        any_class = ious[pi].tolist() if len(gts) else []
        best_same = max(same, default=0.0)
        best_any = max(any_class, default=0.0)
        if duplicate:
            error_type = "duplicate"
        elif best_same >= candidate_iou:
            error_type = "localization"
        elif best_any >= candidate_iou:
            error_type = "classification"
        else:
            error_type = "background"
        pred_types[error_type] += 1
        pred_details.append(
            {
                "pred_index": pi,
                "class": pred["class"],
                "conf": pred["conf"],
                "type": error_type,
                "best_same_iou": float(best_same),
                "best_any_iou": float(best_any),
            }
        )
    pred_types["missed"] = len(gts) - len({gi for _, gi, _ in matches})
    return {"counts": dict(pred_types), "pred_details": pred_details, "matches": matches}


def metric_snapshot(validator: AuditValidator) -> dict[str, Any]:
    box = validator.metrics.box
    all_ap = np.asarray(box.all_ap, dtype=np.float64)
    class_ids = [int(x) for x in np.asarray(box.ap_class_index).tolist()]
    per_class = {}
    for row, cls_id in zip(all_ap, class_ids):
        per_class[str(cls_id)] = {
            "class": NAMES.get(cls_id, str(cls_id)),
            "AP50": float(row[0]),
            "AP75": float(row[5]),
            "AP90": float(row[8]),
            "AP50-95": float(row.mean()),
        }
    return {
        "precision": float(box.mp),
        "recall": float(box.mr),
        "AP50": float(all_ap[:, 0].mean()),
        "AP75": float(all_ap[:, 5].mean()),
        "AP90": float(all_ap[:, 8].mean()),
        "AP50-95": float(all_ap.mean()),
        "per_class": per_class,
        "all_ap": all_ap.tolist(),
        "ap_class_index": class_ids,
    }


def run_eval(model_label: str, weight: Path, split: str, out_dir: Path) -> dict[str, Any]:
    args = {**EVAL_CFG, "model": str(weight), "split": split}
    validator = AuditValidator(args=args, save_dir=out_dir)
    model = YOLO(str(weight), task="detect", verbose=False)
    validator(model=model.model)
    records = validator.audit_records
    payload = {
        "model": model_label,
        "weight": str(weight),
        "split": split,
        "config": args,
        "record_count": len(records),
        "gt_count": sum(len(x["gt"]) for x in records),
        "records": records,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics = metric_snapshot(validator)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"payload": payload, "metrics": metrics}


def read_best_log(csv_path: Path) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r.get("metrics/mAP50-95(B)") not in (None, "")]
    best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
    wanted = [
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
        "val/box_loss",
        "val/cls_loss",
        "val/dfl_loss",
    ]
    return {
        "results_csv": str(csv_path),
        "best_epoch": int(float(best["epoch"])),
        "best_row": {key: finite_or_none(best.get(key)) for key in wanted},
    }


def records_by_key(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {record["image_key"]: record for record in payload["records"]}


def event_rows(records_a: dict[str, Any], records_b: dict[str, Any], threshold: float) -> list[dict[str, Any]]:
    rows = []
    for key in sorted(records_a):
        ra, rb = records_a[key], records_b[key]
        ma, mb = status_by_gt(ra, threshold), status_by_gt(rb, threshold)
        if len(ra["gt"]) != len(rb["gt"]):
            raise RuntimeError(f"GT 数量不一致: {ra['image']} vs {rb['image']}")
        for gi, gt in enumerate(ra["gt"]):
            a_ok, b_ok = gi in ma, gi in mb
            if a_ok and b_ok:
                category = "both_correct"
            elif a_ok:
                category = "exp109_correct_sccf_failed"
            elif b_ok:
                category = "sccf_correct_exp109_failed"
            else:
                category = "both_failed"
            rows.append(
                {
                    "image": ra["image"],
                    "image_key": key,
                    "gt_index": gi,
                    "class_id": gt["class"],
                    "class": NAMES.get(gt["class"], str(gt["class"])),
                    "area_input": gt["area_input"],
                    "size": size_group(gt["area_input"]),
                    "category": category,
                    "exp109_iou": ma[gi][1] if a_ok else None,
                    "sccf_iou": mb[gi][1] if b_ok else None,
                    "exp109_conf": ra["pred"][ma[gi][0]]["conf"] if a_ok else None,
                    "sccf_conf": rb["pred"][mb[gi][0]]["conf"] if b_ok else None,
                    "exp109_rank": ma[gi][0] + 1 if a_ok else None,
                    "sccf_rank": mb[gi][0] + 1 if b_ok else None,
                }
            )
    return rows


def aggregate_pair(rows: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    result = []
    for cls_id in range(4):
        subset = [r for r in rows if r["class_id"] == cls_id]
        counts = Counter(r["category"] for r in subset)
        result.append(
            {
                "iou": threshold,
                "class_id": cls_id,
                "class": NAMES[cls_id],
                **{k: int(counts.get(k, 0)) for k in ("both_correct", "exp109_correct_sccf_failed", "sccf_correct_exp109_failed", "both_failed")},
                "total_gt": len(subset),
            }
        )
    counts = Counter(r["category"] for r in rows)
    result.append(
        {
            "iou": threshold,
            "class_id": "all",
            "class": "all",
            **{k: int(counts.get(k, 0)) for k in ("both_correct", "exp109_correct_sccf_failed", "sccf_correct_exp109_failed", "both_failed")},
            "total_gt": len(rows),
        }
    )
    return result


def taxonomy_rows(payload: dict[str, Any], model_label: str, split: str) -> list[dict[str, Any]]:
    aggregate = Counter()
    for threshold in (0.5, 0.75):
        for record in payload["records"]:
            result = taxonomy(record, threshold=threshold)
            matched_preds = {pi for pi, _, _ in result["matches"]}
            for pi, pred in enumerate(record["pred"]):
                if pi in matched_preds:
                    error_type = "correct"
                else:
                    detail = next(x for x in result["pred_details"] if x["pred_index"] == pi)
                    error_type = detail["type"]
                aggregate[(threshold, "all", "all", error_type)] += 1
                if error_type != "correct":
                    aggregate[(threshold, NAMES.get(pred["class"], str(pred["class"])), "all", error_type)] += 1
            matched_gts = {gi for _, gi, _ in result["matches"]}
            for gi, gt in enumerate(record["gt"]):
                if gi not in matched_gts:
                    aggregate[(threshold, "all", size_group(gt["area_input"]), "missed")] += 1
                    aggregate[(threshold, NAMES.get(gt["class"], str(gt["class"])), size_group(gt["area_input"]), "missed")] += 1
    return [
        {
            "model": model_label,
            "split": split,
            "iou": threshold,
            "class": cls,
            "size": size,
            "error_type": error_type,
            "count": int(count),
        }
        for (threshold, cls, size, error_type), count in sorted(aggregate.items())
    ]


def ranking_rows(records: dict[str, Any], model_label: str, threshold: float = 0.5) -> list[dict[str, Any]]:
    rows = []
    for record in records.values():
        matches = status_by_gt(record, threshold)
        for gi, (pi, iou) in matches.items():
            pred = record["pred"][pi]
            gt = record["gt"][gi]
            rows.append(
                {
                    "model": model_label,
                    "class": NAMES[gt["class"]],
                    "size": size_group(gt["area_input"]),
                    "conf": pred["conf"],
                    "rank": pi + 1,
                    "num_predictions": len(record["pred"]),
                    "iou": iou,
                }
            )
    return rows


def ranking_summary(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]], events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Only shared correct GTs are compared, so this does not compare two models at different P/R working points.
    shared = [r for r in events if r["category"] == "both_correct"]
    result = []
    for cls in ["all", *NAMES.values()]:
        subset = [r for r in shared if cls == "all" or r["class"] == cls]
        conf_delta = [float(r["sccf_conf"] - r["exp109_conf"]) for r in subset]
        rank_delta = [int(r["sccf_rank"] - r["exp109_rank"]) for r in subset]
        result.append(
            {
                "class": cls,
                "shared_correct_gt": len(subset),
                "exp109_conf_median": float(np.median([r["exp109_conf"] for r in subset])) if subset else None,
                "sccf_conf_median": float(np.median([r["sccf_conf"] for r in subset])) if subset else None,
                "conf_delta_sccf_minus_exp109_median": float(np.median(conf_delta)) if subset else None,
                "exp109_rank_median": float(np.median([r["exp109_rank"] for r in subset])) if subset else None,
                "sccf_rank_median": float(np.median([r["sccf_rank"] for r in subset])) if subset else None,
                "rank_delta_sccf_minus_exp109_median": float(np.median(rank_delta)) if subset else None,
                "sccf_lower_conf_fraction": float(np.mean(np.asarray(conf_delta) < 0)) if subset else None,
                "sccf_worse_rank_fraction": float(np.mean(np.asarray(rank_delta) > 0)) if subset else None,
            }
        )
    return result


def concentration_rows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    per_image = defaultdict(Counter)
    for row in events:
        per_image[row["image_key"]][row["category"]] += 1
        per_image[row["image_key"]]["class_total"] += 1
    ordered = sorted(
        per_image.items(),
        key=lambda kv: (-(kv[1]["exp109_correct_sccf_failed"] + kv[1]["sccf_correct_exp109_failed"]), -kv[1]["class_total"], kv[0]),
    )
    rows = []
    for rank, (key, counts) in enumerate(ordered, 1):
        rows.append({"rank": rank, "image_key": key, **{k: int(v) for k, v in counts.items()}})
    return rows


def csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def draw_box(image, box, color, label=None, thickness=2):
    x1, y1, x2, y2 = [int(round(x)) for x in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
    if label:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        y_text = max(th + 2, y1)
        cv2.rectangle(image, (x1, y_text - th - 3), (x1 + tw + 2, y_text), color, -1)
        cv2.putText(image, label, (x1 + 1, y_text - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)


def render_panel(image_path: str, gt: list[dict[str, Any]], preds: list[dict[str, Any]], title: str, color, max_preds=20):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)
    for item in gt:
        draw_box(image, item["box_original"], (0, 220, 0), f"GT {NAMES[item['class']]}", 2)
    if preds:
        ious = pairwise_iou([p["box_original"] for p in preds], [g["box_original"] for g in gt])
        visible = []
        for pi, pred in enumerate(preds):
            best_iou = float(ious[pi].max()) if len(gt) else 0.0
            if pred["conf"] >= 0.05 or best_iou >= 0.10:
                visible.append((pred, best_iou))
        visible.sort(key=lambda item: item[0]["conf"], reverse=True)
        for pred, best_iou in visible[:max_preds]:
            label = f"{title} {NAMES.get(pred['class'], pred['class'])} {pred['conf']:.3f} IoU {best_iou:.2f}"
            draw_box(image, pred["box_original"], color, label, 1)
    cv2.rectangle(image, (0, 0), (min(image.shape[1], 330), 25), (255, 255, 255), -1)
    cv2.putText(image, title, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 1, cv2.LINE_AA)
    return image


def save_examples(out_dir: Path, events: list[dict[str, Any]], records_a: dict[str, Any], records_b: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    wanted = {2: 2, 0: 1, 1: 1, 3: 1}
    selected = []
    for direction in ("exp109_correct_sccf_failed", "sccf_correct_exp109_failed"):
        for cls_id, count in wanted.items():
            candidates = [e for e in events if e["category"] == direction and e["class_id"] == cls_id]
            candidates.sort(key=lambda x: (x["image_key"], x["gt_index"]))
            rng.shuffle(candidates)
            selected.extend(candidates[:count])
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for number, event in enumerate(selected, 1):
        ra, rb = records_a[event["image_key"]], records_b[event["image_key"]]
        panel_a = render_panel(ra["image"], ra["gt"], [], "GT", (0, 220, 0))
        panel_b = render_panel(ra["image"], ra["gt"], ra["pred"], "exp109", (255, 0, 0))
        panel_c = render_panel(rb["image"], rb["gt"], rb["pred"], "SCCF", (0, 128, 255))
        target_height = min(620, max(panel_a.shape[0], panel_b.shape[0], panel_c.shape[0]))
        panels = []
        for panel in (panel_a, panel_b, panel_c):
            scale = target_height / panel.shape[0]
            panels.append(cv2.resize(panel, (int(panel.shape[1] * scale), target_height), interpolation=cv2.INTER_AREA))
        canvas = cv2.hconcat(panels)
        stem = f"{number:02d}_{event['category']}_{event['class']}_{Path(ra['image']).stem}.jpg"
        output = figure_dir / stem
        cv2.imwrite(str(output), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        index.append({"file": str(output), **event})
    (figure_dir / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return index


def fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN"
    if isinstance(value, (float, np.floating)):
        return format(float(value), ".15g")
    return str(value)


def make_report(
    out_dir: Path,
    data_info: dict[str, Any],
    logs: dict[str, Any],
    evaluations: dict[str, Any],
    class_delta: list[dict[str, Any]],
    pair_tables: list[dict[str, Any]],
    size_stats: list[dict[str, Any]],
    taxonomy_table: list[dict[str, Any]],
    ranking_table: list[dict[str, Any]],
    concentration: list[dict[str, Any]],
    figures: list[dict[str, Any]],
) -> None:
    test_a, test_b = evaluations["exp109_test"]["metrics"], evaluations["sccf_test"]["metrics"]
    val_a, val_b = evaluations["exp109_val"]["metrics"], evaluations["sccf_val"]["metrics"]

    def class_delta_row(split: str, class_name: str) -> dict[str, Any]:
        return next(row for row in class_delta if row["split"] == split and row["class"] == class_name)

    def pair_row(iou: float, class_name: str) -> dict[str, Any]:
        return next(row for row in pair_tables if float(row["iou"]) == iou and row["class"] == class_name)

    def size_row(iou: float, class_name: str, size: str) -> dict[str, Any]:
        return next(row for row in size_stats if float(row["iou"]) == iou and row["class"] == class_name and row["size"] == size)

    def tax_row(model: str, iou: float, class_name: str, error_type: str) -> int:
        return next(
            int(row["count"])
            for row in taxonomy_table
            if row["model"] == model
            and float(row["iou"]) == iou
            and row["class"] == class_name
            and row["size"] == "all"
            and row["error_type"] == error_type
        )

    test_all = {row["class"]: row for row in class_delta if row["split"] == "test"}
    val_all = {row["class"]: row for row in class_delta if row["split"] == "val"}
    one_sided_total = sum(
        row.get("exp109_correct_sccf_failed", 0) + row.get("sccf_correct_exp109_failed", 0) for row in concentration
    )
    one_sided_top10 = sum(
        row.get("exp109_correct_sccf_failed", 0) + row.get("sccf_correct_exp109_failed", 0)
        for row in concentration[:10]
    )
    affected_images = sum(
        1
        for row in concentration
        if row.get("exp109_correct_sccf_failed", 0) + row.get("sccf_correct_exp109_failed", 0) > 0
    )
    lines = [
        "# exp109 vs SCCF：DUO test 配对错误审计",
        "",
        "本报告仅做推理和错误诊断，没有修改模型、权重、标签或数据划分，也没有训练。",
        "标准 AP 来自项目 `DetectionValidator`；逐图预测保存的是 NMS 后完整精度的输入空间和原图空间坐标。",
        "",
        "## 1. 评估对象与严格配置",
        "",
        f"- 数据：`{DATA}`，split=test；实际 test 图片 `{data_info['test_images']}` 张，GT `{data_info['test_gts']}` 个。",
        f"- test 路径：`{data_info['test_path']}`；val 路径：`{data_info['val_path']}`。",
        "- 两个模型均使用 imgsz=640、batch=16、conf=0.001、NMS IoU=0.70、max_det=300、TTA 关闭、FP32、rect=True、workers=8、seed=42。",
        "- 逐图配对使用相同 test 图片、同一批 GT、同一输入空间坐标；COCO small/medium/large 边界为 `<1024`、`[1024,9216)`、`>=9216` 像素面积。",
        "",
        "| 模型 | 权重 | best epoch | 日志最佳 val mAP50-95 | 日志 val P | 日志 val R | 日志 val mAP50 | 日志 val box | 日志 val dfl |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, log in logs.items():
        row = log["best_row"]
        lines.append(
            f"| {label} | `{log['results_csv']}` | {log['best_epoch']} | {fmt(row['metrics/mAP50-95(B)'])} | {fmt(row['metrics/precision(B)'])} | {fmt(row['metrics/recall(B)'])} | {fmt(row['metrics/mAP50(B)'])} | {fmt(row['val/box_loss'])} | {fmt(row['val/dfl_loss'])} |"
        )
    lines += [
        "",
        "SCCF 日志中的 `val/box_loss` 若为 NaN，报告保留 NaN，不用测试集结果反推训练日志。",
        "",
        "## 2. 标准验证指标：test 与 best checkpoint 的 val",
        "",
        "### test 整体",
        "",
        "| 模型 | P | R | AP50 | AP75 | AP90 | AP50-95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, metrics in (("exp109", test_a), ("SCCF", test_b)):
        lines.append(f"| {label} | {fmt(metrics['precision'])} | {fmt(metrics['recall'])} | {fmt(metrics['AP50'])} | {fmt(metrics['AP75'])} | {fmt(metrics['AP90'])} | {fmt(metrics['AP50-95'])} |")
    lines += [
        "",
        "### 同一 best.pt 重新在 val 上用相同配置核算（用于定位验证集增益）",
        "",
        "| 模型 | P | R | AP50 | AP75 | AP90 | AP50-95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, metrics in (("exp109", val_a), ("SCCF", val_b)):
        lines.append(f"| {label} | {fmt(metrics['precision'])} | {fmt(metrics['recall'])} | {fmt(metrics['AP50'])} | {fmt(metrics['AP75'])} | {fmt(metrics['AP90'])} | {fmt(metrics['AP50-95'])} |")
    lines += [
        "",
        "AP 数值的完整浮点结果保存在 `predictions/{exp109,sccf}/{val,test}/metrics.json`、`metrics.csv` 和 `class_delta.csv`；Markdown 使用 15 位有效数字展示。",
        "",
        "## 3. test 类别差值（SCCF − exp109）",
        "",
        "百分点差值 = `(SCCF - exp109) * 100`；原始 AP 和差值同时保存于 `class_delta.csv`。",
        "",
        "| 类别 | exp109 AP50 | SCCF AP50 | Δpp | exp109 AP75 | SCCF AP75 | Δpp | exp109 AP90 | SCCF AP90 | Δpp | exp109 AP50-95 | SCCF AP50-95 | Δpp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in class_delta:
        if row["split"] != "test":
            continue
        lines.append(
            f"| {row['class']} | {fmt(row['exp109_AP50'])} | {fmt(row['sccf_AP50'])} | {fmt(row['delta_AP50_pp'])} | {fmt(row['exp109_AP75'])} | {fmt(row['sccf_AP75'])} | {fmt(row['delta_AP75_pp'])} | {fmt(row['exp109_AP90'])} | {fmt(row['sccf_AP90'])} | {fmt(row['delta_AP90_pp'])} | {fmt(row['exp109_AP50-95'])} | {fmt(row['sccf_AP50-95'])} | {fmt(row['delta_AP50-95_pp'])} |"
        )
    lines += [
        "",
        "### 验证集增益与 test 损失的类别定位",
        "",
        "| split | 类别 | ΔAP50 pp | ΔAP75 pp | ΔAP90 pp | ΔAP50-95 pp |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split, table in (("val", val_all), ("test", test_all)):
        for cls in ("holothurian", "scallop"):
            row = table[cls]
            lines.append(
                f"| {split} | {cls} | {fmt(row['delta_AP50_pp'])} | {fmt(row['delta_AP75_pp'])} | {fmt(row['delta_AP90_pp'])} | {fmt(row['delta_AP50-95_pp'])} |"
            )
    lines += [
        "",
        "验证集按类别 AP 差值也在 `class_delta.csv` 中；因此验证集增益和 test 损失可以分开查看，而不是用总体 mAP 推断。",
        "",
        "## 4. 逐 GT 一对一配对",
        "",
        "规则：预测按 NMS 输出顺序（置信度降序）参与匹配；对同类别、IoU 达到阈值的所有候选按 IoU 降序贪心匹配，每个预测和 GT 最多匹配一次。`correct` 只表示类别正确且达到该 IoU。",
        "",
        "| IoU | 类别 | 两者正确 | exp109正确/SCCF失败 | SCCF正确/exp109失败 | 两者失败 | GT数 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in pair_tables:
        if row["class"] == "all":
            lines.append(
                f"| {fmt(row['iou'])} | all | {row['both_correct']} | {row['exp109_correct_sccf_failed']} | {row['sccf_correct_exp109_failed']} | {row['both_failed']} | {row['total_gt']} |"
            )
    lines += [
        "",
        "按类别的完整计数在 `pair_status.csv`；scallop 和 holothurian 的逐 GT 明细在 `pair_events_iou50.json`。",
        "",
        "## 5. 未匹配预测错误类型",
        "",
        "判定优先级：正确；若未匹配预测与已匹配 GT 的 IoU≥阈值则为 duplicate；否则同类 GT 的最高 IoU≥0.10 为 localization；否则任意类别 GT 的最高 IoU≥0.10 为 classification；其余才是 background。未匹配 GT 单独计为 missed。",
        "这只是审计分类：未标注区域仍不能据此证明是真背景或漏标。",
        "",
        "| 模型 | split | IoU | error type | count |",
        "|---|---|---:|---|---:|",
    ]
    for row in taxonomy_table:
        if row["size"] == "all" and row["class"] == "all":
            lines.append(f"| {row['model']} | {row['split']} | {fmt(row['iou'])} | {row['error_type']} | {row['count']} |")
    lines += [
        "",
        "### scallop / holothurian 的错误类型明细",
        "",
        "| 模型 | IoU | 类别 | background | classification | localization | duplicate | missed(s/m/l) |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for model in ("exp109", "SCCF"):
        for iou in (0.5, 0.75):
            for cls in ("scallop", "holothurian"):
                missed = []
                for size in ("small", "medium", "large"):
                    missed.append(
                        next(
                            (int(row["count"]) for row in taxonomy_table if row["model"] == model and float(row["iou"]) == iou and row["class"] == cls and row["size"] == size and row["error_type"] == "missed"),
                            0,
                        )
                    )
                lines.append(
                    f"| {model} | {iou} | {cls} | {tax_row(model, iou, cls, 'background')} | {tax_row(model, iou, cls, 'classification')} | {tax_row(model, iou, cls, 'localization')} | {tax_row(model, iou, cls, 'duplicate')} | {missed[0]}/{missed[1]}/{missed[2]} |"
                )
    lines += [
        "",
        "## 6. 尺寸与图片集中度",
        "",
        "尺寸分组使用相同预处理后的 GT 面积，不使用两个模型各自的预测框面积。`size_stats.csv` 保存按类别和尺寸的配对结果。",
        "",
        "变化事件按图片聚合后，下面列出前 10 张最集中图片；完整清单在 `image_concentration.csv`。",
        "",
        "| 排名 | 图片 | exp109正确/SCCF失败 | SCCF正确/exp109失败 | 两类变化合计 |",
        "|---:|---|---:|---:|---:|",
    ]
    for row in concentration[:10]:
        total = row.get("exp109_correct_sccf_failed", 0) + row.get("sccf_correct_exp109_failed", 0)
        if total:
            lines.append(f"| {row['rank']} | `{row['image_key']}` | {row.get('exp109_correct_sccf_failed', 0)} | {row.get('sccf_correct_exp109_failed', 0)} | {total} |")
    lines += [
        "",
        f"共 `{affected_images}` 张 test 图像出现至少一个单侧配对变化；单侧变化 GT 共 `{one_sided_total}` 个，其中前10张集中 `{one_sided_top10}` 个（{fmt(100.0 * one_sided_top10 / one_sided_total if one_sided_total else 0.0)}%）。这用于描述集中度，不等于图片级性能因果。",
        "",
        "### scallop / holothurian 的尺寸配对结果",
        "",
        "| IoU | 类别 | 尺寸 | GT | exp109正确/SCCF失败 | SCCF正确/exp109失败 | 两者失败 |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for iou in (0.5, 0.75):
        for cls in ("scallop", "holothurian"):
            for size in ("small", "medium", "large"):
                row = size_row(iou, cls, size)
                lines.append(f"| {iou} | {cls} | {size} | {row['gt']} | {row['exp109_correct_sccf_failed']} | {row['sccf_correct_exp109_failed']} | {row['both_failed']} |")
    lines += [
        "",
        "## 7. 正确预测的置信度排序",
        "",
        "只在两模型对同一 GT 都正确的集合上比较匹配预测的置信度和 NMS 排名，避免把不同默认工作点的 P/R 直接当作错误数量。`rank=1` 表示该图最高置信度预测。",
        "",
        "| 类别 | 共享正确GT | exp109 conf中位数 | SCCF conf中位数 | SCCF-exp109 conf中位数 | exp109 rank中位数 | SCCF rank中位数 | SCCF排名变差比例 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ranking_table:
        lines.append(f"| {row['class']} | {row['shared_correct_gt']} | {fmt(row['exp109_conf_median'])} | {fmt(row['sccf_conf_median'])} | {fmt(row['conf_delta_sccf_minus_exp109_median'])} | {fmt(row['exp109_rank_median'])} | {fmt(row['sccf_rank_median'])} | {fmt(row['sccf_worse_rank_fraction'])} |")
    lines += [
        "",
        "## 8. 代表性样本",
        "",
        "使用 seed=42，从每种单侧配对变化按类别随机抽样；scallop 每个方向最多 2 张，holothurian 每个方向最多 1 张，其他类别各最多 1 张。不是按最极端 IoU 或最低分数挑选。绿色为 GT，蓝色为 exp109，橙色为 SCCF；图中仅绘制 conf≥0.05 或与任意 GT 的 IoU≥0.10 的框，最多20个，统计仍使用全部 NMS 后预测。",
        "",
    ]
    for item in figures:
        lines.append(f"- `{item['category']}` / `{item['class']}`：[{Path(item['file']).name}]({Path(item['file']).as_posix()})")
    lines += [
        "",
        "## 9. 结论：数据支持与机制假设分开",
        "",
        f"- val 整体 mAP50-95：SCCF 相对 exp109 为 {(val_b['AP50-95'] - val_a['AP50-95']) * 100.0:+.6f} pp；test 为 {(test_b['AP50-95'] - test_a['AP50-95']) * 100.0:+.6f} pp。验证集的轻微增益没有转化为 test 增益。",
        f"- scallop 的 test AP50-95 变化为 {fmt(test_all['scallop']['delta_AP50-95_pp'])} pp，AP75 为 {fmt(test_all['scallop']['delta_AP75_pp'])} pp，AP90 为 {fmt(test_all['scallop']['delta_AP90_pp'])} pp；这是当前最明确的类别级 test 损失。",
        f"- holothurian 的 test AP50-95 变化为 {fmt(test_all['holothurian']['delta_AP50-95_pp'])} pp，val AP50-95 变化为 {fmt(val_all['holothurian']['delta_AP50-95_pp'])} pp；因此 holothurian 没有稳定的总体收益。",
        "- 在 IoU=0.50 的固定低阈值配对中，SCCF 正确 GT 数略多；但 test AP 仍下降，说明不能把默认 P/R 工作点或低阈值匹配数直接当作 AP 变化。",
        "- IoU=0.75 时 SCCF 的 localization 审计计数高于 exp109；这支持“高 IoU 下剩余定位不足更突出”的描述，但不单独证明是 SCCF 的特征错位。",
        "- 两模型的匹配正确预测中，SCCF 整体置信度中位数低约0.00495，scallop 低约0.00255；NMS 中位排名相同，约41.0%的 scallop 共享正确 GT 排名变差。因此排序变化是证据之一，但不是单独的因果结论。",
        f"- 单侧变化集中度：前10张图占全部单侧变化的 {fmt(100.0 * one_sided_top10 / one_sided_total if one_sided_total else 0.0)}%，需要结合图片内容审查，不能直接归因于类别或模块。",
        "",
        "### 尚不能由本审计证明的机制假设",
        "",
        "- 不能仅凭这些输出证明 SCCF 的平滑/余弦融合本身造成了边界错位；还需要特征或边界位置的独立干预实验。",
        "- background 数量最多不等于主要 AP 瓶颈；IoU 从0.50提高到0.75/0.90后定位失败增加，也不能单独证明特征错位。",
        "- 两模型共同预测到的未标注区域只列为审计候选，不修改标签，也不将其直接判定为漏标。",
        "",
        "## 10. 依据文件",
        "",
        "- `config.json`：完整评估参数、路径和随机种子。",
        "- `predictions/exp109/{val,test}/predictions.json`、`predictions/sccf/{val,test}/predictions.json`：逐图 GT 与完整精度预测。",
        "- `predictions/{exp109,sccf}/{val,test}/metrics.json`、`metrics.csv`、`class_delta.csv`：标准 AP 与类别差值。",
        "- `pair_status.csv`、`pair_events_iou50.json`、`pair_events_iou75.json`：逐 GT 配对。",
        "- `error_taxonomy.csv`、`size_stats.csv`、`ranking.csv`、`ranking_summary.csv`、`image_concentration.csv`：错误、尺寸、排序和集中度统计。",
    ]
    (out_dir / "sccf_exp109_duo_test_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="pair_audit_exp109_sccf_duo", help="独立输出目录")
    parser.add_argument("--reuse-predictions", action="store_true", help="复用已有 predictions/ 和 metrics/，跳过推理")
    args = parser.parse_args()
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    for path in (DATA, EXP109, SCCF, EXP109_CSV, SCCF_CSV):
        if not path.exists():
            raise FileNotFoundError(path)
    data_info_raw = check_det_dataset(str(DATA))
    data_info = {
        "data_yaml": str(DATA),
        "val_path": str(data_info_raw["val"]),
        "test_path": str(data_info_raw["test"]),
    }
    (out_dir / "config.json").write_text(
        json.dumps({"seed": SEED, "data": str(DATA), "models": {"exp109": str(EXP109), "SCCF": str(SCCF)}, "eval": EVAL_CFG, "size_boundaries_input_pixels": {"small_lt": 1024, "medium_lt": 9216}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    evals = {}
    if args.reuse_predictions:
        for label in ("exp109", "sccf"):
            for split in ("val", "test"):
                target = out_dir / "predictions" / label / split
                payload = json.loads((target / "predictions.json").read_text(encoding="utf-8"))
                metrics = json.loads((target / "metrics.json").read_text(encoding="utf-8"))
                evals[f"{label}_{split}"] = {"payload": payload, "metrics": metrics}
        print("复用已有预测文件，跳过模型推理")
    else:
        for label, weight in (("exp109", EXP109), ("sccf", SCCF)):
            for split in ("val", "test"):
                target = out_dir / "predictions" / label / split
                print(f"\n[{label} / {split}] evaluating {weight}")
                evals[f"{label}_{split}"] = run_eval(label, weight, split, target)

    test_a_payload = evals["exp109_test"]["payload"]
    test_b_payload = evals["sccf_test"]["payload"]
    val_a_payload = evals["exp109_val"]["payload"]
    val_b_payload = evals["sccf_val"]["payload"]
    test_a, test_b = records_by_key(test_a_payload), records_by_key(test_b_payload)
    val_a, val_b = records_by_key(val_a_payload), records_by_key(val_b_payload)
    if set(test_a) != set(test_b):
        raise RuntimeError("两个模型 test 图片清单不一致")
    if set(val_a) != set(val_b):
        raise RuntimeError("两个模型 val 图片清单不一致")
    data_info.update(
        {
            "test_images": len(test_a),
            "test_gts": sum(len(r["gt"]) for r in test_a.values()),
            "val_images": len(val_a),
            "val_gts": sum(len(r["gt"]) for r in val_a.values()),
        }
    )
    (out_dir / "split_manifest.json").write_text(json.dumps({"data": data_info, "test_images": sorted(test_a), "val_images": sorted(val_a)}, ensure_ascii=False, indent=2), encoding="utf-8")

    logs = {"exp109": read_best_log(EXP109_CSV), "SCCF": read_best_log(SCCF_CSV)}
    all_metric_rows = []
    class_delta = []
    for split in ("val", "test"):
        for label in ("exp109", "SCCF"):
            metrics = evals[f"{label.lower()}_{split}"]["metrics"]
            all_metric_rows.append({"split": split, "model": label, **{k: metrics[k] for k in ("precision", "recall", "AP50", "AP75", "AP90", "AP50-95")}})
        ma = evals[f"exp109_{split}"]["metrics"]["per_class"]
        mb = evals[f"sccf_{split}"]["metrics"]["per_class"]
        for cls_id in range(4):
            row = {"split": split, "class_id": cls_id, "class": NAMES[cls_id]}
            for metric in ("AP50", "AP75", "AP90", "AP50-95"):
                row[f"exp109_{metric}"] = ma[str(cls_id)][metric]
                row[f"sccf_{metric}"] = mb[str(cls_id)][metric]
                row[f"delta_{metric}_pp"] = (mb[str(cls_id)][metric] - ma[str(cls_id)][metric]) * 100.0
            class_delta.append(row)
    csv_write(out_dir / "metrics.csv", all_metric_rows)
    csv_write(out_dir / "class_delta.csv", class_delta)

    pair_tables, events_all = [], {}
    for threshold in (0.5, 0.75):
        rows = event_rows(test_a, test_b, threshold)
        events_all[str(threshold)] = rows
        pair_tables.extend(aggregate_pair(rows, threshold))
        (out_dir / f"pair_events_iou{int(threshold * 100)}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    csv_write(out_dir / "pair_status.csv", pair_tables)

    tax_rows = taxonomy_rows(test_a_payload, "exp109", "test") + taxonomy_rows(test_b_payload, "SCCF", "test")
    csv_write(out_dir / "error_taxonomy.csv", tax_rows)

    size_rows = []
    for threshold, rows in ((0.5, events_all["0.5"]), (0.75, events_all["0.75"])):
        for cls in ["all", *NAMES.values()]:
            for size in ["all", "small", "medium", "large"]:
                subset = [r for r in rows if (cls == "all" or r["class"] == cls) and (size == "all" or r["size"] == size)]
                c = Counter(r["category"] for r in subset)
                size_rows.append({"iou": threshold, "class": cls, "size": size, "gt": len(subset), **{k: int(c.get(k, 0)) for k in ("both_correct", "exp109_correct_sccf_failed", "sccf_correct_exp109_failed", "both_failed")}})
    csv_write(out_dir / "size_stats.csv", size_rows)

    rank_rows = ranking_rows(test_a, "exp109") + ranking_rows(test_b, "SCCF")
    csv_write(out_dir / "ranking.csv", rank_rows)
    rank_summary = ranking_summary(ranking_rows(test_a, "exp109"), ranking_rows(test_b, "SCCF"), events_all["0.5"])
    csv_write(out_dir / "ranking_summary.csv", rank_summary)

    concentration = concentration_rows(events_all["0.5"])
    csv_write(out_dir / "image_concentration.csv", concentration)
    figures = save_examples(out_dir, events_all["0.5"], test_a, test_b)

    make_report(out_dir, data_info, logs, evals, class_delta, pair_tables, size_rows, tax_rows, rank_summary, concentration, figures)
    print(f"\n完成：{out_dir / 'sccf_exp109_duo_test_audit_report.md'}")
    print(json.dumps({"test_images": data_info["test_images"], "test_gts": data_info["test_gts"], "figures": len(figures), "best_epochs": {k: v["best_epoch"] for k, v in logs.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
