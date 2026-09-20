#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reusable RUOD/YOLO post-training error analysis.

The script evaluates a trained Ultralytics YOLO model on val/test images,
separates true positives from classification/localization/background errors,
and writes CSV, Markdown, and visual error examples.
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


SMALL_THRESH = 32 * 32
MEDIUM_THRESH = 96 * 96
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

CLASS_NAMES = {
    0: "holothurian",
    1: "echinus",
    2: "scallop",
    3: "starfish",
    4: "fish",
    5: "corals",
    6: "diver",
    7: "cuttlefish",
    8: "turtle",
    9: "jellyfish",
}

# Edit these defaults if you want to run this file directly without CLI args.
DEFAULT_DATA = "D:/ruod_split_811"
DEFAULT_MODEL = "ultralytics/runs/detect/runs/train/baseline_exp_25-65/weights/best.pt"
DEFAULT_SPLIT = "test"
DEFAULT_DEVICE = "0"
DEFAULT_OUT = "runs/error_analysis/test_demo"
DEFAULT_IMGSZ = 640
DEFAULT_IOU = 0.5
DEFAULT_CONF = 0.001
DEFAULT_MAX_VIS = 20
DEFAULT_NAME = None


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO error analysis for RUOD-style datasets.")
    parser.add_argument("--data", default=DEFAULT_DATA, help="Dataset root containing images/ and labels/.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="YOLO weight path.")
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Inference device, e.g. 0 or cpu.")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="Prediction confidence threshold.")
    parser.add_argument("--split", default=DEFAULT_SPLIT, choices=("val", "test"), help="Dataset split to analyze.")
    parser.add_argument("--out", default=DEFAULT_OUT, help="Output directory.")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="Inference image size.")
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU, help="IoU threshold for TP matching.")
    parser.add_argument("--max-vis", type=int, default=DEFAULT_MAX_VIS, help="Max visualized examples per error type and class.")
    parser.add_argument("--name", default=DEFAULT_NAME, help="Report title. Defaults to model weight stem.")
    return parser.parse_args()


def class_name(cls_id):
    return CLASS_NAMES.get(int(cls_id), f"class_{int(cls_id)}")


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def get_size_label(area):
    if area < SMALL_THRESH:
        return "small"
    if area < MEDIUM_THRESH:
        return "medium"
    return "large"


def fmt_box(box):
    return "[" + ", ".join(f"{float(x):.2f}" for x in box) + "]"


def find_images(image_dir):
    return sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def read_label(label_path, image_shape):
    h, w = image_shape[:2]
    boxes = []
    if not label_path.exists() or label_path.stat().st_size == 0:
        return boxes

    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(float(parts[0]))
                cx, cy, bw, bh = map(float, parts[1:5])
            except ValueError:
                continue
            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            boxes.append(
                {
                    "cls": cls_id,
                    "bbox": (x1, y1, x2, y2),
                    "area": area,
                    "size": get_size_label(area),
                }
            )
    return boxes


def load_ground_truth(data_root, split):
    image_dir = data_root / "images" / split
    label_dir = data_root / "labels" / split
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")

    images = find_images(image_dir)
    gt = {}
    image_paths = {}
    missing_labels = 0

    for img_path in tqdm(images, desc=f"Loading GT ({split})"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        rel = img_path.relative_to(image_dir)
        label_path = label_dir / rel.with_suffix(".txt")
        if not label_path.exists():
            missing_labels += 1
        key = rel.as_posix()
        gt[key] = read_label(label_path, img.shape)
        image_paths[key] = img_path

    print(f"Images loaded: {len(image_paths)}")
    print(f"Missing label files treated as empty: {missing_labels}")
    return gt, image_paths, image_dir


def run_inference(model_path, image_dir, device, conf, imgsz):
    from ultralytics import YOLO

    model = YOLO(model_path)
    preds = {}
    results = model.predict(
        source=str(image_dir),
        device=device,
        conf=conf,
        iou=0.65,
        imgsz=imgsz,
        verbose=False,
        stream=True,
    )

    for result in tqdm(results, desc="Inference"):
        rel = Path(result.path).relative_to(image_dir).as_posix()
        boxes = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy().astype(int)
            confs = result.boxes.conf.cpu().numpy()
            for i in range(len(xyxy)):
                boxes.append(
                    {
                        "cls": int(cls_ids[i]),
                        "bbox": tuple(float(v) for v in xyxy[i]),
                        "conf": float(confs[i]),
                    }
                )
        preds[rel] = boxes
    return preds


def max_iou_to_gt(pred_box, gt_boxes, only_cls=None):
    best_iou = 0.0
    best_idx = -1
    for gi, gt in enumerate(gt_boxes):
        if only_cls is not None and gt["cls"] != only_cls:
            continue
        iou = compute_iou(pred_box, gt["bbox"])
        if iou > best_iou:
            best_iou = iou
            best_idx = gi
    return best_iou, best_idx


def match_predictions(gt_by_image, pred_by_image, iou_thresh):
    records = {
        "tp": [],
        "missed": [],
        "false_positive": [],
        "classification_error": [],
        "localization_error": [],
        "matched_predictions": [],
    }

    for image, gt_boxes in tqdm(gt_by_image.items(), desc="Matching"):
        pred_boxes = sorted(pred_by_image.get(image, []), key=lambda p: p["conf"], reverse=True)
        tp_gt = set()
        covered_by_class_error = set()
        loc_gt = set()

        for pred in pred_boxes:
            pred_box = pred["bbox"]
            pred_cls = pred["cls"]
            best_iou = 0.0
            best_gi = -1

            for gi, gt in enumerate(gt_boxes):
                if gi in tp_gt or gi in covered_by_class_error:
                    continue
                iou = compute_iou(pred_box, gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gi = gi

            if best_gi >= 0:
                gt = gt_boxes[best_gi]
                if best_iou >= iou_thresh and pred_cls == gt["cls"]:
                    tp_gt.add(best_gi)
                    rec = {
                        "image": image,
                        "gt_class_id": gt["cls"],
                        "gt_class_name": class_name(gt["cls"]),
                        "pred_class_id": pred_cls,
                        "pred_class_name": class_name(pred_cls),
                        "conf": pred["conf"],
                        "iou": best_iou,
                        "result_type": "tp",
                        "gt_bbox": gt["bbox"],
                        "pred_bbox": pred_box,
                        "size": gt["size"],
                        "area": gt["area"],
                    }
                    records["tp"].append(rec)
                    records["matched_predictions"].append(rec)
                    continue

                if best_iou >= iou_thresh and pred_cls != gt["cls"]:
                    covered_by_class_error.add(best_gi)
                    rec = {
                        "image": image,
                        "gt_class_id": gt["cls"],
                        "gt_class_name": class_name(gt["cls"]),
                        "pred_class_id": pred_cls,
                        "pred_class_name": class_name(pred_cls),
                        "conf": pred["conf"],
                        "iou": best_iou,
                        "gt_bbox": gt["bbox"],
                        "pred_bbox": pred_box,
                        "size": gt["size"],
                        "area": gt["area"],
                        "result_type": "classification_error",
                    }
                    records["classification_error"].append(rec)
                    records["matched_predictions"].append(rec)
                    continue

            same_cls_iou, same_cls_gi = max_iou_to_gt(pred_box, gt_boxes, only_cls=pred_cls)
            any_iou, _ = max_iou_to_gt(pred_box, gt_boxes)

            if 0.1 <= same_cls_iou < iou_thresh and same_cls_gi >= 0 and same_cls_gi not in tp_gt:
                gt = gt_boxes[same_cls_gi]
                loc_gt.add(same_cls_gi)
                rec = {
                    "image": image,
                    "class_id": gt["cls"],
                    "class_name": class_name(gt["cls"]),
                    "conf": pred["conf"],
                    "iou": same_cls_iou,
                    "gt_bbox": gt["bbox"],
                    "pred_bbox": pred_box,
                    "size": gt["size"],
                    "area": gt["area"],
                    "result_type": "localization_error",
                }
                records["localization_error"].append(rec)
                records["matched_predictions"].append(
                    {
                        "image": image,
                        "gt_class_id": gt["cls"],
                        "gt_class_name": class_name(gt["cls"]),
                        "pred_class_id": pred_cls,
                        "pred_class_name": class_name(pred_cls),
                        "conf": pred["conf"],
                        "iou": same_cls_iou,
                        "result_type": "localization_error",
                        "gt_bbox": gt["bbox"],
                        "pred_bbox": pred_box,
                    }
                )
                continue

            if any_iou < 0.1:
                records["false_positive"].append(
                    {
                        "image": image,
                        "pred_class_id": pred_cls,
                        "pred_class_name": class_name(pred_cls),
                        "conf": pred["conf"],
                        "pred_bbox": pred_box,
                        "max_iou_with_gt": any_iou,
                        "result_type": "background_false_positive",
                    }
                )
            else:
                records["false_positive"].append(
                    {
                        "image": image,
                        "pred_class_id": pred_cls,
                        "pred_class_name": class_name(pred_cls),
                        "conf": pred["conf"],
                        "pred_bbox": pred_box,
                        "max_iou_with_gt": any_iou,
                        "result_type": "unmatched_false_positive",
                    }
                )

        for gi, gt in enumerate(gt_boxes):
            if gi not in tp_gt:
                reason = "classification_error" if gi in covered_by_class_error else "missed_object"
                records["missed"].append(
                    {
                        "image": image,
                        "class_id": gt["cls"],
                        "class_name": class_name(gt["cls"]),
                        "size_type": gt["size"],
                        "area": gt["area"],
                        "gt_bbox": gt["bbox"],
                        "miss_reason": reason,
                    }
                )

    return records


def compute_summaries(records, gt_by_image):
    n_cls = len(CLASS_NAMES)
    gt_counts = np.zeros(n_cls, dtype=int)
    tp_counts = np.zeros(n_cls, dtype=int)
    missed_counts = np.zeros(n_cls, dtype=int)
    class_error_counts = np.zeros(n_cls, dtype=int)
    loc_error_counts = np.zeros(n_cls, dtype=int)
    bg_fp_counts = np.zeros(n_cls, dtype=int)

    size_gt = Counter()
    size_tp = Counter()
    size_missed = Counter()

    for gt_boxes in gt_by_image.values():
        for gt in gt_boxes:
            gt_counts[gt["cls"]] += 1
            size_gt[gt["size"]] += 1

    for rec in records["tp"]:
        tp_counts[rec["gt_class_id"]] += 1
        size_tp[rec["size"]] += 1

    for rec in records["missed"]:
        missed_counts[rec["class_id"]] += 1
        size_missed[rec["size_type"]] += 1

    for rec in records["classification_error"]:
        class_error_counts[rec["gt_class_id"]] += 1

    for rec in records["localization_error"]:
        loc_error_counts[rec["class_id"]] += 1

    for rec in records["false_positive"]:
        if rec["result_type"] == "background_false_positive":
            bg_fp_counts[rec["pred_class_id"]] += 1

    class_rows = []
    for cls_id in range(n_cls):
        tp = int(tp_counts[cls_id])
        bg_fp = int(bg_fp_counts[cls_id])
        class_as_pred = sum(1 for r in records["classification_error"] if r["pred_class_id"] == cls_id)
        loc_as_pred = sum(1 for r in records["localization_error"] if r["class_id"] == cls_id)
        pred_positive = tp + bg_fp + class_as_pred + loc_as_pred
        precision = tp / max(pred_positive, 1)
        recall = tp / max(int(gt_counts[cls_id]), 1)
        miss_rate = int(missed_counts[cls_id]) / max(int(gt_counts[cls_id]), 1)
        class_rows.append(
            {
                "class_id": cls_id,
                "class_name": class_name(cls_id),
                "num_gt": int(gt_counts[cls_id]),
                "num_tp": tp,
                "num_missed": int(missed_counts[cls_id]),
                "num_class_error": int(class_error_counts[cls_id]),
                "num_loc_error": int(loc_error_counts[cls_id]),
                "num_bg_fp": bg_fp,
                "precision": precision,
                "recall": recall,
                "miss_rate": miss_rate,
            }
        )

    size_rows = []
    for size in ("small", "medium", "large"):
        gt_n = int(size_gt[size])
        tp_n = int(size_tp[size])
        missed_n = int(size_missed[size])
        size_rows.append(
            {
                "size_type": size,
                "num_gt": gt_n,
                "num_tp": tp_n,
                "num_missed": missed_n,
                "recall": tp_n / max(gt_n, 1),
            }
        )

    return class_rows, size_rows


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def export_csvs(out_dir, records, class_rows, size_rows):
    write_csv(
        out_dir / "class_error_summary.csv",
        class_rows,
        [
            "class_id",
            "class_name",
            "num_gt",
            "num_tp",
            "num_missed",
            "num_class_error",
            "num_loc_error",
            "num_bg_fp",
            "precision",
            "recall",
            "miss_rate",
        ],
    )
    write_csv(out_dir / "size_error_summary.csv", size_rows, ["size_type", "num_gt", "num_tp", "num_missed", "recall"])

    write_csv(
        out_dir / "missed_objects.csv",
        [
            {
                "image": r["image"],
                "class_id": r["class_id"],
                "class_name": r["class_name"],
                "size_type": r["size_type"],
                "area": f"{r['area']:.2f}",
                "gt_bbox_xyxy": fmt_box(r["gt_bbox"]),
            }
            for r in records["missed"]
        ],
        ["image", "class_id", "class_name", "size_type", "area", "gt_bbox_xyxy"],
    )
    write_csv(
        out_dir / "false_positives.csv",
        [
            {
                "image": r["image"],
                "pred_class_id": r["pred_class_id"],
                "pred_class_name": r["pred_class_name"],
                "conf": f"{r['conf']:.6f}",
                "pred_bbox_xyxy": fmt_box(r["pred_bbox"]),
                "max_iou_with_gt": f"{r['max_iou_with_gt']:.6f}",
            }
            for r in records["false_positive"]
        ],
        ["image", "pred_class_id", "pred_class_name", "conf", "pred_bbox_xyxy", "max_iou_with_gt"],
    )
    write_csv(
        out_dir / "classification_errors.csv",
        [
            {
                "image": r["image"],
                "gt_class_id": r["gt_class_id"],
                "gt_class_name": r["gt_class_name"],
                "pred_class_id": r["pred_class_id"],
                "pred_class_name": r["pred_class_name"],
                "conf": f"{r['conf']:.6f}",
                "iou": f"{r['iou']:.6f}",
                "gt_bbox_xyxy": fmt_box(r["gt_bbox"]),
                "pred_bbox_xyxy": fmt_box(r["pred_bbox"]),
            }
            for r in records["classification_error"]
        ],
        [
            "image",
            "gt_class_id",
            "gt_class_name",
            "pred_class_id",
            "pred_class_name",
            "conf",
            "iou",
            "gt_bbox_xyxy",
            "pred_bbox_xyxy",
        ],
    )
    write_csv(
        out_dir / "localization_errors.csv",
        [
            {
                "image": r["image"],
                "class_id": r["class_id"],
                "class_name": r["class_name"],
                "conf": f"{r['conf']:.6f}",
                "iou": f"{r['iou']:.6f}",
                "gt_bbox_xyxy": fmt_box(r["gt_bbox"]),
                "pred_bbox_xyxy": fmt_box(r["pred_bbox"]),
            }
            for r in records["localization_error"]
        ],
        ["image", "class_id", "class_name", "conf", "iou", "gt_bbox_xyxy", "pred_bbox_xyxy"],
    )
    write_csv(
        out_dir / "matched_predictions.csv",
        [
            {
                "image": r["image"],
                "gt_class_id": r.get("gt_class_id", ""),
                "gt_class_name": r.get("gt_class_name", ""),
                "pred_class_id": r.get("pred_class_id", ""),
                "pred_class_name": r.get("pred_class_name", ""),
                "conf": f"{r.get('conf', 0.0):.6f}",
                "iou": f"{r.get('iou', 0.0):.6f}",
                "result_type": r["result_type"],
            }
            for r in records["matched_predictions"]
        ],
        ["image", "gt_class_id", "gt_class_name", "pred_class_id", "pred_class_name", "conf", "iou", "result_type"],
    )


def draw_box(img, box, color, text):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    y = max(15, y1 - 5)
    cv2.putText(img, text, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)


def safe_name(text):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


def save_visualizations(out_dir, image_paths, records, max_vis):
    specs = [
        ("vis_missed", "missed", "class_id"),
        ("vis_false_positive", "false_positive", "pred_class_id"),
        ("vis_class_error", "classification_error", "gt_class_id"),
        ("vis_loc_error", "localization_error", "class_id"),
    ]
    counters = defaultdict(int)

    for vis_dir, record_key, cls_key in specs:
        target_dir = out_dir / vis_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for rec in records[record_key]:
            cls_id = rec[cls_key]
            counter_key = (record_key, cls_id)
            if counters[counter_key] >= max_vis:
                continue
            img_path = image_paths.get(rec["image"])
            if img_path is None:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            if record_key == "missed":
                draw_box(img, rec["gt_bbox"], (0, 0, 255), f"GT {rec['class_name']}")
                cls_text = rec["class_name"]
            elif record_key == "false_positive":
                draw_box(
                    img,
                    rec["pred_bbox"],
                    (255, 0, 0),
                    f"Pred {rec['pred_class_name']} {rec['conf']:.2f} IoU {rec['max_iou_with_gt']:.2f}",
                )
                cls_text = rec["pred_class_name"]
            elif record_key == "classification_error":
                draw_box(img, rec["gt_bbox"], (0, 0, 255), f"GT {rec['gt_class_name']}")
                draw_box(img, rec["pred_bbox"], (255, 0, 0), f"Pred {rec['pred_class_name']} {rec['conf']:.2f} IoU {rec['iou']:.2f}")
                cls_text = f"{rec['gt_class_name']}_to_{rec['pred_class_name']}"
            else:
                draw_box(img, rec["gt_bbox"], (0, 0, 255), f"GT {rec['class_name']}")
                draw_box(img, rec["pred_bbox"], (255, 0, 0), f"Pred {rec['class_name']} {rec['conf']:.2f} IoU {rec['iou']:.2f}")
                cls_text = rec["class_name"]

            stem = safe_name(Path(rec["image"]).stem)
            filename = f"{stem}_{safe_name(cls_text)}_{record_key}_{counters[counter_key] + 1}.jpg"
            cv2.imwrite(str(target_dir / filename), img)
            counters[counter_key] += 1


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def generate_conclusion(total_counts, size_rows):
    parts = []
    dominant = max(total_counts.items(), key=lambda item: item[1])[0] if total_counts else "missed_object"
    if dominant == "missed_object":
        parts.append("当前瓶颈以漏检为主，优先检查召回率、弱目标和遮挡目标。")
    if dominant == "localization_error" or total_counts.get("localization_error", 0) > total_counts.get("classification_error", 0):
        parts.append("定位错误占比较高，后续更适合优化定位损失或框回归质量。")
    if dominant == "background_false_positive":
        parts.append("背景误检较多，需要加强背景抑制或提高困难背景负样本约束。")

    size_recall = {r["size_type"]: r["recall"] for r in size_rows}
    small = size_recall.get("small", 0.0)
    medium = size_recall.get("medium", 0.0)
    large = size_recall.get("large", 0.0)
    if small + 0.10 < max(medium, large):
        parts.append("small 目标 recall 明显偏低，说明需要 P3 小目标增强或小目标损失优化。")

    if not parts:
        parts.append("当前错误类型相对均衡，建议结合各类别 CSV 和可视化样例继续定位主要类别问题。")
    return parts


def write_markdown_report(out_dir, args, name, image_count, gt_total, records, class_rows, size_rows):
    totals = {
        "tp": len(records["tp"]),
        "missed_object": sum(1 for r in records["missed"] if r["miss_reason"] == "missed_object"),
        "classification_error": len(records["classification_error"]),
        "localization_error": len(records["localization_error"]),
        "background_false_positive": sum(1 for r in records["false_positive"] if r["result_type"] == "background_false_positive"),
    }

    missed_top = sorted(class_rows, key=lambda r: r["num_missed"], reverse=True)[:3]
    bg_fp_counter = Counter(r["pred_class_name"] for r in records["false_positive"] if r["result_type"] == "background_false_positive")
    class_pair_counter = Counter((r["gt_class_name"], r["pred_class_name"]) for r in records["classification_error"])
    loc_top = Counter(r["class_name"] for r in records["localization_error"]).most_common(3)

    lines = [
        f"# Error Analysis Report - {name}",
        "",
        f"- Model: `{args.model}`",
        f"- Dataset: `{args.data}`",
        f"- Split: `{args.split}`",
        f"- Images: {image_count}",
        f"- GT objects: {gt_total}",
        f"- TP: {totals['tp']}",
        f"- missed_object: {totals['missed_object']}",
        f"- classification_error: {totals['classification_error']}",
        f"- localization_error: {totals['localization_error']}",
        f"- background_false_positive: {totals['background_false_positive']}",
        "",
        "## Per-Class Metrics",
        markdown_table(
            ["Class", "GT", "TP", "Missed", "Class Err", "Loc Err", "BG FP", "Precision", "Recall", "Miss Rate"],
            [
                [
                    r["class_name"],
                    r["num_gt"],
                    r["num_tp"],
                    r["num_missed"],
                    r["num_class_error"],
                    r["num_loc_error"],
                    r["num_bg_fp"],
                    f"{r['precision']:.4f}",
                    f"{r['recall']:.4f}",
                    f"{r['miss_rate']:.4f}",
                ]
                for r in class_rows
            ],
        ),
        "",
        "## Size Recall",
        markdown_table(
            ["Size", "GT", "TP", "Missed", "Recall"],
            [[r["size_type"], r["num_gt"], r["num_tp"], r["num_missed"], f"{r['recall']:.4f}"] for r in size_rows],
        ),
        "",
        "## Top Errors",
        "",
        "### Most Missed Classes",
        markdown_table(["Class", "Missed"], [[r["class_name"], r["num_missed"]] for r in missed_top]),
        "",
        "### Most Background False Positive Predicted Classes",
        markdown_table(["Pred Class", "Count"], bg_fp_counter.most_common(3)),
        "",
        "### Most Common Confusion Pairs",
        markdown_table(["GT", "Pred", "Count"], [[gt, pred, n] for (gt, pred), n in class_pair_counter.most_common(5)]),
        "",
        "### Most Localization Errors",
        markdown_table(["Class", "Count"], loc_top),
        "",
        "## Auto Conclusion",
    ]
    lines.extend(f"- {line}" for line in generate_conclusion(totals, size_rows))
    lines.append("")

    (out_dir / "error_analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def print_terminal_report(name, image_count, gt_total, records, class_rows, size_rows):
    bg_fp = sum(1 for r in records["false_positive"] if r["result_type"] == "background_false_positive")
    missed_object = sum(1 for r in records["missed"] if r["miss_reason"] == "missed_object")

    print("\n" + "=" * 100)
    print(f"  RUOD ERROR ANALYSIS - {name}")
    print("=" * 100)
    print(f"Images: {image_count} | GT: {gt_total}")
    print(
        f"TP: {len(records['tp'])} | missed_object: {missed_object} | "
        f"classification_error: {len(records['classification_error'])} | "
        f"localization_error: {len(records['localization_error'])} | "
        f"background_false_positive: {bg_fp}"
    )
    print()

    header = (
        f"{'Class':<16} {'GT':>6} {'TP':>6} {'Miss':>6} {'ClsErr':>7} "
        f"{'LocErr':>7} {'BGFP':>6} {'P':>8} {'R':>8} {'MissR':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in class_rows:
        print(
            f"{r['class_name']:<16} {r['num_gt']:>6} {r['num_tp']:>6} {r['num_missed']:>6} "
            f"{r['num_class_error']:>7} {r['num_loc_error']:>7} {r['num_bg_fp']:>6} "
            f"{r['precision']:>8.3f} {r['recall']:>8.3f} {r['miss_rate']:>8.3f}"
        )

    print("\nSize Recall")
    print(f"{'Size':<10} {'GT':>6} {'TP':>6} {'Missed':>8} {'Recall':>8}")
    for r in size_rows:
        print(f"{r['size_type']:<10} {r['num_gt']:>6} {r['num_tp']:>6} {r['num_missed']:>8} {r['recall']:>8.3f}")


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    name = args.name or Path(args.model).parent.parent.name or Path(args.model).stem
    data_root = Path(args.data)

    print(f"Data:   {data_root}")
    print(f"Split:  {args.split}")
    print(f"Model:  {args.model}")
    print(f"Device: {args.device}")
    print(f"Out:    {out_dir}\n")

    gt_by_image, image_paths, image_dir = load_ground_truth(data_root, args.split)
    pred_by_image = run_inference(args.model, image_dir, args.device, args.conf, args.imgsz)
    records = match_predictions(gt_by_image, pred_by_image, args.iou)

    class_rows, size_rows = compute_summaries(records, gt_by_image)
    export_csvs(out_dir, records, class_rows, size_rows)
    save_visualizations(out_dir, image_paths, records, args.max_vis)

    gt_total = sum(len(v) for v in gt_by_image.values())
    write_markdown_report(out_dir, args, name, len(image_paths), gt_total, records, class_rows, size_rows)
    print_terminal_report(name, len(image_paths), gt_total, records, class_rows, size_rows)

    print(f"\nCSV, Markdown report, and visualizations written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
