"""Score-IoU ranking audit for the two current UDDCA checkpoints.

This is an evaluation-only diagnostic. It does not alter model code or
checkpoints and uses the same prediction settings for both datasets.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import pearsonr, spearmanr


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ["holothurian", "echinus", "scallop", "starfish"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Audit confidence-vs-IoU ranking for UDDCA checkpoints.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--out", default=str(ROOT / "runs/diagnostics/score_iou_ranking"))
    return parser.parse_args()


def load_gt(data_root: Path):
    image_dir = data_root / "images" / "test"
    label_dir = data_root / "labels" / "test"
    images = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    gt_by_image = {}
    sizes = {}
    for path in images:
        with Image.open(path) as im:
            width, height = im.size
        sizes[path.name] = (width, height)
        rel = path.relative_to(image_dir)
        label_path = (label_dir / rel).with_suffix(".txt")
        boxes = []
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                vals = line.strip().split()
                if len(vals) < 5:
                    continue
                cls, xc, yc, bw, bh = map(float, vals[:5])
                x1 = (xc - bw / 2.0) * width
                y1 = (yc - bh / 2.0) * height
                x2 = (xc + bw / 2.0) * width
                y2 = (yc + bh / 2.0) * height
                boxes.append((int(cls), np.asarray([x1, y1, x2, y2], dtype=np.float32)))
        gt_by_image[path.name] = boxes
    return images, gt_by_image, sizes


def iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(x2 - x1, 0.0) * np.maximum(y2 - y1, 0.0)
    area_a = max(float(box[2] - box[0]), 0.0) * max(float(box[3] - box[1]), 0.0)
    area_b = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return inter / np.maximum(area_a + area_b - inter, 1e-9)


def safe_corr(x, y, method):
    if len(x) < 2 or np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    fn = spearmanr if method == "spearman" else pearsonr
    value = fn(x, y).statistic
    return float(value) if np.isfinite(value) else float("nan")


def ranking_average_precision(labels, scores):
    """Average precision of binary labels ordered by descending score."""
    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    positives = labels.sum()
    if positives <= 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1, dtype=np.float64)
    return float((precision * y).sum() / positives)


def collect_predictions(model_path, data_root, args):
    import sys

    # Add the repository parent (not the package directory itself) so the
    # top-level ``ultralytics`` package resolves from this workspace.
    local_ultralytics = str(ROOT)
    sys.path[:] = [p for p in sys.path if p != local_ultralytics]
    sys.path.insert(0, local_ultralytics)
    # Some environments preload the pip package through a console entry point.
    # Remove it so the checkpoint's custom modules resolve from this workspace.
    for module_name in list(sys.modules):
        if module_name == "ultralytics" or module_name.startswith("ultralytics."):
            del sys.modules[module_name]
    from ultralytics import YOLO

    images, gt_by_image, sizes = load_gt(data_root)
    model = YOLO(str(model_path))
    records = []
    results = model.predict(
        # A directory source preserves Ultralytics' batched loader. Passing a
        # Python list here falls back to slow one-image iteration on Windows.
        source=str(data_root / "images" / "test"),
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.nms_iou,
        max_det=args.max_det,
        device=args.device,
        stream=True,
        verbose=False,
    )
    for result_index, result in enumerate(results):
        image = Path(result.path).name
        if image not in gt_by_image:
            # Fallback for unusual loaders that expose a synthetic path.
            image = images[result_index].name
        if result.boxes is None or len(result.boxes) == 0:
            continue
        boxes = result.boxes.xyxy.detach().cpu().numpy()
        scores = result.boxes.conf.detach().cpu().numpy()
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        gt = gt_by_image.get(image, [])
        gt_boxes = np.asarray([b for _, b in gt], dtype=np.float32).reshape(-1, 4)
        gt_classes = np.asarray([c for c, _ in gt], dtype=np.int64)
        for box, score, pred_cls in zip(boxes, scores, classes):
            any_ious = iou_one_to_many(box, gt_boxes)
            same = any_ious[gt_classes == pred_cls] if len(gt_classes) else np.zeros((0,), dtype=np.float32)
            any_iou = float(any_ious.max()) if any_ious.size else 0.0
            same_iou = float(same.max()) if same.size else 0.0
            records.append(
                {
                    "image": image,
                    "pred_cls": int(pred_cls),
                    "score": float(score),
                    "bbox": box.astype(np.float32),
                    "any_iou": any_iou,
                    "same_iou": same_iou,
                    "tp50": False,
                    "matched_gt": -1,
                }
            )

    # Confidence-descending one-to-one matching for TP@0.5.
    by_image = defaultdict(list)
    for index, rec in enumerate(records):
        by_image[rec["image"]].append(index)
    for image, indices in by_image.items():
        indices.sort(key=lambda idx: records[idx]["score"], reverse=True)
        gt = gt_by_image.get(image, [])
        used = set()
        for idx in indices:
            rec = records[idx]
            candidates = []
            for gi, (gt_cls, gt_box) in enumerate(gt):
                if gi in used or gt_cls != rec["pred_cls"]:
                    continue
                iou = float(iou_one_to_many(rec["bbox"], gt_box[None])[0])
                if iou >= 0.5:
                    candidates.append((iou, gi))
            if candidates:
                best_iou, best_gi = max(candidates)
                used.add(best_gi)
                rec["tp50"] = True
                rec["matched_gt"] = best_gi
                rec["tp_iou"] = best_iou
    return records, images, gt_by_image


def quantile_rows(records, label):
    rows = []
    if not records:
        return rows
    scores = np.asarray([r["score"] for r in records], dtype=np.float64)
    quantiles = np.quantile(scores, [0.0, 0.25, 0.5, 0.75, 1.0])
    for i in range(4):
        lo, hi = quantiles[i], quantiles[i + 1]
        subset = [r for r in records if (r["score"] >= lo and (r["score"] <= hi if i == 3 else r["score"] < hi))]
        if not subset:
            continue
        rows.append(
            {
                "dataset": label,
                "bin": f"Q{i + 1}",
                "n": len(subset),
                "score_mean": float(np.mean([r["score"] for r in subset])),
                "same_iou_mean": float(np.mean([r["same_iou"] for r in subset])),
                "any_iou_mean": float(np.mean([r["any_iou"] for r in subset])),
                "tp50_rate": float(np.mean([r["tp50"] for r in subset])),
                "background_rate_iou_lt_01": float(np.mean([r["any_iou"] < 0.1 for r in subset])),
            }
        )
    return rows


def summarize(label, records, gt_by_image):
    scores = np.asarray([r["score"] for r in records], dtype=np.float64)
    same = np.asarray([r["same_iou"] for r in records], dtype=np.float64)
    any_iou = np.asarray([r["any_iou"] for r in records], dtype=np.float64)
    tp = np.asarray([int(r["tp50"]) for r in records], dtype=np.int64)
    rows = []
    rows.append({"dataset": label, "metric": "num_images", "value": len(gt_by_image)})
    rows.append({"dataset": label, "metric": "num_gt", "value": sum(len(v) for v in gt_by_image.values())})
    rows.append({"dataset": label, "metric": "num_predictions", "value": len(records)})
    for name, value in [
        ("score_mean", scores.mean()),
        ("score_median", np.median(scores)),
        ("same_iou_mean", same.mean()),
        ("same_iou_median", np.median(same)),
        ("any_iou_mean", any_iou.mean()),
        ("tp50_rate", tp.mean()),
        ("background_rate_iou_lt_01", np.mean(any_iou < 0.1)),
        ("spearman_score_same_iou_all", safe_corr(scores, same, "spearman")),
        ("pearson_score_same_iou_all", safe_corr(scores, same, "pearson")),
    ]:
        rows.append({"dataset": label, "metric": name, "value": value})
    overlap = same > 0
    rows.append({"dataset": label, "metric": "num_predictions_same_class_overlap", "value": int(overlap.sum())})
    rows.append({"dataset": label, "metric": "spearman_score_same_iou_overlap", "value": safe_corr(scores[overlap], same[overlap], "spearman")})
    rows.append({"dataset": label, "metric": "pearson_score_same_iou_overlap", "value": safe_corr(scores[overlap], same[overlap], "pearson")})
    for threshold in (0.25, 0.5, 0.75):
        mask = scores >= threshold
        if mask.any():
            rows.extend(
                [
                    {"dataset": label, "metric": f"score_ge_{threshold:g}_count", "value": int(mask.sum())},
                    {"dataset": label, "metric": f"score_ge_{threshold:g}_same_iou_mean", "value": same[mask].mean()},
                    {"dataset": label, "metric": f"score_ge_{threshold:g}_tp50_rate", "value": tp[mask].mean()},
                    {"dataset": label, "metric": f"score_ge_{threshold:g}_background_rate_iou_lt_01", "value": np.mean(any_iou[mask] < 0.1)},
                ]
            )
    order = np.argsort(-scores)
    for k in (100, 500, 1000, 5000):
        sel = order[: min(k, len(order))]
        rows.extend(
            [
                {"dataset": label, "metric": f"top_{k}_count", "value": len(sel)},
                {"dataset": label, "metric": f"top_{k}_same_iou_mean", "value": same[sel].mean()},
                {"dataset": label, "metric": f"top_{k}_tp50_rate", "value": tp[sel].mean()},
                {"dataset": label, "metric": f"top_{k}_background_rate_iou_lt_01", "value": np.mean(any_iou[sel] < 0.1)},
            ]
        )
    # Class-wise ranking/AP and score-vs-IoU summaries.
    class_rows = []
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        subset = [r for r in records if r["pred_cls"] == cls_id]
        if not subset:
            continue
        sc = np.asarray([r["score"] for r in subset], dtype=np.float64)
        si = np.asarray([r["same_iou"] for r in subset], dtype=np.float64)
        t = np.asarray([int(r["tp50"]) for r in subset], dtype=np.int64)
        class_rows.append(
            {
                "dataset": label,
                "class": cls_name,
                "predictions": len(subset),
                "score_mean": float(sc.mean()),
                "same_iou_mean": float(si.mean()),
                "tp50_rate": float(t.mean()),
                "background_rate_iou_lt_01": float(np.mean([r["any_iou"] < 0.1 for r in subset])),
                "spearman_score_same_iou": safe_corr(sc, si, "spearman"),
                "ap50_score_ranking": ranking_average_precision(t, sc) if t.sum() and t.sum() < len(t) else float("nan"),
            }
        )
    return rows, class_rows, quantile_rows(records, label)


def write_csv(path: Path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    random.seed(42)
    np.random.seed(42)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            "DUO_UDDCA97",
            Path(r"D:/duo/DUO_811"),
            ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-97/weights/best.pt",
        ),
        (
            "UTDAC_UDDCA133",
            Path(r"D:/UTDAC2020_refined_yolo_811"),
            ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-133/weights/best.pt",
        ),
    ]
    summary_rows = []
    class_rows = []
    bin_rows = []
    all_records = []
    for label, data_root, model_path in jobs:
        print(f"[{label}] loading {model_path}", flush=True)
        records, images, gt_by_image = collect_predictions(model_path, data_root, args)
        print(f"[{label}] images={len(images)} gt={sum(len(v) for v in gt_by_image.values())} predictions={len(records)}", flush=True)
        result = summarize(label, records, gt_by_image)
        srows, crows, brows = result
        summary_rows.extend(srows)
        class_rows.extend(crows)
        bin_rows.extend(brows)
        for rec in records:
            all_records.append(
                {
                    "dataset": label,
                    "image": rec["image"],
                    "pred_cls": rec["pred_cls"],
                    "pred_class": CLASS_NAMES[rec["pred_cls"]] if 0 <= rec["pred_cls"] < len(CLASS_NAMES) else str(rec["pred_cls"]),
                    "score": rec["score"],
                    "any_iou": rec["any_iou"],
                    "same_iou": rec["same_iou"],
                    "tp50": int(rec["tp50"]),
                    "background_iou_lt_01": int(rec["any_iou"] < 0.1),
                    "bbox_xyxy": "[" + ", ".join(f"{float(x):.3f}" for x in rec["bbox"]) + "]",
                }
            )
    write_csv(out / "score_iou_summary.csv", summary_rows, ["dataset", "metric", "value"])
    write_csv(
        out / "score_iou_class_summary.csv",
        class_rows,
        ["dataset", "class", "predictions", "score_mean", "same_iou_mean", "tp50_rate", "background_rate_iou_lt_01", "spearman_score_same_iou", "ap50_score_ranking"],
    )
    write_csv(
        out / "score_iou_quantile_bins.csv",
        bin_rows,
        ["dataset", "bin", "n", "score_mean", "same_iou_mean", "any_iou_mean", "tp50_rate", "background_rate_iou_lt_01"],
    )
    write_csv(
        out / "score_iou_predictions.csv",
        all_records,
        ["dataset", "image", "pred_cls", "pred_class", "score", "any_iou", "same_iou", "tp50", "background_iou_lt_01", "bbox_xyxy"],
    )
    # Compact report with the audit interpretation, without claiming causality.
    by_dataset = defaultdict(dict)
    for row in summary_rows:
        by_dataset[row["dataset"]][row["metric"]] = float(row["value"])
    lines = [
        "# Score–IoU ranking audit",
        "",
        f"Settings: imgsz={args.imgsz}, confidence={args.conf}, NMS IoU={args.nms_iou}, max_det={args.max_det}, seed=42.",
        "The two checkpoints are evaluated independently on their full test splits. `same_iou` is the maximum IoU with a GT of the predicted class; `any_iou` is the maximum IoU with any GT.",
        "",
        "| Dataset | Images | GT | Predictions | Spearman(score, same-IoU) all | Spearman overlap only | TP@0.5 rate | BG rate (any IoU<0.1) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("DUO_UDDCA97", "UTDAC_UDDCA133"):
        d = by_dataset[label]
        lines.append(
            f"| {label} | {int(d['num_images'])} | {int(d['num_gt'])} | {int(d['num_predictions'])} | "
            f"{d['spearman_score_same_iou_all']:.4f} | {d['spearman_score_same_iou_overlap']:.4f} | "
            f"{d['tp50_rate']:.4f} | {d['background_rate_iou_lt_01']:.4f} |"
        )
    lines += ["", "## High-score quality", "", "| Dataset | Threshold | Count | Mean same-class IoU | TP@0.5 rate | Background rate |", "|---|---:|---:|---:|---:|---:|"]
    for label in ("DUO_UDDCA97", "UTDAC_UDDCA133"):
        d = by_dataset[label]
        for threshold in (0.25, 0.5, 0.75):
            lines.append(
                f"| {label} | ≥{threshold:g} | {int(d.get(f'score_ge_{threshold:g}_count', 0))} | "
                f"{d.get(f'score_ge_{threshold:g}_same_iou_mean', float('nan')):.4f} | "
                f"{d.get(f'score_ge_{threshold:g}_tp50_rate', float('nan')):.4f} | "
                f"{d.get(f'score_ge_{threshold:g}_background_rate_iou_lt_01', float('nan')):.4f} |"
            )
    lines += ["", "## Interpretation", "", "- A positive score–IoU correlation means confidence tends to rank better-localized same-class predictions higher; it is not a calibration proof.", "- A high background rate among high-score predictions indicates a confidence-ranking failure that can limit Precision even when AP at high IoU improves.", "- Compare DUO and UTDAC within their own domains; absolute values are not directly interchangeable because the image/instance distributions differ.", ""]
    (out / "score_iou_ranking_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote diagnostics to {out}", flush=True)


if __name__ == "__main__":
    main()
