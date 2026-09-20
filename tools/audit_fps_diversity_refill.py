#!/usr/bin/env python3
"""Short, selection-only audit for FPS Diversity-Refill.

The existing FPS-v2 candidate mask and loss are untouched. For every
image/level/class group, Diversity-Refill first keeps the highest-score boxes
whose pairwise IoU with already selected boxes is <= 0.5, then fills any
remaining slots by score. It therefore preserves the original per-group cap
and selected count whenever candidates are available.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from audit_fps_selection import (  # noqa: E402
    encode_selection,
    finite_quantiles,
    image_coverage,
    level_ids,
    mean_or_nan,
    pairwise_iou,
    reconstruct_assignment,
    resolve_device,
    std_or_nan,
)
from ultralytics import YOLO  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402
from ultralytics.models.yolo.detect.val import DetectionValidator  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit FPS-v2 vs Diversity-Refill selection.")
    parser.add_argument(
        "--checkpoint",
        default="ultralytics/runs/detect/runs/train/baseline_exp_25-126/weights/best.pt",
    )
    parser.add_argument("--data", default="D:/yolo-ce/duo.yaml")
    parser.add_argument("--batches", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="0")
    parser.add_argument("--diversity-iou", type=float, default=0.5)
    parser.add_argument("--output-dir", default="runs/diagnostics/fps_diversity_refill")
    return parser.parse_args()


def scalar(value) -> float:
    if torch.is_tensor(value):
        return float(value.detach().float().cpu())
    return float(value)


def box_iou_one(box: torch.Tensor, other: torch.Tensor) -> float:
    lt = torch.maximum(box[:2], other[:2])
    rb = torch.minimum(box[2:], other[2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = float((wh[0] * wh[1]).item())
    area1 = float(((box[2] - box[0]).clamp_min(0.0) * (box[3] - box[1]).clamp_min(0.0)).item())
    area2 = float(((other[2] - other[0]).clamp_min(0.0) * (other[3] - other[1]).clamp_min(0.0)).item())
    return inter / max(area1 + area2 - inter, 1e-6)


def diversity_group_select(
    global_indices: torch.Tensor,
    scores: torch.Tensor,
    boxes: torch.Tensor,
    k: int,
    iou_thr: float,
) -> list[int]:
    """Select k high-score boxes with greedy spatial refill."""
    if global_indices.numel() == 0 or k <= 0:
        return []
    order = torch.argsort(scores, descending=True)
    sorted_indices = global_indices[order]
    chosen: list[int] = []
    for value in sorted_indices.detach().cpu().tolist():
        if len(chosen) >= k:
            break
        if not chosen or all(box_iou_one(boxes[value], boxes[other]) <= iou_thr for other in chosen):
            chosen.append(int(value))
    if len(chosen) < min(k, int(sorted_indices.numel())):
        chosen_set = set(chosen)
        for value in sorted_indices.detach().cpu().tolist():
            value = int(value)
            if value not in chosen_set:
                chosen.append(value)
                chosen_set.add(value)
                if len(chosen) >= k:
                    break
    return chosen


def diversity_refill_select(
    candidate: torch.Tensor,
    p_max: torch.Tensor,
    pred_class: torch.Tensor,
    pred_boxes_img: torch.Tensor,
    level_sizes: list[int],
    num_classes: int,
    iou_thr: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mirror FPS-v2 caps while using spatially diverse per-group refill."""
    batch_size = candidate.shape[0]
    selected_batch: list[int] = []
    selected_anchor: list[int] = []
    selected_class: list[int] = []
    selected_score: list[float] = []
    offset = 0
    for level_size in level_sizes:
        end = offset + level_size
        for batch_id in range(batch_size):
            level_items: list[tuple[float, int, int]] = []
            boxes = pred_boxes_img[batch_id]
            for class_id in range(num_classes):
                mask = candidate[batch_id, offset:end] & pred_class[batch_id, offset:end].eq(class_id)
                local = torch.where(mask)[0]
                if local.numel() == 0:
                    continue
                global_indices = local + offset
                chosen = diversity_group_select(
                    global_indices,
                    p_max[batch_id, global_indices],
                    boxes,
                    min(8, level_size),
                    iou_thr,
                )
                level_items.extend(
                    (float(p_max[batch_id, idx].item()), idx, class_id) for idx in chosen
                )
            if level_items:
                values = torch.tensor([item[0] for item in level_items], device=candidate.device)
                order = torch.argsort(values, descending=True)[: min(32, len(level_items))]
                for item_index in order.detach().cpu().tolist():
                    score, anchor, class_id = level_items[item_index]
                    selected_batch.append(batch_id)
                    selected_anchor.append(anchor)
                    selected_class.append(class_id)
                    selected_score.append(score)
        offset = end

    device = candidate.device
    if not selected_batch:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty, p_max.new_empty(0)
    return (
        torch.tensor(selected_batch, dtype=torch.long, device=device),
        torch.tensor(selected_anchor, dtype=torch.long, device=device),
        torch.tensor(selected_class, dtype=torch.long, device=device),
        torch.tensor(selected_score, dtype=p_max.dtype, device=device),
    )


def greedy_nms_count(boxes: torch.Tensor, scores: torch.Tensor, iou_thr: float) -> int:
    if boxes.numel() == 0:
        return 0
    order = torch.argsort(scores, descending=True).detach().cpu().tolist()
    kept: list[int] = []
    while order:
        current = int(order.pop(0))
        kept.append(current)
        order = [idx for idx in order if box_iou_one(boxes[current], boxes[idx]) <= iou_thr]
    return len(kept)


def unique_region_ratio(
    batch_indices: torch.Tensor,
    anchor_indices: torch.Tensor,
    class_indices: torch.Tensor,
    scores: torch.Tensor,
    pred_boxes_img: torch.Tensor,
    iou_thr: float = 0.5,
) -> tuple[float, int]:
    n = int(batch_indices.numel())
    if n == 0:
        return float("nan"), 0
    kept = 0
    for image_id in batch_indices.unique().detach().cpu().tolist():
        image_mask = batch_indices.eq(int(image_id))
        for class_id in class_indices[image_mask].unique().detach().cpu().tolist():
            mask = image_mask & class_indices.eq(int(class_id))
            anchors = anchor_indices[mask]
            if anchors.numel():
                kept += greedy_nms_count(pred_boxes_img[int(image_id), anchors], scores[mask], iou_thr)
    return float(kept / n), kept


def duplicate_fraction(
    batch_indices: torch.Tensor,
    anchor_indices: torch.Tensor,
    class_indices: torch.Tensor,
    pred_boxes_img: torch.Tensor,
    threshold: float = 0.5,
) -> float:
    n = int(batch_indices.numel())
    if n < 2:
        return 0.0
    duplicate = 0
    for image_id in batch_indices.unique().detach().cpu().tolist():
        image_mask = batch_indices.eq(int(image_id))
        for class_id in class_indices[image_mask].unique().detach().cpu().tolist():
            mask = image_mask & class_indices.eq(int(class_id))
            anchors = anchor_indices[mask]
            if anchors.numel() < 2:
                continue
            ious = pairwise_iou(pred_boxes_img[int(image_id), anchors].float())
            duplicate += int((ious > threshold).fill_diagonal_(False).any(dim=1).sum().item())
    return float(duplicate / n)


def main(args: argparse.Namespace) -> None:
    if args.batches < 1:
        raise ValueError("--batches must be positive")
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    device = resolve_device(args.device)
    checkpoint = str(Path(args.checkpoint).resolve())
    out_dir = ROOT / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(checkpoint).model.to(device).float().eval()
    cfg = get_cfg(
        DEFAULT_CFG,
        overrides={
            "task": "detect",
            "data": args.data,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "device": str(device),
            "plots": False,
            "split": "train",
            "rect": False,
            "half": False,
        },
    )
    model.args = cfg
    validator = DetectionValidator(dataloader=None, save_dir=out_dir, args=cfg)
    validator.device = device
    validator.data = check_det_dataset(args.data)
    validator.stride = model.model[-1].stride
    dataloader = validator.get_dataloader(validator.data["train"], args.batch)
    criterion = model.init_criterion()
    criterion.device = device
    criterion.fps_enabled = True
    criterion.fps_variant = "v2"
    criterion.updates = 300.0
    nc = int(criterion.nc)
    class_names = list(validator.data.get("names", {}).values())

    totals = defaultdict(float)
    classes = defaultdict(lambda: defaultdict(float))
    levels = defaultdict(lambda: defaultdict(float))
    rows: list[dict[str, object]] = []
    old_score_q = defaultdict(list)
    new_score_q = defaultdict(list)
    finite = True
    measured = 0
    for batch_index, raw_batch in enumerate(dataloader):
        if batch_index >= args.batches:
            break
        batch = validator.preprocess(raw_batch)
        with torch.no_grad():
            predictions = model(batch["img"])
            preds = predictions[1] if isinstance(predictions, tuple) else predictions
            pred_scores, pred_bboxes, anchor_points, stride_tensor, gt_bboxes, mask_gt, fg_mask = reconstruct_assignment(
                criterion, preds, batch, device
            )
            level_sizes = [int(feat.shape[2] * feat.shape[3]) for feat in preds["feats"]]
            candidate, p_max, pred_class, max_iou = criterion._fps_candidate_mask(
                pred_scores,
                pred_bboxes,
                anchor_points,
                stride_tensor,
                gt_bboxes,
                mask_gt,
                fg_mask,
            )
            pred_boxes_img = pred_bboxes.detach().float() * stride_tensor.detach().float()
            old_b, old_a, old_c, old_s = criterion._fps_select_indices(candidate, p_max, pred_class, level_sizes)
            new_b, new_a, new_c, new_s = diversity_refill_select(
                candidate,
                p_max,
                pred_class,
                pred_boxes_img,
                level_sizes,
                nc,
                float(args.diversity_iou),
            )
            old_unique, old_kept = unique_region_ratio(old_b, old_a, old_c, old_s, pred_boxes_img, args.diversity_iou)
            new_unique, new_kept = unique_region_ratio(new_b, new_a, new_c, new_s, pred_boxes_img, args.diversity_iou)
            old_dup = duplicate_fraction(old_b, old_a, old_c, pred_boxes_img, args.diversity_iou)
            new_dup = duplicate_fraction(new_b, new_a, new_c, pred_boxes_img, args.diversity_iou)
            old_cov, old_share = image_coverage(old_b, pred_scores.shape[0])
            new_cov, new_share = image_coverage(new_b, pred_scores.shape[0])
            old_q = finite_quantiles(old_s)
            new_q = finite_quantiles(new_s)
            old_levels = level_ids(old_a, level_sizes)
            new_levels = level_ids(new_a, level_sizes)
            for level in range(len(level_sizes)):
                levels[level]["old_selected"] += float(old_levels.eq(level).sum().item())
                levels[level]["new_selected"] += float(new_levels.eq(level).sum().item())
            for class_id in range(nc):
                classes[class_id]["old_selected"] += float((old_c == class_id).sum().item())
                classes[class_id]["new_selected"] += float((new_c == class_id).sum().item())
                classes[class_id]["old_active"] += float((old_c == class_id).any().item())
                classes[class_id]["new_active"] += float((new_c == class_id).any().item())
            values = {
                "old_candidates": float(candidate.sum().item()),
                "new_candidates": float(candidate.sum().item()),
                "old_selected": float(old_b.numel()),
                "new_selected": float(new_b.numel()),
                "old_unique": old_unique,
                "new_unique": new_unique,
                "old_dup": old_dup,
                "new_dup": new_dup,
                "old_cov": float(old_cov),
                "new_cov": float(new_cov),
                "old_share": old_share,
                "new_share": new_share,
            }
            for key, value in values.items():
                totals[key] += value if math.isfinite(value) else 0.0
            old_score_q["p50"].append(old_q[1])
            old_score_q["p90"].append(old_q[3])
            old_score_q["p95"].append(old_q[4])
            new_score_q["p50"].append(new_q[1])
            new_score_q["p90"].append(new_q[3])
            new_score_q["p95"].append(new_q[4])
            finite &= all(math.isfinite(value) for value in (old_unique, new_unique, old_dup, new_dup, old_share, new_share))
            rows.append(
                {
                    "batch": batch_index + 1,
                    "old_candidate": int(candidate.sum().item()),
                    "new_candidate": int(candidate.sum().item()),
                    "old_selected": int(old_b.numel()),
                    "new_selected": int(new_b.numel()),
                    "selected_retention": float(new_b.numel() / max(old_b.numel(), 1)),
                    "old_unique_region_ratio": old_unique,
                    "new_unique_region_ratio": new_unique,
                    "old_nms_kept": old_kept,
                    "new_nms_kept": new_kept,
                    "old_duplicate_fraction": old_dup,
                    "new_duplicate_fraction": new_dup,
                    "old_image_coverage": old_cov,
                    "new_image_coverage": new_cov,
                    "old_max_image_share": old_share,
                    "new_max_image_share": new_share,
                    "old_score_p50": old_q[1],
                    "new_score_p50": new_q[1],
                    "old_score_p90": old_q[3],
                    "new_score_p90": new_q[3],
                    "old_score_p95": old_q[4],
                    "new_score_p95": new_q[4],
                }
            )
        measured += 1
        if measured % 10 == 0 or measured == 1:
            print(
                f"batch {measured}/{args.batches}: old={old_b.numel()}, new={new_b.numel()}, "
                f"unique={old_unique:.1%}->{new_unique:.1%}, score_p50={old_q[1]:.3f}->{new_q[1]:.3f}"
            )

    if measured == 0:
        raise RuntimeError("No batches were measured.")
    batch_csv = out_dir / "fps_diversity_refill_batches.csv"
    with batch_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "checkpoint": checkpoint,
        "batches": measured,
        "batch_size": args.batch,
        "diversity_iou": args.diversity_iou,
        "finite": finite,
        "old_candidate_mean": totals["old_candidates"] / measured,
        "new_candidate_mean": totals["new_candidates"] / measured,
        "old_selected_mean": totals["old_selected"] / measured,
        "new_selected_mean": totals["new_selected"] / measured,
        "selected_retention": (totals["new_selected"] / measured) / max(totals["old_selected"] / measured, 1e-9),
        "old_unique_region_ratio": totals["old_unique"] / measured,
        "new_unique_region_ratio": totals["new_unique"] / measured,
        "unique_ratio_delta": (totals["new_unique"] - totals["old_unique"]) / measured,
        "old_duplicate_fraction": totals["old_dup"] / measured,
        "new_duplicate_fraction": totals["new_dup"] / measured,
        "old_image_coverage": totals["old_cov"] / measured,
        "new_image_coverage": totals["new_cov"] / measured,
        "old_max_image_share": totals["old_share"] / measured,
        "new_max_image_share": totals["new_share"] / measured,
        "old_score_p50": mean_or_nan(old_score_q["p50"]),
        "new_score_p50": mean_or_nan(new_score_q["p50"]),
        "old_score_p90": mean_or_nan(old_score_q["p90"]),
        "new_score_p90": mean_or_nan(new_score_q["p90"]),
        "old_score_p95": mean_or_nan(old_score_q["p95"]),
        "new_score_p95": mean_or_nan(new_score_q["p95"]),
        "scallop_old_active_ratio": classes[2]["old_active"] / measured if nc > 2 else float("nan"),
        "scallop_new_active_ratio": classes[2]["new_active"] / measured if nc > 2 else float("nan"),
    }
    summary_csv = out_dir / "fps_diversity_refill_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)

    report = [
        "# FPS-v2 vs Diversity-Refill audit",
        "",
        f"Checkpoint: `{checkpoint}`",
        f"Batches: `{measured}`; batch size: `{args.batch}`",
        f"Per-group diversity IoU threshold: `{args.diversity_iou}`",
        f"Finite: `{finite}`",
        "",
        "| metric | FPS-v2 | Diversity-Refill |",
        "|---|---:|---:|",
        f"| candidate / batch | {summary['old_candidate_mean']:.2f} | {summary['new_candidate_mean']:.2f} |",
        f"| selected / batch | {summary['old_selected_mean']:.2f} | {summary['new_selected_mean']:.2f} |",
        f"| selected retention | 100.0% | {summary['selected_retention']:.1%} |",
        f"| unique-region ratio (NMS@0.5) | {summary['old_unique_region_ratio']:.1%} | {summary['new_unique_region_ratio']:.1%} |",
        f"| duplicate fraction (same image/class IoU>0.5) | {summary['old_duplicate_fraction']:.1%} | {summary['new_duplicate_fraction']:.1%} |",
        f"| image coverage / batch | {summary['old_image_coverage']:.2f} | {summary['new_image_coverage']:.2f} |",
        f"| max single-image share | {summary['old_max_image_share']:.1%} | {summary['new_max_image_share']:.1%} |",
        f"| score P50 | {summary['old_score_p50']:.4f} | {summary['new_score_p50']:.4f} |",
        f"| score P90 | {summary['old_score_p90']:.4f} | {summary['new_score_p90']:.4f} |",
        f"| score P95 | {summary['old_score_p95']:.4f} | {summary['new_score_p95']:.4f} |",
        "",
        "## Class coverage",
        "",
        "| class | old selected/batch | new selected/batch | old active | new active |",
        "|---|---:|---:|---:|---:|",
    ]
    for class_id in range(nc):
        name = class_names[class_id] if class_id < len(class_names) else str(class_id)
        report.append(
            f"| {name} | {classes[class_id]['old_selected'] / measured:.2f} | "
            f"{classes[class_id]['new_selected'] / measured:.2f} | "
            f"{classes[class_id]['old_active'] / measured:.1%} | "
            f"{classes[class_id]['new_active'] / measured:.1%} |"
        )
    report += [
        "",
        "## Level coverage",
        "",
        "| level | old selected/batch | new selected/batch |",
        "|---|---:|---:|",
    ]
    for level in range(len(level_sizes)):
        report.append(
            f"| P{level + 3} | {levels[level]['old_selected'] / measured:.2f} | {levels[level]['new_selected'] / measured:.2f} |"
        )
    report += [
        "",
        "Diversity-Refill changes selection only; FPS-v2 loss, lambda, thresholds, and candidate mask are unchanged.",
    ]
    report_path = out_dir / "fps_diversity_refill_100batches.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\nAudit summary")
    for key in (
        "old_selected_mean",
        "new_selected_mean",
        "selected_retention",
        "old_unique_region_ratio",
        "new_unique_region_ratio",
        "unique_ratio_delta",
        "old_duplicate_fraction",
        "new_duplicate_fraction",
        "old_max_image_share",
        "new_max_image_share",
        "old_score_p50",
        "new_score_p50",
        "old_score_p90",
        "new_score_p90",
        "scallop_old_active_ratio",
        "scallop_new_active_ratio",
        "finite",
    ):
        print(f"{key}: {summary[key]}")
    print(f"batch CSV: {batch_csv}")
    print(f"summary CSV: {summary_csv}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main(parse_args())
