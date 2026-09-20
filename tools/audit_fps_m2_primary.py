#!/usr/bin/env python3
"""Audit conservative M=2 deduplication on the FPS-v2 primary selections.

Only the already selected FPS-v2 samples are considered. Within each
image/class, boxes are processed by score and at most two selected boxes may
overlap a previously kept spatial region at IoU>0.5. No lower-score candidate
is backfilled. If this would remove the only sample from a level that was
present in the original selection, the best sample from that level is kept so
P3/P4 coverage cannot silently disappear.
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

from audit_fps_diversity_refill import duplicate_fraction, unique_region_ratio  # noqa: E402
from audit_fps_selection import (  # noqa: E402
    build_local_peak_mask,
    finite_quantiles,
    image_coverage,
    level_ids,
    mean_or_nan,
    reconstruct_assignment,
    resolve_device,
)
from ultralytics import YOLO  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402
from ultralytics.models.yolo.detect.val import DetectionValidator  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit FPS-v2 vs conservative M=2 primary deduplication.")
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
    parser.add_argument("--max-overlap-count", type=int, default=2)
    parser.add_argument("--dedup-iou", type=float, default=0.5)
    parser.add_argument("--retention-floor", type=float, default=0.75)
    parser.add_argument(
        "--hard-peak",
        action="store_true",
        help="Restrict the deduplication pool to detached 3x3 local-peak candidates.",
    )
    parser.add_argument("--output-dir", default="runs/diagnostics/fps_m2_primary")
    return parser.parse_args()


def box_iou_one(box: torch.Tensor, other: torch.Tensor) -> float:
    lt = torch.maximum(box[:2], other[:2])
    rb = torch.minimum(box[2:], other[2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = float((wh[0] * wh[1]).item())
    area1 = float(((box[2] - box[0]).clamp_min(0.0) * (box[3] - box[1]).clamp_min(0.0)).item())
    area2 = float(((other[2] - other[0]).clamp_min(0.0) * (other[3] - other[1]).clamp_min(0.0)).item())
    return inter / max(area1 + area2 - inter, 1e-6)


def level_of(index: int, starts: list[int], level_sizes: list[int]) -> int:
    for level, size in enumerate(level_sizes):
        if starts[level] <= index < starts[level] + size:
            return level
    return len(level_sizes) - 1


def m2_primary_select(
    old_selection: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    pred_boxes_img: torch.Tensor,
    level_sizes: list[int],
    num_classes: int,
    max_overlap_count: int,
    iou_thr: float,
    retention_floor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep a conservative diverse subset with a per-image/class retention floor."""
    old_b, old_a, old_c, old_s = old_selection
    starts = [0]
    for size in level_sizes:
        starts.append(starts[-1] + size)
    selected_batch: list[int] = []
    selected_anchor: list[int] = []
    selected_class: list[int] = []
    selected_score: list[float] = []

    for batch_id in range(pred_boxes_img.shape[0]):
        boxes = pred_boxes_img[batch_id]
        for class_id in range(num_classes):
            group_mask = (old_b == batch_id) & (old_c == class_id)
            positions = torch.where(group_mask)[0]
            if positions.numel() == 0:
                continue
            order = positions[torch.argsort(old_s[positions], descending=True)]
            chosen_positions: list[int] = []
            chosen_anchors: list[int] = []
            for position in order.detach().cpu().tolist():
                anchor = int(old_a[position].item())
                overlap_count = sum(
                    box_iou_one(boxes[anchor], boxes[other]) > iou_thr for other in chosen_anchors
                )
                if overlap_count < max_overlap_count:
                    chosen_positions.append(int(position))
                    chosen_anchors.append(anchor)

            # Preserve at least one selected sample for every level that was
            # present in the original primary selection.
            chosen_set = set(chosen_positions)
            chosen_level_ids = {
                level_of(int(old_a[position].item()), starts, level_sizes) for position in chosen_positions
            }
            old_level_ids = {
                level_of(int(old_a[position].item()), starts, level_sizes) for position in positions.detach().cpu().tolist()
            }
            for level in sorted(old_level_ids - chosen_level_ids):
                level_positions = [
                    int(position)
                    for position in positions.detach().cpu().tolist()
                    if level_of(int(old_a[position].item()), starts, level_sizes) == level
                ]
                if level_positions:
                    best_position = max(level_positions, key=lambda p: float(old_s[p].item()))
                    if best_position not in chosen_set:
                        chosen_positions.append(best_position)
                        chosen_set.add(best_position)

            # Conservative refill: do not let M=2 remove more than the
            # requested fraction of the original primary candidates in any
            # image/class group. Refill uses only suppressed old selections,
            # never lower-score candidates from the wider candidate pool.
            target_count = max(1, int(math.ceil(float(retention_floor) * positions.numel())))
            if len(chosen_positions) < target_count:
                for position in order.detach().cpu().tolist():
                    position = int(position)
                    if position in chosen_set:
                        continue
                    chosen_positions.append(position)
                    chosen_set.add(position)
                    if len(chosen_positions) >= target_count:
                        break

            for position in chosen_positions:
                selected_batch.append(batch_id)
                selected_anchor.append(int(old_a[position].item()))
                selected_class.append(class_id)
                selected_score.append(float(old_s[position].item()))

    device = old_b.device
    if not selected_batch:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty, empty, old_s.new_empty(0)
    return (
        torch.tensor(selected_batch, dtype=torch.long, device=device),
        torch.tensor(selected_anchor, dtype=torch.long, device=device),
        torch.tensor(selected_class, dtype=torch.long, device=device),
        torch.tensor(selected_score, dtype=old_s.dtype, device=device),
    )


def filter_selection_by_peak(
    selection: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    peak_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep only selections whose (image, anchor) is a detached local peak."""
    batch_indices, anchor_indices, class_indices, scores = selection
    if batch_indices.numel() == 0:
        return selection
    keep = peak_mask[batch_indices, anchor_indices]
    return (
        batch_indices[keep],
        anchor_indices[keep],
        class_indices[keep],
        scores[keep],
    )


def main(args: argparse.Namespace) -> None:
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
            candidate, p_max, pred_class, _ = criterion._fps_candidate_mask(
                pred_scores,
                pred_bboxes,
                anchor_points,
                stride_tensor,
                gt_bboxes,
                mask_gt,
                fg_mask,
            )
            pred_boxes_img = pred_bboxes.detach().float() * stride_tensor.detach().float()
            old_selection = criterion._fps_select_indices(candidate, p_max, pred_class, level_sizes)
            pool_selection = old_selection
            if args.hard_peak:
                peak_mask = build_local_peak_mask(p_max, preds["feats"], level_sizes)
                pool_selection = filter_selection_by_peak(old_selection, peak_mask)
            new_selection = m2_primary_select(
                pool_selection,
                pred_boxes_img,
                level_sizes,
                nc,
                int(args.max_overlap_count),
                float(args.dedup_iou),
                float(args.retention_floor),
            )
            old_b, old_a, old_c, old_s = old_selection
            new_b, new_a, new_c, new_s = new_selection
            old_unique, old_kept = unique_region_ratio(old_b, old_a, old_c, old_s, pred_boxes_img, args.dedup_iou)
            new_unique, new_kept = unique_region_ratio(new_b, new_a, new_c, new_s, pred_boxes_img, args.dedup_iou)
            old_dup = duplicate_fraction(old_b, old_a, old_c, pred_boxes_img, args.dedup_iou)
            new_dup = duplicate_fraction(new_b, new_a, new_c, pred_boxes_img, args.dedup_iou)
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
            numeric = (old_unique, new_unique, old_dup, new_dup, old_share, new_share)
            finite &= all(math.isfinite(value) for value in numeric)
            for key, value in {
                "old_selected": float(old_b.numel()),
                "hard_peak_pool": float(pool_selection[0].numel()),
                "new_selected": float(new_b.numel()),
                "old_unique": old_unique,
                "new_unique": new_unique,
                "old_dup": old_dup,
                "new_dup": new_dup,
                "old_cov": float(old_cov),
                "new_cov": float(new_cov),
                "old_share": old_share,
                "new_share": new_share,
            }.items():
                totals[key] += value if math.isfinite(value) else 0.0
            old_score_q["p50"].append(old_q[1])
            old_score_q["p90"].append(old_q[3])
            old_score_q["p95"].append(old_q[4])
            new_score_q["p50"].append(new_q[1])
            new_score_q["p90"].append(new_q[3])
            new_score_q["p95"].append(new_q[4])
            rows.append(
                {
                    "batch": batch_index + 1,
                    "old_selected": int(old_b.numel()),
                    "hard_peak_pool": int(pool_selection[0].numel()),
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
    batch_csv = out_dir / "fps_m2_primary_batches.csv"
    with batch_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "checkpoint": checkpoint,
        "batches": measured,
        "batch_size": args.batch,
        "max_overlap_count_M": args.max_overlap_count,
        "dedup_iou": args.dedup_iou,
        "retention_floor": args.retention_floor,
        "hard_peak": bool(args.hard_peak),
        "finite": finite,
        "old_selected_mean": totals["old_selected"] / measured,
        "hard_peak_pool_mean": totals["hard_peak_pool"] / measured,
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
    summary_csv = out_dir / "fps_m2_primary_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)

    selector_name = (
        f"Hard peak + Region-Cap M={args.max_overlap_count}"
        if args.hard_peak
        else f"Region-Cap M={args.max_overlap_count}"
    )
    report = [
        f"# FPS-v2 vs {selector_name} audit",
        "",
        f"Checkpoint: `{checkpoint}`",
        f"Batches: `{measured}`; batch size: `{args.batch}`",
        f"M (maximum same-region overlap count): `{args.max_overlap_count}`; IoU threshold: `{args.dedup_iou}`",
        f"The pool is restricted to the original FPS-v2 primary selections; per image/class retention floor: `{args.retention_floor:.0%}`.",
        f"Hard-peak pool selected/batch before region cap: `{summary['hard_peak_pool_mean']:.2f}`.",
        "",
        f"| metric | FPS-v2 | {selector_name} |",
        "|---|---:|---:|",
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
            f"| {name} | {classes[class_id]['old_selected'] / measured:.2f} | {classes[class_id]['new_selected'] / measured:.2f} | "
            f"{classes[class_id]['old_active'] / measured:.1%} | {classes[class_id]['new_active'] / measured:.1%} |"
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
    report_path = out_dir / "fps_m2_primary_100batches.md"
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
