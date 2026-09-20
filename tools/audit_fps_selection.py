#!/usr/bin/env python3
"""Audit FPS hard-background selection without changing training code.

The script replays the same model predictions and TAL assignment on a fixed
number of training batches. It compares the existing FPS-v2 selector with a
selection-only proposal that additionally requires a class-confidence margin
and a per-level local score peak. No loss, model, YAML, or checkpoint is
modified.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402
from ultralytics.models.yolo.detect.val import DetectionValidator  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402
from ultralytics.utils.tal import make_anchors  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit FPS-v2 candidate selection on fixed training batches.")
    parser.add_argument(
        "--checkpoint",
        default="ultralytics/runs/detect/runs/train/baseline_exp_25-126/weights/best.pt",
    )
    parser.add_argument("--data", default="D:/yolo-ce/duo.yaml")
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="0")
    parser.add_argument("--margin-thr", type=float, default=0.10)
    parser.add_argument(
        "--output-dir",
        default="runs/diagnostics/fps_selection_audit",
    )
    return parser.parse_args()


def resolve_device(value: str) -> torch.device:
    value = str(value).strip().lower()
    if value == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(f"cuda:{value.split(',')[0]}")


def finite_quantiles(values: torch.Tensor) -> list[float]:
    if values.numel() == 0:
        return [float("nan")] * 5
    values = values.float()
    q = torch.quantile(values, values.new_tensor([0.25, 0.50, 0.75, 0.90, 0.95]))
    return [float(x.detach().cpu()) for x in q]


def mean_or_nan(values: Iterable[float]) -> float:
    values = [float(v) for v in values if math.isfinite(float(v))]
    return float(sum(values) / len(values)) if values else float("nan")


def std_or_nan(values: Iterable[float]) -> float:
    values = [float(v) for v in values if math.isfinite(float(v))]
    if not values:
        return float("nan")
    mean = sum(values) / len(values)
    return float(math.sqrt(sum((v - mean) ** 2 for v in values) / len(values)))


def pairwise_iou(boxes: torch.Tensor) -> torch.Tensor:
    """Axis-aligned IoU for a small selected set, used only as a duplicate proxy."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 0))
    lt = torch.maximum(boxes[:, None, :2], boxes[None, :, :2])
    rb = torch.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[..., 0] * wh[..., 1]
    area = (boxes[:, 2] - boxes[:, 0]).clamp_min(0.0) * (boxes[:, 3] - boxes[:, 1]).clamp_min(0.0)
    union = area[:, None] + area[None, :] - inter
    return inter / union.clamp_min(1e-6)


def duplicate_fraction(
    batch_indices: torch.Tensor,
    anchor_indices: torch.Tensor,
    class_indices: torch.Tensor,
    pred_boxes_img: torch.Tensor,
    threshold: float = 0.5,
) -> float:
    """Fraction of selected samples having a same-image/same-class duplicate."""
    n = int(batch_indices.numel())
    if n < 2:
        return 0.0
    duplicate = 0
    for image_id in batch_indices.unique().tolist():
        image_mask = batch_indices.eq(int(image_id))
        image_classes = class_indices[image_mask]
        image_anchors = anchor_indices[image_mask]
        for class_id in image_classes.unique().tolist():
            group_mask = image_classes.eq(int(class_id))
            group_anchors = image_anchors[group_mask]
            if group_anchors.numel() < 2:
                continue
            ious = pairwise_iou(pred_boxes_img[int(image_id), group_anchors].float())
            has_duplicate = (ious > threshold).fill_diagonal_(False).any(dim=1)
            duplicate += int(has_duplicate.sum().item())
    return float(duplicate / n)


def image_coverage(
    batch_indices: torch.Tensor,
    batch_size: int,
) -> tuple[int, float]:
    if batch_indices.numel() == 0:
        return 0, 0.0
    counts = torch.bincount(batch_indices, minlength=batch_size).float()
    return int((counts > 0).sum().item()), float(counts.max().item() / counts.sum().item())


def level_ids(anchor_indices: torch.Tensor, level_sizes: list[int]) -> torch.Tensor:
    result = torch.zeros_like(anchor_indices)
    offset = 0
    for level, size in enumerate(level_sizes):
        result[(anchor_indices >= offset) & (anchor_indices < offset + size)] = level
        offset += size
    return result


def encode_selection(
    batch_indices: torch.Tensor,
    anchor_indices: torch.Tensor,
    class_indices: torch.Tensor,
    num_anchors: int,
    num_classes: int,
) -> set[int]:
    if batch_indices.numel() == 0:
        return set()
    values = batch_indices * (num_anchors * num_classes) + anchor_indices * num_classes + class_indices
    return {int(v) for v in values.detach().cpu().tolist()}


def reconstruct_assignment(criterion, preds: dict, batch: dict, device: torch.device):
    """Mirror the local get_assigned_targets_and_loss assignment path exactly."""
    pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
    pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
    anchor_points, stride_tensor = make_anchors(preds["feats"], criterion.stride, 0.5)
    dtype = pred_scores.dtype
    batch_size = pred_scores.shape[0]
    imgsz = torch.tensor(preds["feats"][0].shape[2:], device=device, dtype=dtype) * criterion.stride[0]

    targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
    targets = criterion.preprocess(targets.to(device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
    gt_labels, gt_bboxes = targets.split((1, 4), 2)
    mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
    pred_bboxes = criterion.bbox_decode(anchor_points, pred_distri)

    _, target_bboxes, target_scores, fg_mask, target_gt_idx = criterion.assigner(
        pred_scores.detach().sigmoid(),
        (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
        anchor_points * stride_tensor,
        gt_labels,
        gt_bboxes,
        mask_gt,
    )
    del target_bboxes, target_scores, target_gt_idx
    return pred_scores, pred_bboxes, anchor_points, stride_tensor, gt_bboxes, mask_gt, fg_mask


def build_local_peak_mask(p_max: torch.Tensor, feats: list[torch.Tensor], level_sizes: list[int]) -> torch.Tensor:
    """Find 3x3 local maxima independently on P3/P4/P5 score maps."""
    batch_size = p_max.shape[0]
    peak = torch.zeros_like(p_max, dtype=torch.bool)
    offset = 0
    for feat, size in zip(feats, level_sizes):
        h, w = int(feat.shape[2]), int(feat.shape[3])
        level_score = p_max[:, offset : offset + size].reshape(batch_size, h, w)
        pooled = F.max_pool2d(level_score, kernel_size=3, stride=1, padding=1)
        peak[:, offset : offset + size] = (level_score >= pooled - 1e-7).flatten(1)
        offset += size
    return peak


def selection_pack(criterion, candidate, p_max, pred_class, level_sizes):
    return criterion._fps_select_indices(candidate, p_max, pred_class, level_sizes)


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

    totals = defaultdict(float)
    class_totals = defaultdict(lambda: defaultdict(float))
    level_totals = defaultdict(lambda: defaultdict(float))
    batch_rows: list[dict[str, object]] = []
    selected_score_stats = defaultdict(list)
    margin_stats = defaultdict(list)
    jaccard_stats: list[float] = []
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
            if sum(level_sizes) != pred_scores.shape[1]:
                raise RuntimeError(f"Level sizes {level_sizes} do not match {pred_scores.shape[1]} anchors.")

            current_candidate, p_max, pred_class, max_iou = criterion._fps_candidate_mask(
                pred_scores,
                pred_bboxes,
                anchor_points,
                stride_tensor,
                gt_bboxes,
                mask_gt,
                fg_mask,
            )
            probabilities = pred_scores.detach().float().sigmoid()
            top2 = probabilities.topk(k=2, dim=-1).values
            class_margin = top2[..., 0] - top2[..., 1]
            local_peak = build_local_peak_mask(p_max, preds["feats"], level_sizes)
            margin_candidate = current_candidate & (class_margin >= float(args.margin_thr))
            peak_candidate = current_candidate & local_peak
            proposed_candidate = margin_candidate & local_peak

            old_selection = selection_pack(criterion, current_candidate, p_max, pred_class, level_sizes)
            margin_selection = selection_pack(criterion, margin_candidate, p_max, pred_class, level_sizes)
            peak_selection = selection_pack(criterion, peak_candidate, p_max, pred_class, level_sizes)
            proposed_selection = selection_pack(criterion, proposed_candidate, p_max, pred_class, level_sizes)

            pred_boxes_img = pred_bboxes.detach().float() * stride_tensor.detach().float()
            old_b, old_a, old_c, old_s = old_selection
            margin_b, margin_a, margin_c, margin_s = margin_selection
            peak_b, peak_a, peak_c, peak_s = peak_selection
            new_b, new_a, new_c, new_s = proposed_selection

            old_set = encode_selection(old_b, old_a, old_c, pred_scores.shape[1], nc)
            new_set = encode_selection(new_b, new_a, new_c, pred_scores.shape[1], nc)
            union = old_set | new_set
            jaccard = len(old_set & new_set) / len(union) if union else 1.0
            jaccard_stats.append(jaccard)

            old_dup = duplicate_fraction(old_b, old_a, old_c, pred_boxes_img)
            new_dup = duplicate_fraction(new_b, new_a, new_c, pred_boxes_img)
            old_coverage, old_max_share = image_coverage(old_b, pred_scores.shape[0])
            new_coverage, new_max_share = image_coverage(new_b, pred_scores.shape[0])

            count_map = {
                "old_candidates": current_candidate.sum(),
                "margin_candidates": margin_candidate.sum(),
                "peak_candidates": peak_candidate.sum(),
                "new_candidates": proposed_candidate.sum(),
                "old_selected": old_b.numel(),
                "margin_selected": margin_b.numel(),
                "peak_selected": peak_b.numel(),
                "new_selected": new_b.numel(),
            }
            for key, value in count_map.items():
                totals[key] += float(value.item() if torch.is_tensor(value) else value)
            totals["old_duplicate_fraction_sum"] += old_dup
            totals["new_duplicate_fraction_sum"] += new_dup
            totals["old_coverage_sum"] += old_coverage
            totals["new_coverage_sum"] += new_coverage
            totals["old_max_share_sum"] += old_max_share
            totals["new_max_share_sum"] += new_max_share
            totals["scallop_old_selected_batches"] += float((old_c == 2).any().item())
            totals["scallop_new_selected_batches"] += float((new_c == 2).any().item())
            totals["scallop_old_candidate_batches"] += float((current_candidate & pred_class.eq(2)).any().item())
            totals["scallop_new_candidate_batches"] += float((proposed_candidate & pred_class.eq(2)).any().item())

            old_levels = level_ids(old_a, level_sizes)
            new_levels = level_ids(new_a, level_sizes)
            for level in range(len(level_sizes)):
                level_totals[level]["old_selected"] += float(old_levels.eq(level).sum().item())
                level_totals[level]["new_selected"] += float(new_levels.eq(level).sum().item())
            for class_id in range(nc):
                class_totals[class_id]["old_candidate"] += float((current_candidate & pred_class.eq(class_id)).sum().item())
                class_totals[class_id]["new_candidate"] += float((proposed_candidate & pred_class.eq(class_id)).sum().item())
                class_totals[class_id]["old_selected"] += float((old_c == class_id).sum().item())
                class_totals[class_id]["new_selected"] += float((new_c == class_id).sum().item())
                class_totals[class_id]["old_selected_batches"] += float((old_c == class_id).any().item())
                class_totals[class_id]["new_selected_batches"] += float((new_c == class_id).any().item())

            for name, scores, margins in (
                ("old", old_s, class_margin[old_b, old_a] if old_b.numel() else class_margin.new_empty(0)),
                ("new", new_s, class_margin[new_b, new_a] if new_b.numel() else class_margin.new_empty(0)),
            ):
                quantiles = finite_quantiles(scores)
                selected_score_stats[f"{name}_p50"].append(quantiles[1])
                selected_score_stats[f"{name}_p90"].append(quantiles[3])
                selected_score_stats[f"{name}_p95"].append(quantiles[4])
                margin_stats[f"{name}_p50"].append(finite_quantiles(margins)[1])
                margin_stats[f"{name}_p90"].append(finite_quantiles(margins)[3])

            numeric_values = [
                float(current_candidate.sum().item()),
                float(proposed_candidate.sum().item()),
                old_dup,
                new_dup,
                jaccard,
            ]
            finite &= all(math.isfinite(value) for value in numeric_values)
            batch_rows.append(
                {
                    "batch": batch_index + 1,
                    "old_candidates": int(current_candidate.sum().item()),
                    "margin_candidates": int(margin_candidate.sum().item()),
                    "peak_candidates": int(peak_candidate.sum().item()),
                    "new_candidates": int(proposed_candidate.sum().item()),
                    "old_selected": int(old_b.numel()),
                    "margin_selected": int(margin_b.numel()),
                    "peak_selected": int(peak_b.numel()),
                    "new_selected": int(new_b.numel()),
                    "candidate_retention": float(proposed_candidate.sum().item() / max(current_candidate.sum().item(), 1)),
                    "selected_retention": float(new_b.numel() / max(old_b.numel(), 1)),
                    "selection_jaccard": jaccard,
                    "old_duplicate_fraction": old_dup,
                    "new_duplicate_fraction": new_dup,
                    "old_image_coverage": old_coverage,
                    "new_image_coverage": new_coverage,
                    "old_max_image_share": old_max_share,
                    "new_max_image_share": new_max_share,
                    "old_score_p50": finite_quantiles(old_s)[1],
                    "new_score_p50": finite_quantiles(new_s)[1],
                    "old_score_p90": finite_quantiles(old_s)[3],
                    "new_score_p90": finite_quantiles(new_s)[3],
                    "new_margin_p50": finite_quantiles(class_margin[new_b, new_a] if new_b.numel() else class_margin.new_empty(0))[1],
                    "new_margin_p90": finite_quantiles(class_margin[new_b, new_a] if new_b.numel() else class_margin.new_empty(0))[3],
                }
            )
        measured += 1
        if measured % 10 == 0 or measured == 1:
            print(
                f"batch {measured}/{args.batches}: "
                f"old cand/sel={int(count_map['old_candidates']):d}/{int(count_map['old_selected']):d}, "
                f"new cand/sel={int(count_map['new_candidates']):d}/{int(count_map['new_selected']):d}, "
                f"retention={float(count_map['new_selected']) / max(float(count_map['old_selected']), 1):.1%}"
            )

    if measured == 0:
        raise RuntimeError("No training batches were available for audit.")

    batch_rows_path = out_dir / "fps_selection_audit_batches.csv"
    with batch_rows_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(batch_rows[0]))
        writer.writeheader()
        writer.writerows(batch_rows)

    def avg_count(key: str) -> float:
        return totals[key] / measured

    summary = {
        "checkpoint": checkpoint,
        "batches": measured,
        "batch_size": args.batch,
        "margin_threshold": args.margin_thr,
        "margin_condition": "p1 - p2 >= threshold",
        "local_peak_condition": "3x3 per-level local maximum",
        "finite": finite,
        "old_candidate_mean": avg_count("old_candidates"),
        "margin_candidate_mean": avg_count("margin_candidates"),
        "peak_candidate_mean": avg_count("peak_candidates"),
        "new_candidate_mean": avg_count("new_candidates"),
        "old_selected_mean": avg_count("old_selected"),
        "margin_selected_mean": avg_count("margin_selected"),
        "peak_selected_mean": avg_count("peak_selected"),
        "new_selected_mean": avg_count("new_selected"),
        "candidate_retention_mean": avg_count("new_candidates") / max(avg_count("old_candidates"), 1e-9),
        "selected_retention_mean": avg_count("new_selected") / max(avg_count("old_selected"), 1e-9),
        "old_duplicate_fraction_mean": totals["old_duplicate_fraction_sum"] / measured,
        "new_duplicate_fraction_mean": totals["new_duplicate_fraction_sum"] / measured,
        "old_image_coverage_mean": totals["old_coverage_sum"] / measured,
        "new_image_coverage_mean": totals["new_coverage_sum"] / measured,
        "old_max_image_share_mean": totals["old_max_share_sum"] / measured,
        "new_max_image_share_mean": totals["new_max_share_sum"] / measured,
        "selection_jaccard_mean": mean_or_nan(jaccard_stats),
        "selection_jaccard_std": std_or_nan(jaccard_stats),
        "scallop_old_candidate_batch_ratio": totals["scallop_old_candidate_batches"] / measured,
        "scallop_new_candidate_batch_ratio": totals["scallop_new_candidate_batches"] / measured,
        "scallop_old_selected_batch_ratio": totals["scallop_old_selected_batches"] / measured,
        "scallop_new_selected_batch_ratio": totals["scallop_new_selected_batches"] / measured,
    }

    summary_path = out_dir / "fps_selection_audit_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)

    class_names = list(validator.data.get("names", {}).values())
    report_lines = [
        "# FPS selection audit (200 training batches)",
        "",
        f"- Checkpoint: `{checkpoint}`",
        f"- Batches: `{measured}`; batch size: `{args.batch}`",
        f"- Proposed class-margin threshold: `{args.margin_thr}`",
        "- Local peak: per-level 3x3 maximum on detached p_max",
        f"- Finite diagnostics: `{finite}`",
        "",
        "## Overall selection counts",
        "",
        "| selector | candidate mean | selected mean | relative to old selected |",
        "|---|---:|---:|---:|",
        f"| old FPS-v2 | {summary['old_candidate_mean']:.2f} | {summary['old_selected_mean']:.2f} | 100.0% |",
        f"| margin only | {summary['margin_candidate_mean']:.2f} | {summary['margin_selected_mean']:.2f} | {summary['margin_selected_mean'] / max(summary['old_selected_mean'], 1e-9):.1%} |",
        f"| local peak only | {summary['peak_candidate_mean']:.2f} | {summary['peak_selected_mean']:.2f} | {summary['peak_selected_mean'] / max(summary['old_selected_mean'], 1e-9):.1%} |",
        f"| margin + peak | {summary['new_candidate_mean']:.2f} | {summary['new_selected_mean']:.2f} | {summary['selected_retention_mean']:.1%} |",
        "",
        "## Coverage and duplicate proxy",
        "",
        f"- Candidate retention (new/old): `{summary['candidate_retention_mean']:.1%}`",
        f"- Selected retention (new/old): `{summary['selected_retention_mean']:.1%}`",
        f"- Selection Jaccard (new vs old): `{summary['selection_jaccard_mean']:.3f} ± {summary['selection_jaccard_std']:.3f}`",
        f"- Same-image/class selected duplicate fraction (IoU>0.5): old `{summary['old_duplicate_fraction_mean']:.1%}`, new `{summary['new_duplicate_fraction_mean']:.1%}`",
        f"- Images contributing selected samples: old `{summary['old_image_coverage_mean']:.2f}`, new `{summary['new_image_coverage_mean']:.2f}` per batch",
        f"- Largest single-image share: old `{summary['old_max_image_share_mean']:.1%}`, new `{summary['new_max_image_share_mean']:.1%}`",
        "",
        "## Score and class coverage",
        "",
        f"- Selected score P50 (old/new): `{mean_or_nan(selected_score_stats['old_p50']):.4f}` / `{mean_or_nan(selected_score_stats['new_p50']):.4f}`",
        f"- Selected score P90 (old/new): `{mean_or_nan(selected_score_stats['old_p90']):.4f}` / `{mean_or_nan(selected_score_stats['new_p90']):.4f}`",
        f"- Selected class-margin P50 (old/new): `{mean_or_nan(margin_stats['old_p50']):.4f}` / `{mean_or_nan(margin_stats['new_p50']):.4f}`",
        f"- Selected class-margin P90 (old/new): `{mean_or_nan(margin_stats['old_p90']):.4f}` / `{mean_or_nan(margin_stats['new_p90']):.4f}`",
        "",
        "| class | old candidate/batch | new candidate/batch | old selected/batch | new selected/batch | old selected-batch ratio | new selected-batch ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for class_id in range(nc):
        name = class_names[class_id] if class_id < len(class_names) else str(class_id)
        values = class_totals[class_id]
        report_lines.append(
            f"| {name} | {values['old_candidate'] / measured:.2f} | {values['new_candidate'] / measured:.2f} | "
            f"{values['old_selected'] / measured:.2f} | {values['new_selected'] / measured:.2f} | "
            f"{values['old_selected_batches'] / measured:.1%} | {values['new_selected_batches'] / measured:.1%} |"
        )
    report_lines += [
        "",
        "| level | old selected/batch | new selected/batch |",
        "|---|---:|---:|",
    ]
    for level in range(len(level_sizes)):
        report_lines.append(
            f"| P{level + 3} | {level_totals[level]['old_selected'] / measured:.2f} | {level_totals[level]['new_selected'] / measured:.2f} |"
        )
    report_lines += [
        "",
        "## Interpretation guardrails",
        "",
        "This audit measures selection behavior only; it cannot prove an unlabeled candidate is true background.",
        "Training should proceed only if candidate/selected coverage remains adequate, especially for scallop, and the new selector does not collapse a detection level.",
    ]
    report_path = out_dir / "fps_selection_audit_200batches.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("\nAudit summary")
    for key in (
        "old_candidate_mean",
        "margin_candidate_mean",
        "peak_candidate_mean",
        "new_candidate_mean",
        "old_selected_mean",
        "margin_selected_mean",
        "peak_selected_mean",
        "new_selected_mean",
        "candidate_retention_mean",
        "selected_retention_mean",
        "old_duplicate_fraction_mean",
        "new_duplicate_fraction_mean",
        "selection_jaccard_mean",
        "scallop_old_selected_batch_ratio",
        "scallop_new_selected_batch_ratio",
        "finite",
    ):
        print(f"{key}: {summary[key]}")
    print(f"batch CSV: {batch_rows_path}")
    print(f"summary CSV: {summary_path}")
    print(f"report: {report_path}")


if __name__ == "__main__":
    main(parse_args())
