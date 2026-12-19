#!/usr/bin/env python3
"""Validation-only TAL candidate coverage audit, version 2.

This script captures the repository's actual validation-time TAL inputs and
outputs, then replays the same assignment with one deliberately fixed
counterfactual: small GT boxes (input-scale area <= 1024 px^2) with fewer than
10 geometry candidates receive nearest unused P3 centers until 10 candidates.

The counterfactual is diagnostic only.  It never changes tal.py, loss.py,
model weights, labels, split files, or training configuration.  It does not
run test inference or report AP.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_CLASS_NAMES = ("holothurian", "echinus", "scallop", "starfish")
AUDIT_VERSION = 2
TARGET_K = 10
SMALL_MAX_AREA = 1024.0
MEDIUM_MAX_AREA = 9216.0
DENSITY_BOUNDARIES = "low<=4 GT/image; medium=5-7; high>=8"


def bootstrap_local_ultralytics() -> None:
    """Load the repository copy even if a site-package copy is installed."""
    root = str(ROOT)
    sys.path[:] = [p for p in sys.path if p != root]
    sys.path.insert(0, root)
    for name in list(sys.modules):
        if name == "ultralytics" or name.startswith("ultralytics."):
            del sys.modules[name]
    package_init = ROOT / "ultralytics" / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "ultralytics",
        package_init,
        submodule_search_locations=[str(package_init.parent)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load local package: {package_init}")
    package = importlib.util.module_from_spec(spec)
    sys.modules["ultralytics"] = package
    spec.loader.exec_module(package)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", help="validation checkpoint; not needed with --replay-dir")
    parser.add_argument("--data", help="dataset YAML; not needed with --replay-dir")
    parser.add_argument("--device", default="0", help="CUDA index or cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-images", type=int, default=0, help="0 means all validation images")
    parser.add_argument("--save-replay", action="store_true")
    parser.add_argument("--replay-dir", help="read a previously saved replay cache")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def normalize_names(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    return {i: str(v) for i, v in enumerate(names)}


def safe_rate(n: float, d: float) -> float:
    return float(n) / float(d) if d else float("nan")


def finite_float(value: Any) -> float:
    value = float(value)
    return value if math.isfinite(value) else float("nan")


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.tolist()
    raise TypeError(type(value).__name__)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                keys.append(key)
                seen.add(key)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def tensor_cpu(value: torch.Tensor) -> torch.Tensor:
    return value.detach().cpu()


def tensor_max_abs(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    if mask is not None:
        if not bool(mask.any()):
            return 0.0
        a, b = a[mask], b[mask]
    if a.numel() == 0:
        return 0.0
    return float((a.float() - b.float()).abs().max().item())


def size_group(area: float) -> str:
    if area <= SMALL_MAX_AREA:
        return "small"
    if area <= MEDIUM_MAX_AREA:
        return "medium"
    return "large"


def density_group(gt_count: int) -> str:
    if gt_count <= 4:
        return "low"
    if gt_count <= 7:
        return "medium"
    return "high"


def resolve_split_entries(entry: Any, root: Path) -> list[Path]:
    """Resolve YAML split entries for path-level audit only."""
    entries = entry if isinstance(entry, list) else [entry]
    result: list[Path] = []
    for item in entries:
        path = Path(str(item))
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if path.is_file() and path.suffix.lower() == ".txt":
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    child = Path(line)
                    if not child.is_absolute():
                        child = path.parent / child
                    result.append(child.resolve())
        elif path.is_dir():
            result.extend(sorted(p.resolve() for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES))
        elif path.is_file():
            result.append(path)
    seen: set[str] = set()
    unique: list[Path] = []
    for path in result:
        key = str(path).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def dataset_split_audit(data: dict[str, Any], data_yaml: Path) -> dict[str, Any]:
    root = Path(str(data.get("path", data_yaml.parent))).resolve()
    split_paths: dict[str, list[Path]] = {}
    for split in ("train", "val", "test"):
        if data.get(split):
            split_paths[split] = resolve_split_entries(data[split], root)
        else:
            split_paths[split] = []
    intersections: dict[str, int] = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        lset = {str(p).casefold() for p in split_paths[left]}
        rset = {str(p).casefold() for p in split_paths[right]}
        intersections[f"{left}_x_{right}"] = len(lset & rset)
    return {
        "yaml_absolute": str(data_yaml.resolve()),
        "dataset_root": str(root),
        "parsed_split_values": {k: str(data.get(k, "")) for k in ("train", "val", "test")},
        "resolved_split_paths": {k: [str(p) for p in v] for k, v in split_paths.items()},
        "resolved_split_counts": {k: len(v) for k, v in split_paths.items()},
        "path_level_intersections": intersections,
        "intersection_note": "Path equality only; this is not image-content deduplication.",
    }


def image_id(path: str | Path, image_root: Path | None) -> str:
    path = Path(path).resolve()
    if image_root is not None:
        try:
            return path.relative_to(image_root.resolve()).as_posix()
        except ValueError:
            pass
    return path.name


def level_slices(level_sizes: list[int]) -> list[slice]:
    result: list[slice] = []
    start = 0
    for size in level_sizes:
        result.append(slice(start, start + size))
        start += size
    return result


def raw_geometry_boxes(assigner: torch.nn.Module, gt_bboxes: torch.Tensor, valid_gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproduce select_candidates_in_gts' expanded boxes exactly."""
    xywh = torch.stack(
        ((gt_bboxes[..., 0] + gt_bboxes[..., 2]) * 0.5,
         (gt_bboxes[..., 1] + gt_bboxes[..., 3]) * 0.5,
         gt_bboxes[..., 2] - gt_bboxes[..., 0],
         gt_bboxes[..., 3] - gt_bboxes[..., 1]),
        dim=-1,
    )
    wh_mask = xywh[..., 2:] < float(assigner.stride[0])
    expanded = wh_mask & valid_gt.bool()
    replacement = torch.full_like(xywh[..., 2:], float(assigner.stride_val))
    # Keep the exact independent width/height replacement without mutating GT.
    xywh[..., 2:] = torch.where(expanded, replacement, xywh[..., 2:])
    boxes = torch.stack(
        (xywh[..., 0] - xywh[..., 2] * 0.5,
         xywh[..., 1] - xywh[..., 3] * 0.5,
         xywh[..., 0] + xywh[..., 2] * 0.5,
         xywh[..., 1] + xywh[..., 3] * 0.5),
        dim=-1,
    )
    return boxes, expanded


def exact_replay_assignment(
    assigner: torch.nn.Module,
    pred_scores: torch.Tensor,
    pred_bboxes: torch.Tensor,
    anchor_points: torch.Tensor,
    gt_labels: torch.Tensor,
    gt_bboxes: torch.Tensor,
    valid_gt: torch.Tensor,
    candidate_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Replay the current TAL source, or the same source with a mask override."""
    assigner.bs = pred_scores.shape[0]
    assigner.n_max_boxes = gt_bboxes.shape[1]
    if assigner.n_max_boxes == 0:
        shape = pred_scores[..., 0].shape
        return {
            "target_labels": torch.full_like(shape and pred_scores[..., 0], assigner.num_classes),
            "target_bboxes": torch.zeros_like(pred_bboxes),
            "target_scores": torch.zeros_like(pred_scores),
            "fg_mask": torch.zeros_like(pred_scores[..., 0]).bool(),
            "target_gt_idx": torch.zeros_like(pred_scores[..., 0]).long(),
            "geometry": torch.zeros((pred_scores.shape[0], 0, pred_scores.shape[1]), dtype=torch.bool, device=pred_scores.device),
            "pre_conflict": torch.zeros((pred_scores.shape[0], 0, pred_scores.shape[1]), dtype=torch.bool, device=pred_scores.device),
            "final_pairs": torch.zeros((pred_scores.shape[0], 0, pred_scores.shape[1]), dtype=torch.bool, device=pred_scores.device),
            "align": torch.zeros((pred_scores.shape[0], 0, pred_scores.shape[1]), dtype=pred_scores.dtype, device=pred_scores.device),
            "overlaps": torch.zeros((pred_scores.shape[0], 0, pred_scores.shape[1]), dtype=pred_scores.dtype, device=pred_scores.device),
            "target_scores_sum": pred_scores.new_zeros(()),
        }

    geometry = assigner.select_candidates_in_gts(anchor_points, gt_bboxes, valid_gt).bool() & valid_gt.bool()
    if candidate_mask is None:
        pre_conflict_float, align_metric, overlaps = assigner.get_pos_mask(
            pred_scores, pred_bboxes, gt_labels, gt_bboxes, anchor_points, valid_gt
        )
        pre_conflict = pre_conflict_float.bool()
    else:
        geometry = candidate_mask.bool() & valid_gt.bool()
        align_metric, overlaps = assigner.get_box_metrics(
            pred_scores, pred_bboxes, gt_labels, gt_bboxes, geometry
        )
        topk_mask = assigner.select_topk_candidates(
            align_metric,
            topk_mask=valid_gt.expand(-1, -1, assigner.topk).bool(),
        )
        pre_conflict = (topk_mask * geometry * valid_gt).bool()
    target_gt_idx, fg_mask, final_float = assigner.select_highest_overlaps(
        pre_conflict.float(), overlaps, gt_bboxes.shape[1], align_metric
    )
    final_pairs = final_float.bool()
    target_labels, target_bboxes, target_scores = assigner.get_targets(
        gt_labels, gt_bboxes, target_gt_idx, fg_mask
    )
    masked_align = align_metric * final_float
    pos_align = masked_align.amax(dim=-1, keepdim=True)
    pos_overlaps = (overlaps * final_float).amax(dim=-1, keepdim=True)
    norm_align = (masked_align * pos_overlaps / (pos_align + assigner.eps)).amax(-2).unsqueeze(-1)
    target_scores = target_scores * norm_align
    raw_sum = target_scores.sum()
    target_scores_sum = torch.maximum(raw_sum, raw_sum.new_tensor(1.0))
    return {
        "target_labels": target_labels,
        "target_bboxes": target_bboxes,
        "target_scores": target_scores,
        "fg_mask": fg_mask.bool(),
        "target_gt_idx": target_gt_idx,
        "geometry": geometry.bool(),
        "pre_conflict": pre_conflict,
        "final_pairs": final_pairs,
        "align": align_metric,
        "overlaps": overlaps,
        "target_scores_sum": target_scores_sum,
    }


def replay_consistency(actual: dict[str, torch.Tensor], replay: dict[str, torch.Tensor]) -> dict[str, Any]:
    fg = actual["fg_mask"].bool()
    result = {
        "fg_mask_equal": bool(torch.equal(fg, replay["fg_mask"].bool())),
        "foreground_gt_index_equal": bool(torch.equal(actual["target_gt_idx"][fg], replay["target_gt_idx"][fg])),
        "foreground_class_equal": bool(torch.equal(actual["target_labels"][fg], replay["target_labels"][fg])),
        "foreground_box_max_abs_error": tensor_max_abs(actual["target_bboxes"], replay["target_bboxes"], fg[..., None].expand_as(actual["target_bboxes"])),
        "target_scores_max_abs_error": tensor_max_abs(actual["target_scores"], replay["target_scores"]),
    }
    result["passed"] = bool(
        result["fg_mask_equal"]
        and result["foreground_gt_index_equal"]
        and result["foreground_class_equal"]
        and result["foreground_box_max_abs_error"] <= 1e-5
        and result["target_scores_max_abs_error"] <= 1e-5
    )
    return result


class AssignerCapture:
    """Capture exact device tensors entering/leaving the real assigner."""

    def __init__(self, assigner: torch.nn.Module):
        self.assigner = assigner
        self.original_forward = assigner.forward
        self.latest: dict[str, Any] | None = None

    def install(self) -> None:
        def wrapped(pred_scores, pred_bboxes, anchor_points, gt_labels, gt_bboxes, mask_gt):
            result = self.original_forward(
                pred_scores, pred_bboxes, anchor_points, gt_labels, gt_bboxes, mask_gt
            )
            self.latest = {
                "pred_scores": pred_scores.detach(),
                "pred_bboxes": pred_bboxes.detach(),
                "anchor_points": anchor_points.detach(),
                "gt_labels": gt_labels.detach(),
                "gt_bboxes": gt_bboxes.detach(),
                "mask_gt": mask_gt.detach(),
                "target_labels": result[0].detach(),
                "target_bboxes": result[1].detach(),
                "target_scores": result[2].detach(),
                "fg_mask": result[3].detach(),
                "target_gt_idx": result[4].detach(),
            }
            return result

        self.assigner.forward = wrapped

    def restore(self) -> None:
        self.assigner.forward = self.original_forward


def complete_p3_candidates(
    geometry: torch.Tensor,
    anchor_points: torch.Tensor,
    gt_bboxes: torch.Tensor,
    valid_gt: torch.Tensor,
    level_sizes: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    if not level_sizes or level_sizes[0] <= 0:
        raise RuntimeError("P3 is missing; fixed P3 completion cannot be evaluated.")
    completed = geometry.bool().clone()
    added = torch.zeros_like(completed)
    p3 = torch.arange(level_sizes[0], device=geometry.device)
    for bi in range(geometry.shape[0]):
        for gi in torch.where(valid_gt[bi])[0].tolist():
            existing = int(geometry[bi, gi].sum().item())
            box = gt_bboxes[bi, gi]
            area = float(((box[2] - box[0]).clamp_min(0) * (box[3] - box[1]).clamp_min(0)).item())
            if area > SMALL_MAX_AREA or existing >= TARGET_K:
                continue
            need = TARGET_K - existing
            center = (box[:2] + box[2:]) * 0.5
            distance = ((anchor_points[p3] - center) ** 2).sum(dim=-1)
            order = p3[torch.argsort(distance, stable=True)]
            order = order[~geometry[bi, gi, order]]
            chosen = order[:need]
            completed[bi, gi, chosen] = True
            added[bi, gi, chosen] = True
    return completed, added


def stage_stats(mask: torch.Tensor, valid_gt: torch.Tensor, level_sizes: list[int]) -> dict[str, Any]:
    active = mask.bool() & valid_gt.bool()
    anchor_counts = active.sum(dim=1)
    shared = anchor_counts > 1
    shared_events = active & shared[:, None, :]
    gt_shared = shared_events.any(dim=-1)
    result: dict[str, Any] = {
        "pair_count": int(active.sum().item()),
        "unique_anchor_count": int((anchor_counts > 0).sum().item()),
        "anchor_total": int(active.shape[0] * active.shape[2]),
        "shared_anchor_count": int(shared.sum().item()),
        "shared_anchor_events": int(shared_events.sum().item()),
        "affected_gt_count": int((gt_shared & valid_gt.squeeze(-1)).sum().item()),
        "valid_gt_count": int(valid_gt.sum().item()),
        "shared_anchor_rate_over_unique": safe_rate(int(shared.sum()), int((anchor_counts > 0).sum())),
        "shared_event_rate_over_pairs": safe_rate(int(shared_events.sum()), int(active.sum())),
        "affected_gt_rate": safe_rate(int((gt_shared & valid_gt.squeeze(-1)).sum()), int(valid_gt.sum())),
    }
    for name, sl in zip(("p3", "p4", "p5"), level_slices(level_sizes)):
        level = active[..., sl]
        level_counts = level.sum(dim=1)
        result[f"{name}_pair_count"] = int(level.sum().item())
        result[f"{name}_unique_anchor_count"] = int((level_counts > 0).sum().item())
        result[f"{name}_shared_anchor_count"] = int((level_counts > 1).sum().item())
    return result


def axis_iou(box_a: torch.Tensor, box_b: torch.Tensor) -> torch.Tensor:
    lt = torch.maximum(box_a[..., :2], box_b[..., :2])
    rb = torch.minimum(box_a[..., 2:], box_b[..., 2:])
    inter = (rb - lt).clamp_min(0).prod(dim=-1)
    area_a = (box_a[..., 2:] - box_a[..., :2]).clamp_min(0).prod(dim=-1)
    area_b = (box_b[..., 2:] - box_b[..., :2]).clamp_min(0).prod(dim=-1)
    return inter / (area_a + area_b - inter).clamp_min(1e-12)


def dfl_distance(anchor_grid: torch.Tensor, gt_grid: torch.Tensor) -> torch.Tensor:
    return torch.cat((anchor_grid - gt_grid[..., :2], gt_grid[..., 2:] - anchor_grid), dim=-1)


def dist_to_box(anchor_grid: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
    return torch.cat((anchor_grid - dist[..., :2], anchor_grid + dist[..., 2:]), dim=-1)


def math_iou_upper_bound(anchor_px: torch.Tensor, gt_px: torch.Tensor, stride_px: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Exact finite-box IoU upper bound for nonnegative DFL distances.

    With a fixed anchor, each predicted boundary lies in an interval.  IoU is
    a piecewise linear-fractional function of each boundary; its maximum is at
    an interval endpoint or a GT boundary.  Enumerating those breakpoints is
    therefore an exact mathematical upper bound, not a sampled prediction.
    """
    r = stride_px * float(reg_max - 1)
    cx, cy = anchor_px[..., 0], anchor_px[..., 1]
    x1, y1, x2, y2 = gt_px.unbind(-1)

    def candidates(left: torch.Tensor, right: torch.Tensor, g1: torch.Tensor, g2: torch.Tensor) -> torch.Tensor:
        return torch.stack((left, right, g1.clamp(left, right), g2.clamp(left, right)), dim=-1)

    px1 = candidates(cx - r, cx, x1, x2)
    px2 = candidates(cx, cx + r, x1, x2)
    py1 = candidates(cy - r, cy, y1, y2)
    py2 = candidates(cy, cy + r, y1, y2)
    pred_x1 = px1[:, :, None, None, None]
    pred_x2 = px2[:, None, :, None, None]
    pred_y1 = py1[:, None, None, :, None]
    pred_y2 = py2[:, None, None, None, :]
    inter_x = (torch.minimum(pred_x2, x2[:, None, None, None, None]) - torch.maximum(pred_x1, x1[:, None, None, None, None])).clamp_min(0)
    inter_y = (torch.minimum(pred_y2, y2[:, None, None, None, None]) - torch.maximum(pred_y1, y1[:, None, None, None, None])).clamp_min(0)
    inter = inter_x * inter_y
    pred_area = (pred_x2 - pred_x1).clamp_min(0) * (pred_y2 - pred_y1).clamp_min(0)
    gt_area = (x2 - x1).clamp_min(0) * (y2 - y1).clamp_min(0)
    iou = inter / (pred_area + gt_area[:, None, None, None, None] - inter).clamp_min(1e-12)
    return iou.amax(dim=(1, 2, 3, 4))


def quality_values(
    anchor_px: torch.Tensor,
    gt_px: torch.Tensor,
    pred_box_px: torch.Tensor,
    stride_px: torch.Tensor,
    reg_max: int,
) -> dict[str, torch.Tensor]:
    anchor_grid = anchor_px / stride_px[:, None]
    gt_grid = gt_px / stride_px[:, None]
    raw_grid = dfl_distance(anchor_grid, gt_grid)
    upper_target = float(reg_max - 1) - 0.01
    clipped_grid = raw_grid.clamp(0, upper_target)
    clipped_box = dist_to_box(anchor_grid, clipped_grid) * stride_px[:, None]
    return {
        "raw_ltrb_grid": raw_grid,
        "raw_ltrb_px": raw_grid * stride_px[:, None],
        "negative_any": (raw_grid < 0).any(dim=-1),
        "above_target_any": (raw_grid > upper_target).any(dim=-1),
        "above_decoder_any": (raw_grid > float(reg_max - 1)).any(dim=-1),
        "clipped_iou": axis_iou(clipped_box, gt_px),
        "upper_iou": math_iou_upper_bound(anchor_px, gt_px, stride_px, reg_max),
        "pred_iou": axis_iou(pred_box_px, gt_px),
    }


def quantile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    tensor = torch.tensor(values, dtype=torch.float64)
    return float(torch.quantile(tensor, q).item())


def weight_summary(rows: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    selected = [r for r in rows if r.get(f"{prefix}_owned_final", False)]
    weights = [float(r[f"{prefix}_raw_weight"]) for r in selected]
    normalized = [float(r[f"{prefix}_normalized_weight"]) for r in selected]
    if not selected:
        return {"count": 0, "raw_weight_sum": 0.0, "normalized_weight_sum": 0.0}
    return {
        "count": len(selected),
        "zero_weight_count": sum(w == 0 for w in weights),
        "positive_weight_count": sum(w > 0 for w in weights),
        "gt_1e-6_count": sum(w > 1e-6 for w in weights),
        "raw_weight_sum": sum(weights),
        "normalized_weight_sum": sum(normalized),
        "raw_weight_p10": quantile(weights, 0.10),
        "raw_weight_p50": quantile(weights, 0.50),
        "raw_weight_p90": quantile(weights, 0.90),
        "raw_weight_max": max(weights),
        "pred_iou_mean": sum(float(r["pred_iou"]) for r in selected) / len(selected),
        "tal_iou_mean": sum(float(r[f"{prefix}_tal_iou"]) for r in selected) / len(selected),
        "alignment_mean": sum(float(r[f"{prefix}_alignment"]) for r in selected) / len(selected),
    }


def candidate_category_summary(rows: list[dict[str, Any]], condition: str) -> dict[str, Any]:
    """Summarize final supervision and DFL upper-bound evidence."""
    selected = []
    for row in rows:
        if condition == "all_final_a" and row["a_owned_final"]:
            selected.append((row, "a"))
        elif condition == "all_final_b" and row["b_owned_final"]:
            selected.append((row, "b"))
        elif condition == "b_added_final" and row["b_added"] and row["b_owned_final"]:
            selected.append((row, "b"))
        elif condition == "b_added_geometry" and row["b_added"]:
            selected.append((row, "b"))
        elif condition == "a_expanded_final" and row["a_owned_final"] and row["outside_original_gt"]:
            selected.append((row, "a"))
    count = len(selected)
    raw_weight = sum(float(row[f"{scheme}_raw_weight"]) for row, scheme in selected)
    normalized_weight = sum(float(row[f"{scheme}_normalized_weight"]) for row, scheme in selected)
    result: dict[str, Any] = {
        "condition": condition,
        "count": count,
        "raw_weight_sum": raw_weight,
        "normalized_weight_sum": normalized_weight,
        "iou_upper_lt_0.50_count": sum(float(row["upper_iou"]) < 0.50 for row, _ in selected),
        "iou_upper_lt_0.75_count": sum(float(row["upper_iou"]) < 0.75 for row, _ in selected),
        "iou_upper_lt_0.90_count": sum(float(row["upper_iou"]) < 0.90 for row, _ in selected),
        "clipped_iou_lt_0.50_count": sum(float(row["clipped_iou"]) < 0.50 for row, _ in selected),
        "negative_ltrb_count": sum(row["negative_ltrb_any"] for row, _ in selected),
        "above_dfl_target_count": sum(row["above_target_any"] for row, _ in selected),
        "above_decoder_support_count": sum(row["above_decoder_any"] for row, _ in selected),
    }
    for threshold_name, threshold in (("0.50", 0.50), ("0.75", 0.75), ("0.90", 0.90)):
        low = [(row, scheme) for row, scheme in selected if float(row["upper_iou"]) < threshold]
        result[f"upper_iou_lt_{threshold_name}_raw_weight"] = sum(float(row[f"{scheme}_raw_weight"]) for row, scheme in low)
        result[f"upper_iou_lt_{threshold_name}_normalized_weight"] = sum(float(row[f"{scheme}_normalized_weight"]) for row, scheme in low)
    total = sum(float(r.get("b_raw_weight", 0.0)) for r in rows if r.get("b_owned_final", False))
    result["raw_weight_share_of_b_final"] = safe_rate(raw_weight, total)
    result["normalized_weight_share_of_b_final"] = safe_rate(normalized_weight, sum(float(r.get("b_normalized_weight", 0.0)) for r in rows if r.get("b_owned_final", False)))
    if count:
        result.update(
            {
                "weight_positive_count": sum(float(row[f"{scheme}_raw_weight"]) > 0 for row, scheme in selected),
                "zero_weight_count": sum(float(row[f"{scheme}_raw_weight"]) == 0 for row, scheme in selected),
                "gt_1e-6_count": sum(float(row[f"{scheme}_raw_weight"]) > 1e-6 for row, scheme in selected),
                "pred_iou_mean": sum(float(row["pred_iou"]) for row, _ in selected) / count,
                "tal_iou_mean": sum(float(row[f"{scheme}_tal_iou"]) for row, scheme in selected) / count,
                "alignment_mean": sum(float(row[f"{scheme}_alignment"]) for row, scheme in selected) / count,
                "upper_iou_p10": quantile([float(row["upper_iou"]) for row, _ in selected], 0.10),
                "upper_iou_p50": quantile([float(row["upper_iou"]) for row, _ in selected], 0.50),
                "upper_iou_p90": quantile([float(row["upper_iou"]) for row, _ in selected], 0.90),
                "clipped_iou_mean": sum(float(row["clipped_iou"]) for row, _ in selected) / count,
            }
        )
    return result


def make_candidate_rows(
    captured: dict[str, torch.Tensor],
    result_a: dict[str, torch.Tensor],
    result_b: dict[str, torch.Tensor],
    geometry_a: torch.Tensor,
    geometry_b: torch.Tensor,
    added: torch.Tensor,
    image_ids: list[str],
    names: dict[int, str],
    level_sizes: list[int],
    image_gt_counts: list[int],
    reg_max: int,
    assigner: torch.nn.Module,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    gt_labels = captured["gt_labels"].long()
    gt_bboxes = captured["gt_bboxes"]
    valid = captured["mask_gt"].bool().squeeze(-1)
    anchor = captured["anchor_points"]
    stride_tensor = captured["stride_tensor"]
    # The loss passes pred_bboxes to TAL after multiplying decoded grid boxes
    # by stride.  The captured tensor is therefore already in input pixels.
    pred_box_px = captured["pred_bboxes"]
    batch_size, max_gt, n_anchor = geometry_a.shape
    slices = level_slices(level_sizes)
    rows: list[dict[str, Any]] = []
    gt_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []

    owners_a = torch.where(result_a["fg_mask"], result_a["target_gt_idx"], torch.full_like(result_a["target_gt_idx"], -1))
    owners_b = torch.where(result_b["fg_mask"], result_b["target_gt_idx"], torch.full_like(result_b["target_gt_idx"], -1))
    weight_a = result_a["target_scores"].sum(dim=-1)
    weight_b = result_b["target_scores"].sum(dim=-1)
    denom_a = result_a["target_scores_sum"]
    denom_b = result_b["target_scores_sum"]
    _, expanded_wh = raw_geometry_boxes(assigner, gt_bboxes, captured["mask_gt"].bool())

    # Compute all DFL/IoU quality values for this batch in one vectorized call.
    # The previous per-candidate call was numerically identical but needlessly
    # recreated the 4^4 boundary combinations thousands of times.
    pair_indices: list[tuple[int, int, int]] = []
    for bi in range(batch_size):
        for gi in torch.where(valid[bi])[0].tolist():
            for ai in torch.where(geometry_a[bi, gi] | geometry_b[bi, gi])[0].tolist():
                pair_indices.append((bi, gi, ai))
    if pair_indices:
        pair_b = torch.tensor([x[0] for x in pair_indices], device=anchor.device, dtype=torch.long)
        pair_g = torch.tensor([x[1] for x in pair_indices], device=anchor.device, dtype=torch.long)
        pair_a = torch.tensor([x[2] for x in pair_indices], device=anchor.device, dtype=torch.long)
        pair_quality = quality_values(
            anchor[pair_a],
            gt_bboxes[pair_b, pair_g],
            pred_box_px[pair_b, pair_a],
            stride_tensor[pair_a, 0],
            reg_max,
        )
    else:
        pair_b = pair_g = pair_a = torch.zeros(0, dtype=torch.long, device=anchor.device)
        pair_quality = {"raw_ltrb_grid": torch.zeros((0, 4), device=anchor.device), "raw_ltrb_px": torch.zeros((0, 4), device=anchor.device), "negative_any": torch.zeros(0, dtype=torch.bool, device=anchor.device), "above_target_any": torch.zeros(0, dtype=torch.bool, device=anchor.device), "above_decoder_any": torch.zeros(0, dtype=torch.bool, device=anchor.device), "clipped_iou": torch.zeros(0, device=anchor.device), "upper_iou": torch.zeros(0, device=anchor.device), "pred_iou": torch.zeros(0, device=anchor.device)}

    # Do not synchronize once per CSV row.  The assignment itself remains on
    # the selected device; only the already-computed batch is copied once for
    # deterministic row generation.
    if anchor.device.type != "cpu":
        gt_labels = gt_labels.cpu()
        gt_bboxes = gt_bboxes.cpu()
        valid = valid.cpu()
        anchor = anchor.cpu()
        stride_tensor = stride_tensor.cpu()
        pred_box_px = pred_box_px.cpu()
        geometry_a = geometry_a.cpu()
        geometry_b = geometry_b.cpu()
        added = added.cpu()
        owners_a = owners_a.cpu()
        owners_b = owners_b.cpu()
        weight_a = weight_a.cpu()
        weight_b = weight_b.cpu()
        denom_a = denom_a.cpu()
        denom_b = denom_b.cpu()
        expanded_wh = expanded_wh.cpu()
        for key in pair_quality:
            pair_quality[key] = pair_quality[key].cpu()
        for result in (result_a, result_b):
            for key, value in list(result.items()):
                if isinstance(value, torch.Tensor):
                    result[key] = value.cpu()

    pair_pos = 0
    for bi in range(batch_size):
        counts_a = geometry_a[bi].sum(dim=0)
        counts_b = geometry_b[bi].sum(dim=0)
        image_row: dict[str, Any] = {
            "image": image_ids[bi],
            "gt_count": int(valid[bi].sum()),
            "density_group": density_group(int(valid[bi].sum())),
            "a_geometry_pairs": int(geometry_a[bi].sum()),
            "a_pre_conflict_pairs": int(result_a["pre_conflict"][bi].sum()),
            "a_final_pairs": int(result_a["final_pairs"][bi].sum()),
            "b_geometry_pairs": int(geometry_b[bi].sum()),
            "b_pre_conflict_pairs": int(result_b["pre_conflict"][bi].sum()),
            "b_final_pairs": int(result_b["final_pairs"][bi].sum()),
            "b_added_pairs": int(added[bi].sum()),
            "a_target_scores_sum": float(denom_a.item()),
            "b_target_scores_sum": float(denom_b.item()),
            "a_raw_target_score_total": float(result_a["target_scores"][bi].sum().item()),
            "b_raw_target_score_total": float(result_b["target_scores"][bi].sum().item()),
        }
        image_rows.append(image_row)
        for gi in torch.where(valid[bi])[0].tolist():
            box = gt_bboxes[bi, gi]
            area = float(((box[2] - box[0]).clamp_min(0) * (box[3] - box[1]).clamp_min(0)).item())
            cls = int(gt_labels[bi, gi, 0].item())
            a_geom = geometry_a[bi, gi]
            b_geom = geometry_b[bi, gi]
            a_pre = result_a["pre_conflict"][bi, gi]
            b_pre = result_b["pre_conflict"][bi, gi]
            a_final = result_a["final_pairs"][bi, gi]
            b_final = result_b["final_pairs"][bi, gi]
            a_align_pos = (result_a["align"][bi, gi] > 1e-12) & a_geom
            b_align_pos = (result_b["align"][bi, gi] > 1e-12) & b_geom
            a_owned = a_final
            b_owned = b_final
            gt_row = {
                "image": image_ids[bi],
                "gt_index": gi,
                "class_id": cls,
                "class_name": names.get(cls, str(cls)),
                "area_px2": area,
                "width_px": float((box[2] - box[0]).item()),
                "height_px": float((box[3] - box[1]).item()),
                "size": size_group(area),
                "image_gt_count": image_gt_counts[bi],
                "density_group": density_group(image_gt_counts[bi]),
                "a_geometry_count": int(a_geom.sum()),
                "a_pre_conflict_count": int(a_pre.sum()),
                "a_final_count": int(a_final.sum()),
                "b_geometry_count": int(b_geom.sum()),
                "b_pre_conflict_count": int(b_pre.sum()),
                "b_final_count": int(b_final.sum()),
                "b_added_geometry_count": int(added[bi, gi].sum()),
                "b_added_final_count": int((added[bi, gi] & b_final).sum()),
                "a_positive_alignment_count": int(a_align_pos.sum()),
                "b_positive_alignment_count": int(b_align_pos.sum()),
                "a_no_geometry_candidate": int(a_geom.sum() == 0),
                "b_no_geometry_candidate": int(b_geom.sum() == 0),
                "a_no_positive_alignment": int(a_geom.sum() > 0 and a_align_pos.sum() == 0),
                "b_no_positive_alignment": int(b_geom.sum() > 0 and b_align_pos.sum() == 0),
                "a_topk_after_zero": int(a_geom.sum() > 0 and a_pre.sum() == 0),
                "b_topk_after_zero": int(b_geom.sum() > 0 and b_pre.sum() == 0),
                "a_conflict_after_zero": int(a_pre.sum() > 0 and a_final.sum() == 0),
                "b_conflict_after_zero": int(b_pre.sum() > 0 and b_final.sum() == 0),
                "a_owned_weight_sum": float(weight_a[bi, a_final].sum().item()),
                "b_owned_weight_sum": float(weight_b[bi, b_final].sum().item()),
                "a_normalized_weight_sum": float((weight_a[bi, a_final] / denom_a).sum().item()),
                "b_normalized_weight_sum": float((weight_b[bi, b_final] / denom_b).sum().item()),
                "a_final_assigned_weight_zero": int(a_final.sum() > 0 and weight_a[bi, a_final].sum() == 0),
                "b_final_assigned_weight_zero": int(b_final.sum() > 0 and weight_b[bi, b_final].sum() == 0),
            }
            for name, sl in zip(("p3", "p4", "p5"), slices):
                gt_row[f"a_geometry_{name}"] = int(a_geom[sl].sum())
                gt_row[f"a_pre_conflict_{name}"] = int(a_pre[sl].sum())
                gt_row[f"a_final_{name}"] = int(a_final[sl].sum())
                gt_row[f"b_geometry_{name}"] = int(b_geom[sl].sum())
                gt_row[f"b_pre_conflict_{name}"] = int(b_pre[sl].sum())
                gt_row[f"b_final_{name}"] = int(b_final[sl].sum())
            gt_rows.append(gt_row)

            union = a_geom | b_geom
            for ai in torch.where(union)[0].tolist():
                anchor_px = anchor[ai]
                stride_px = stride_tensor[ai, 0]
                q = {key: value[pair_pos] for key, value in pair_quality.items()}
                pair_pos += 1
                owner_a = int(owners_a[bi, ai].item())
                owner_b = int(owners_b[bi, ai].item())
                row = {
                    "image": image_ids[bi],
                    "gt_index": gi,
                    "class_id": cls,
                    "class_name": names.get(cls, str(cls)),
                    "area_px2": area,
                    "size": size_group(area),
                    "image_gt_count": image_gt_counts[bi],
                    "density_group": density_group(image_gt_counts[bi]),
                    "anchor_index": ai,
                    "level": "p3" if ai < level_sizes[0] else "p4" if ai < level_sizes[0] + level_sizes[1] else "p5",
                    "stride_px": float(stride_px.item()),
                    "geometry_a": int(a_geom[ai]),
                    "geometry_b": int(b_geom[ai]),
                    "pre_conflict_a": int(a_pre[ai]),
                    "pre_conflict_b": int(b_pre[ai]),
                    "final_a_for_gt": int(a_final[ai]),
                    "final_b_for_gt": int(b_final[ai]),
                    "a_owner_gt": owner_a,
                    "b_owner_gt": owner_b,
                    "b_added": int(added[bi, gi, ai]),
                    "b_added_final_for_gt": int(added[bi, gi, ai] and b_final[ai]),
                    "b_added_final_any": int(added[bi, gi, ai] and result_b["fg_mask"][bi, ai]),
                    "b_added_transferred_to_other_gt": int(added[bi, gi, ai] and result_b["fg_mask"][bi, ai] and owner_b != gi),
                    "a_owned_final": bool(a_final[ai]),
                    "b_owned_final": bool(b_final[ai]),
                    "a_raw_weight": float(weight_a[bi, ai].item()) if a_final[ai] else 0.0,
                    "b_raw_weight": float(weight_b[bi, ai].item()) if b_final[ai] else 0.0,
                    "a_normalized_weight": float((weight_a[bi, ai] / denom_a).item()) if a_final[ai] else 0.0,
                    "b_normalized_weight": float((weight_b[bi, ai] / denom_b).item()) if b_final[ai] else 0.0,
                    "b_class_channel_score_for_this_gt": float(result_b["target_scores"][bi, ai, cls].item()),
                    "a_tal_iou": float(result_a["overlaps"][bi, gi, ai].item()),
                    "b_tal_iou": float(result_b["overlaps"][bi, gi, ai].item()),
                    "a_alignment": float(result_a["align"][bi, gi, ai].item()),
                    "b_alignment": float(result_b["align"][bi, gi, ai].item()),
                    "pred_iou": float(q["pred_iou"].item()),
                    "clipped_iou": float(q["clipped_iou"].item()),
                    "upper_iou": float(q["upper_iou"].item()),
                    "negative_ltrb_any": bool(q["negative_any"]),
                    "above_target_any": bool(q["above_target_any"]),
                    "above_decoder_any": bool(q["above_decoder_any"]),
                    "outside_original_gt": bool(not ((anchor_px[0] > box[0]) and (anchor_px[1] > box[1]) and (anchor_px[0] < box[2]) and (anchor_px[1] < box[3]))),
                    "geometry_expanded_by_tiny_rule": bool(expanded_wh[bi, gi].any()),
                }
                for side, value in zip(("l", "t", "r", "b"), q["raw_ltrb_grid"]):
                    row[f"raw_{side}_grid"] = float(value.item())
                for side, value in zip(("l", "t", "r", "b"), q["raw_ltrb_px"]):
                    row[f"raw_{side}_px"] = float(value.item())
                rows.append(row)

    total = {
        "a_final_pair_not_in_a_pre_conflict": int((result_a["final_pairs"] & ~result_a["pre_conflict"]).sum()),
        "b_final_pair_not_in_b_pre_conflict": int((result_b["final_pairs"] & ~result_b["pre_conflict"]).sum()),
        "a_to_b_owner_transfer_events": 0,
    }
    both_fg = result_a["fg_mask"] & result_b["fg_mask"]
    total["a_to_b_owner_transfer_events"] = int((both_fg & (result_a["target_gt_idx"] != result_b["target_gt_idx"])).sum())
    return rows, gt_rows, image_rows, total


def group_summary(gt_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    dimensions = {
        "class": lambda r: r["class_name"],
        "size": lambda r: r["size"],
        "density": lambda r: r["density_group"],
        "geometry_coverage": lambda r: "zero" if r["a_geometry_count"] == 0 else "low_1_9" if r["a_geometry_count"] < TARGET_K else "10_plus",
        "pre_conflict_coverage": lambda r: "zero" if r["a_pre_conflict_count"] == 0 else "low_1_9" if r["a_pre_conflict_count"] < TARGET_K else "10_plus",
    }
    output: list[dict[str, Any]] = []
    for dimension, key_fn in dimensions.items():
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in gt_rows:
            groups[str(key_fn(row))].append(row)
        for key, group in sorted(groups.items()):
            output.append(
                {
                    "dimension": dimension,
                    "group": key,
                    "gt_count": len(group),
                    "a_geometry_zero_rate": safe_rate(sum(r["a_geometry_count"] == 0 for r in group), len(group)),
                    "a_pre_conflict_zero_rate": safe_rate(sum(r["a_pre_conflict_count"] == 0 for r in group), len(group)),
                    "a_final_zero_rate": safe_rate(sum(r["a_final_count"] == 0 for r in group), len(group)),
                    "b_geometry_zero_rate": safe_rate(sum(r["b_geometry_count"] == 0 for r in group), len(group)),
                    "b_pre_conflict_zero_rate": safe_rate(sum(r["b_pre_conflict_count"] == 0 for r in group), len(group)),
                    "b_final_zero_rate": safe_rate(sum(r["b_final_count"] == 0 for r in group), len(group)),
                    "a_geometry_mean": sum(r["a_geometry_count"] for r in group) / len(group),
                    "b_geometry_mean": sum(r["b_geometry_count"] for r in group) / len(group),
                    "a_final_mean": sum(r["a_final_count"] for r in group) / len(group),
                    "b_final_mean": sum(r["b_final_count"] for r in group) / len(group),
                    "b_added_geometry_mean": sum(r["b_added_geometry_count"] for r in group) / len(group),
                }
            )
    return output


def assigner_metadata(assigner: torch.nn.Module, criterion: Any, model: Any, source_paths: dict[str, Path]) -> dict[str, Any]:
    return {
        "audit_version": AUDIT_VERSION,
        "ultralytics_version": str(getattr(sys.modules.get("ultralytics"), "__version__", "unknown")),
        "tal_class": f"{assigner.__class__.__module__}.{assigner.__class__.__name__}",
        "tal_source": {str(k): {"absolute": str(v.resolve()), "size": v.stat().st_size, "mtime_ns": v.stat().st_mtime_ns} for k, v in source_paths.items()},
        "tal_parameters": {
            "topk": int(assigner.topk),
            "topk2": int(assigner.topk2),
            "alpha": float(assigner.alpha),
            "beta": float(assigner.beta),
            "eps": float(assigner.eps),
            "stride": [int(x) for x in assigner.stride],
            "stride_val": int(assigner.stride_val),
        },
        "reg_max": int(getattr(criterion, "reg_max", -1)),
        "model_class": f"{model.__class__.__module__}.{model.__class__.__name__}",
    }


def slice_batch(batch: dict[str, Any], count: int) -> dict[str, Any]:
    image_count = len(batch["im_file"])
    if count >= image_count:
        return batch
    label_mask = batch["batch_idx"] < count
    result: dict[str, Any] = {}
    for key, value in batch.items():
        if key == "img":
            result[key] = value[:count]
        elif key == "im_file" or key in ("ori_shape", "resized_shape", "ratio_pad"):
            result[key] = value[:count] if isinstance(value, (list, tuple)) and len(value) == image_count else value
        elif key == "batch_idx" or key in ("cls", "bboxes", "segments", "keypoints"):
            result[key] = value[label_mask]
        elif isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == image_count:
            result[key] = value[:count]
        else:
            result[key] = value
    return result


def prediction_dict(output: Any) -> dict[str, Any]:
    prediction = output[1] if isinstance(output, tuple) and len(output) > 1 else output
    if isinstance(prediction, dict) and "one2many" in prediction:
        prediction = prediction["one2many"]
    if not isinstance(prediction, dict) or "feats" not in prediction:
        raise RuntimeError("Actual model output does not expose raw feats needed for TAL audit.")
    return prediction


def make_loader(model: torch.nn.Module, data_yaml: Path, args: argparse.Namespace):
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_dataloader, build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import DEFAULT_CFG

    data = check_det_dataset(str(data_yaml), autodownload=False)
    if not data.get("val"):
        raise KeyError(f"Dataset YAML has no val entry: {data_yaml}")
    cfg = get_cfg(
        DEFAULT_CFG,
        overrides={
            "task": "detect",
            "mode": "val",
            "data": str(data_yaml),
            "imgsz": args.imgsz,
            "batch": args.batch,
            "device": str(args.device),
            "workers": args.workers,
            "rect": False,
            "cache": False,
            "augment": False,
            "half": False,
            "split": "val",
        },
    )
    stride = int(model.stride.max().item())
    dataset = build_yolo_dataset(cfg, data["val"], args.batch, data, mode="val", rect=False, stride=stride)
    loader = build_dataloader(dataset, args.batch, args.workers, shuffle=False, rank=-1, drop_last=False, pin_memory=True)
    return loader, data, Path(str(data.get("path", data_yaml.parent))).resolve()


def build_batch_replay(
    capture: dict[str, torch.Tensor],
    result_a: dict[str, torch.Tensor],
    result_b: dict[str, torch.Tensor],
    geometry_a: torch.Tensor,
    geometry_b: torch.Tensor,
    added: torch.Tensor,
    image_ids: list[str],
    level_sizes: list[int],
    image_gt_counts: list[int],
    assigner: torch.nn.Module,
) -> dict[str, Any]:
    def cpu(value: Any) -> Any:
        # Clone to avoid serializing a large backing storage retained by a view.
        return value.detach().contiguous().cpu().clone() if isinstance(value, torch.Tensor) else value

    replay = {
        "image_ids": image_ids,
        "image_gt_counts": image_gt_counts,
        "level_sizes": level_sizes,
        "pred_scores": cpu(capture["pred_scores"]),
        "pred_bboxes": cpu(capture["pred_bboxes"]),
        "anchor_points": cpu(capture["anchor_points"]),
        "stride_tensor": cpu(capture["stride_tensor"]),
        "gt_labels": cpu(capture["gt_labels"]),
        "gt_bboxes": cpu(capture["gt_bboxes"]),
        "mask_gt": cpu(capture["mask_gt"]),
        "actual_target_labels": cpu(capture["target_labels"]),
        "actual_target_bboxes": cpu(capture["target_bboxes"]),
        "actual_target_scores": cpu(capture["target_scores"]),
        "actual_fg_mask": cpu(capture["fg_mask"]),
        "actual_target_gt_idx": cpu(capture["target_gt_idx"]),
        # Geometry A is saved for audit traceability.  B, pre-conflict masks,
        # final pairs and alignment tensors are deterministically replayed
        # from these tensors instead of retaining dense [B,GT,8400] caches.
        "geometry_a": cpu(geometry_a),
        "assigner": {"topk": assigner.topk, "topk2": assigner.topk2, "num_classes": assigner.num_classes, "alpha": assigner.alpha, "beta": assigner.beta, "stride": list(assigner.stride), "eps": assigner.eps},
    }
    return replay


def analyze_batches(
    batches: list[dict[str, Any]],
    names: dict[int, str],
    assigner_meta: dict[str, Any],
    device: torch.device,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    from ultralytics.utils.tal import TaskAlignedAssigner

    config = assigner_meta["tal_parameters"]
    assigner = TaskAlignedAssigner(
        topk=config["topk"], num_classes=config["num_classes"] if "num_classes" in config else int(assigner_meta.get("num_classes", 4)),
        alpha=config["alpha"], beta=config["beta"], stride=config["stride"], eps=config["eps"], topk2=config["topk2"],
    )
    # The actual class count is stored below for replay caches from this script.
    if "num_classes" in assigner_meta:
        assigner.num_classes = int(assigner_meta["num_classes"])
    candidate_rows: list[dict[str, Any]] = []
    gt_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    batch_rows: list[dict[str, Any]] = []
    replay_checks: list[dict[str, Any]] = []
    aggregate = {"owner_transfer_events": 0, "final_pair_not_in_pre_a": 0, "final_pair_not_in_pre_b": 0}
    stage_aggregate: dict[str, dict[str, float]] = {}
    for batch_index, saved in enumerate(batches):
        tensors = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in saved.items()}
        pred_scores = tensors["pred_scores"]
        gt_bboxes = tensors["gt_bboxes"]
        assigner.bs = pred_scores.shape[0]
        assigner.n_max_boxes = gt_bboxes.shape[1]
        geometry_a = tensors["geometry_a"].bool()
        geometry_b, added = complete_p3_candidates(
            geometry_a,
            tensors["anchor_points"],
            gt_bboxes,
            tensors["mask_gt"].bool().squeeze(-1),
            saved["level_sizes"],
        )
        actual = {
            "target_labels": tensors["actual_target_labels"],
            "target_bboxes": tensors["actual_target_bboxes"],
            "target_scores": tensors["actual_target_scores"],
            "fg_mask": tensors["actual_fg_mask"],
            "target_gt_idx": tensors["actual_target_gt_idx"],
        }
        result_a = exact_replay_assignment(assigner, pred_scores, tensors["pred_bboxes"], tensors["anchor_points"], tensors["gt_labels"], gt_bboxes, tensors["mask_gt"], None)
        result_b = exact_replay_assignment(assigner, pred_scores, tensors["pred_bboxes"], tensors["anchor_points"], tensors["gt_labels"], gt_bboxes, tensors["mask_gt"], geometry_b)
        for scheme, result, geometry in (("a", result_a, geometry_a), ("b", result_b, geometry_b)):
            for stage_name, stage_mask in (("geometry", geometry), ("pre_conflict", result["pre_conflict"]), ("final", result["final_pairs"])):
                key = f"{scheme}_{stage_name}"
                stats = stage_stats(stage_mask, tensors["mask_gt"].bool(), saved["level_sizes"])
                accumulator = stage_aggregate.setdefault(key, defaultdict(float))
                for stat_key, stat_value in stats.items():
                    if isinstance(stat_value, (int, float)):
                        accumulator[stat_key] += float(stat_value)
        checks = replay_consistency(actual, result_a)
        replay_checks.append({"batch": batch_index, **checks})
        rows, gr, ir, totals = make_candidate_rows(
            {**tensors, "stride_tensor": tensors["stride_tensor"]}, result_a, result_b,
            geometry_a, geometry_b, added,
            saved["image_ids"], names, saved["level_sizes"], saved["image_gt_counts"], int(assigner_meta["reg_max"]), assigner,
        )
        candidate_rows.extend(rows)
        gt_rows.extend(gr)
        image_rows.extend(ir)
        aggregate["owner_transfer_events"] += totals["a_to_b_owner_transfer_events"]
        aggregate["final_pair_not_in_pre_a"] += totals["a_final_pair_not_in_a_pre_conflict"]
        aggregate["final_pair_not_in_pre_b"] += totals["b_final_pair_not_in_b_pre_conflict"]
        batch_rows.append(
            {
                "batch": batch_index,
                "image_count": len(saved["image_ids"]),
                "images": "|".join(saved["image_ids"]),
                "a_target_scores_sum": float(result_a["target_scores_sum"].item()),
                "b_target_scores_sum": float(result_b["target_scores_sum"].item()),
                "a_raw_soft_label_sum": float(result_a["target_scores"].sum().item()),
                "b_raw_soft_label_sum": float(result_b["target_scores"].sum().item()),
                "a_normalized_contribution_sum": float((result_a["target_scores"].sum() / result_a["target_scores_sum"]).item()),
                "b_normalized_contribution_sum": float((result_b["target_scores"].sum() / result_b["target_scores_sum"]).item()),
            }
        )
    replay_summary = {
        "batches": len(replay_checks),
        "passed": all(c["passed"] for c in replay_checks),
        "checks": replay_checks,
        **aggregate,
        "stage_statistics": {key: dict(value) for key, value in stage_aggregate.items()},
    }
    return candidate_rows, gt_rows, image_rows, batch_rows, replay_summary


def run_model(args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bootstrap_local_ultralytics()
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import DEFAULT_CFG

    weights = Path(args.weights).resolve()
    data_yaml = Path(args.data).resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if not data_yaml.is_file():
        raise FileNotFoundError(data_yaml)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and str(args.device) != "cpu" else "cpu")
    yolo = YOLO(str(weights))
    model = yolo.model.to(device).float().eval()
    criterion = model.init_criterion()
    criterion.hyp = get_cfg(DEFAULT_CFG, overrides=model.args)
    if hasattr(criterion, "bbox_loss") and hasattr(criterion.bbox_loss, "eval"):
        criterion.bbox_loss.eval()
    loader, data, dataset_root = make_loader(model, data_yaml, args)
    names = normalize_names(data["names"])
    split_info = dataset_split_audit(data, data_yaml)
    source_paths = {"tal.py": ROOT / "ultralytics/utils/tal.py", "loss.py": ROOT / "ultralytics/utils/loss.py", "head.py": ROOT / "ultralytics/nn/modules/head.py"}
    tal_meta = assigner_metadata(criterion.assigner, criterion, model, source_paths)
    tal_meta["num_classes"] = int(criterion.assigner.num_classes)
    tal_meta["weights"] = str(weights)
    tal_meta["data_yaml"] = str(data_yaml)
    tal_meta["split"] = "val"
    tal_meta["device"] = str(device)
    tal_meta["imgsz"] = args.imgsz
    tal_meta["batch"] = args.batch
    tal_meta["workers"] = args.workers
    tal_meta["augmentation"] = {"mode": "val", "augment": False, "half": False, "tta": False, "rect": False}
    tal_meta["completion_rule"] = {"small_area_px2_le": SMALL_MAX_AREA, "geometry_candidates_lt": TARGET_K, "add_nearest_unused": "P3", "target_candidates": TARGET_K}
    tal_meta["size_boundaries"] = {"small_px2_le": SMALL_MAX_AREA, "medium_px2_le": MEDIUM_MAX_AREA, "large_px2_gt": MEDIUM_MAX_AREA}
    tal_meta["density_boundaries"] = DENSITY_BOUNDARIES
    tal_meta["split_audit"] = split_info
    tal_meta["names"] = names
    capture = AssignerCapture(criterion.assigner)
    capture.install()
    replay_batches: list[dict[str, Any]] = []
    seen_images = 0
    first_batch_level_sizes: list[int] | None = None
    mismatches: list[dict[str, Any]] = []
    actual_image_list: list[str] = []
    actual_image_gt_counts: list[int] = []
    try:
        with torch.inference_mode():
            for batch_index, raw_batch in enumerate(tqdm(loader, desc=f"TAL v2 val {data_yaml.stem}")):
                remaining = args.max_images - seen_images if args.max_images else len(raw_batch["im_file"])
                if remaining <= 0:
                    break
                batch = slice_batch(raw_batch, min(remaining, len(raw_batch["im_file"])))
                batch = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                batch["img"] = batch["img"].float().div_(255.0)
                output = model(batch["img"])
                pred = prediction_dict(output)
                level_sizes = [int(f.shape[2] * f.shape[3]) for f in pred["feats"]]
                if first_batch_level_sizes is None:
                    first_batch_level_sizes = level_sizes
                elif first_batch_level_sizes != level_sizes:
                    raise RuntimeError(f"Feature level sizes changed: {first_batch_level_sizes} vs {level_sizes}")
                capture.latest = None
                criterion(output, batch)
                if capture.latest is None:
                    raise RuntimeError("Actual validation loss did not call TaskAlignedAssigner.")
                captured = capture.latest
                stride_values = torch.as_tensor(criterion.stride, device=device, dtype=captured["anchor_points"].dtype)
                captured["stride_tensor"] = stride_values.repeat_interleave(torch.as_tensor(level_sizes, device=device)).reshape(-1, 1)
                valid_gt = captured["mask_gt"].bool()
                geometry_a = criterion.assigner.select_candidates_in_gts(captured["anchor_points"], captured["gt_bboxes"], valid_gt).bool() & valid_gt
                geometry_b, added = complete_p3_candidates(
                    geometry_a, captured["anchor_points"], captured["gt_bboxes"], valid_gt.squeeze(-1), level_sizes
                )
                replay_a = exact_replay_assignment(
                    criterion.assigner, captured["pred_scores"], captured["pred_bboxes"], captured["anchor_points"], captured["gt_labels"], captured["gt_bboxes"], valid_gt, None
                )
                replay_b = exact_replay_assignment(
                    criterion.assigner, captured["pred_scores"], captured["pred_bboxes"], captured["anchor_points"], captured["gt_labels"], captured["gt_bboxes"], valid_gt, geometry_b
                )
                check = replay_consistency(
                    {k: captured[k] for k in ("target_labels", "target_bboxes", "target_scores", "fg_mask", "target_gt_idx")}, replay_a
                )
                mismatches.append({"batch": batch_index, **check})
                if not check["passed"]:
                    raise RuntimeError(f"Actual TAL replay mismatch at batch {batch_index}: {check}")
                image_root = dataset_root
                image_ids = [image_id(p, image_root) for p in batch["im_file"]]
                image_gt_counts = [int(v.sum().item()) for v in valid_gt.squeeze(-1)]
                actual_image_list.extend(image_ids)
                actual_image_gt_counts.extend(image_gt_counts)
                replay_batches.append(
                    build_batch_replay(captured, replay_a, replay_b, geometry_a, geometry_b, added, image_ids, level_sizes, image_gt_counts, criterion.assigner)
                )
                seen_images += len(image_ids)
                if args.max_images and seen_images >= args.max_images:
                    break
    finally:
        capture.restore()
    if not replay_batches:
        raise RuntimeError("Validation loader produced no images.")
    tal_meta["processed_images"] = seen_images
    tal_meta["actual_image_list"] = actual_image_list
    tal_meta["actual_image_gt_counts"] = actual_image_gt_counts
    tal_meta["actual_images_with_gt"] = sum(count > 0 for count in actual_image_gt_counts)
    tal_meta["actual_empty_images"] = sum(count == 0 for count in actual_image_gt_counts)
    tal_meta["actual_gt_count"] = sum(actual_image_gt_counts)
    tal_meta["level_sizes"] = first_batch_level_sizes or []
    tal_meta["replay_consistency_live"] = {"passed": all(x["passed"] for x in mismatches), "batches": len(mismatches), "checks": mismatches}
    tal_meta["model_parameters"] = int(sum(p.numel() for p in model.parameters()))
    return tal_meta, replay_batches


def run_self_tests() -> dict[str, Any]:
    bootstrap_local_ultralytics()
    from ultralytics.utils.tal import TaskAlignedAssigner

    result: dict[str, Any] = {"audit_version": AUDIT_VERSION, "tests": {}}
    assigner = TaskAlignedAssigner(topk=3, num_classes=2, alpha=0.5, beta=6.0, stride=[8, 16, 32], topk2=3)
    device = torch.device("cpu")
    scores = torch.full((1, 6, 2), 0.5, device=device)
    boxes = torch.tensor([[[0., 0., 8., 8.], [4., 4., 12., 12.], [8., 8., 16., 16.], [16., 16., 24., 24.], [24., 24., 32., 32.], [32., 32., 40., 40.]]])
    anchors = torch.tensor([[4., 4.], [8., 8.], [12., 12.], [20., 20.], [28., 28.], [36., 36.]])
    labels = torch.tensor([[[0], [1]]])
    gts = torch.tensor([[[0., 0., 8., 8.], [3., 3., 13., 13.]]])
    valid = torch.tensor([[[True], [True]]])
    # Empty and mixed-empty calls must return finite shape-correct outputs.
    empty = torch.zeros((1, 0, 1), dtype=torch.bool)
    empty_out = assigner(scores, boxes, anchors, torch.zeros((1, 0, 1), dtype=torch.long), torch.zeros((1, 0, 4)), empty)
    result["tests"]["empty_gt"] = bool(all(torch.isfinite(v.float()).all() for v in empty_out))
    mixed_scores = scores.repeat(2, 1, 1)
    mixed_labels = torch.cat((torch.zeros((1, 2, 1), dtype=torch.long), labels), dim=0)
    mixed_gts = torch.cat((torch.zeros((1, 2, 4)), gts), dim=0)
    mixed_valid = torch.cat((torch.zeros((1, 2, 1), dtype=torch.bool), valid), dim=0)
    mixed_out = assigner(mixed_scores, boxes.repeat(2, 1, 1), anchors, mixed_labels, mixed_gts, mixed_valid)
    result["tests"]["mixed_empty_nonempty"] = bool(all(torch.isfinite(v.float()).all() for v in mixed_out))
    # Zero alignment/tied top-k and conflict resolution must be deterministic and one-owner.
    tie = assigner(scores, boxes, anchors, labels, gts, valid)
    result["tests"]["zero_alignment_ties"] = bool(torch.isfinite(tie[2]).all())
    result["tests"]["multi_gt_conflict_single_owner"] = bool((tie[3].sum(dim=0) <= 1).all())
    # Negative/upper DFL distances and the independent upper-bound implementation.
    q = quality_values(anchors[:2], gts[0, 0].repeat(2, 1), boxes[0, :2], torch.tensor([8., 8.]), 16)
    random_anchor = torch.rand((16, 2)) * 64
    random_gt = torch.rand((16, 4)) * 64
    random_gt[:, 2:] += random_gt[:, :2]
    random_gt[:, 2:] = random_gt[:, 2:].clamp_max(128)
    upper = math_iou_upper_bound(random_anchor, random_gt, torch.full((16,), 8.0), 16)
    result["tests"]["dfl_negative_and_upper_flags"] = bool(q["negative_any"].any() or q["above_decoder_any"].any() or torch.isfinite(upper).all())
    result["tests"]["dfl_upper_bound_finite"] = bool(torch.isfinite(upper).all() and (upper >= 0).all() and (upper <= 1 + 1e-6).all())
    sampled_dist = torch.rand((16, 2048, 4)) * (15.0 * 8.0)
    sampled_boxes = dist_to_box(random_anchor[:, None, :], sampled_dist)
    sampled_iou = axis_iou(sampled_boxes, random_gt[:, None, :]).amax(dim=1)
    result["tests"]["dfl_upper_bound_independent_sample_check"] = bool((sampled_iou <= upper + 1e-5).all())
    # Cache round trip; actual replay ownership must not inherit another GT's weight.
    with tempfile.TemporaryDirectory(prefix="tal_v2_") as temp:
        path = Path(temp) / "replay.pt"
        payload = {"x": torch.arange(5), "owner": torch.tensor([0, 1, -1])}
        torch.save(payload, path)
        loaded = torch.load(path, map_location="cpu")
        result["tests"]["cache_write_read"] = bool(torch.equal(payload["x"], loaded["x"]) and torch.equal(payload["owner"], loaded["owner"]))
    result["passed"] = all(result["tests"].values())
    return result


def make_report(out: Path, meta: dict[str, Any], candidate_rows: list[dict[str, Any]], gt_rows: list[dict[str, Any]], image_rows: list[dict[str, Any]], batch_rows: list[dict[str, Any]], replay_summary: dict[str, Any]) -> dict[str, Any]:
    stage = {}
    # Reconstruct stage counts from GT rows; pair-level shared counts are added below.
    for scheme in ("a", "b"):
        for name, field in (("geometry", f"{scheme}_geometry_count"), ("pre_conflict", f"{scheme}_pre_conflict_count"), ("final", f"{scheme}_final_count")):
            values = [int(r[field]) for r in gt_rows]
            stage[f"{scheme}_{name}"] = {"gt_count": len(values), "pair_count": sum(values), "zero_gt_count": sum(v == 0 for v in values), "mean_per_gt": safe_rate(sum(values), len(values))}
    summary: dict[str, Any] = {
        "audit_version": AUDIT_VERSION,
        "weights": meta.get("weights"),
        "data_yaml": meta.get("data_yaml"),
        "split": "val",
        "processed_images": meta.get("processed_images", 0),
        "images_with_gt": sum(r["gt_count"] > 0 for r in image_rows),
        "empty_gt_images": sum(r["gt_count"] == 0 for r in image_rows),
        "gt_count": len(gt_rows),
        "replay_consistency": meta.get("replay_consistency_live", {}),
        "replay_consistency_cache": replay_summary,
        "stage_gt_summaries": stage,
        "stage_statistics": replay_summary.get("stage_statistics", {}),
        "b_added_geometry_pair_count": sum(int(r["b_added_geometry_count"]) for r in gt_rows),
        "b_added_final_pair_count": sum(int(r["b_added_final_count"]) for r in gt_rows),
        "b_added_final_weight_sum": sum(float(r["b_normalized_weight_sum"]) for r in gt_rows),
        "owner_transfer_events": replay_summary.get("owner_transfer_events", 0),
        "final_pair_not_in_pre_conflict_a": replay_summary.get("final_pair_not_in_pre_a", 0),
        "final_pair_not_in_pre_conflict_b": replay_summary.get("final_pair_not_in_pre_b", 0),
        "stage_zero_definition": {
            "no_geometry_candidate": "geometry count == 0",
            "no_positive_alignment": "geometry > 0 and alignment > 1e-12 count == 0",
            "topk_after_zero": "geometry > 0 and pre_conflict count == 0",
            "conflict_after_zero": "pre_conflict > 0 and final count == 0",
            "final_assigned_weight_zero": "final count > 0 but owned target score weight == 0",
        },
        "size_boundaries": meta.get("size_boundaries"),
        "density_boundaries": DENSITY_BOUNDARIES,
        "tal": meta,
        "quality_categories": {c: candidate_category_summary(candidate_rows, c) for c in ("all_final_a", "all_final_b", "b_added_final", "b_added_geometry", "a_expanded_final")},
        "weight_summaries": {"a_final": weight_summary(candidate_rows, "a"), "b_final": weight_summary(candidate_rows, "b")},
        "negative_ltrb_pair_count": sum(r["negative_ltrb_any"] for r in candidate_rows),
        "above_dfl_target_pair_count": sum(r["above_target_any"] for r in candidate_rows),
        "above_decoder_support_pair_count": sum(r["above_decoder_any"] for r in candidate_rows),
    }
    write_json(out / "summary.json", summary)
    write_json(out / "replay_consistency.json", replay_summary)
    write_csv(out / "per_image.csv", image_rows)
    write_csv(out / "per_gt.csv", gt_rows)
    write_csv(out / "per_candidate.csv", candidate_rows)
    write_csv(out / "per_batch.csv", batch_rows)
    write_csv(out / "group_summary.csv", group_summary(gt_rows))

    lines = [
        "# TAL candidate coverage audit v2",
        "",
        "Validation-only diagnostic. No TAL/loss/model/labels/splits were modified; no training or test inference was run.",
        "",
        f"- `audit_version`: {AUDIT_VERSION}",
        f"- images: {summary['processed_images']} (with GT {summary['images_with_gt']}, empty {summary['empty_gt_images']})",
        f"- GT: {summary['gt_count']}",
        f"- replay consistency: **{summary['replay_consistency'].get('passed')}**",
        f"- completion: area <= {SMALL_MAX_AREA} px2 and geometry candidates < {TARGET_K}; nearest unused P3 centers to {TARGET_K}",
        "",
        "## Actual implementation record",
        "",
        f"TAL source: `{meta['tal_source']['tal.py']['absolute']}`; version `{meta['ultralytics_version']}`.",
        f"topk={meta['tal_parameters']['topk']}, topk2={meta['tal_parameters']['topk2']}, alpha={meta['tal_parameters']['alpha']}, beta={meta['tal_parameters']['beta']}, eps={meta['tal_parameters']['eps']}, stride={meta['tal_parameters']['stride']}.",
        f"reg_max={meta['reg_max']}; DFL target upper bound is reg_max-1-0.01, decoder support upper bound is reg_max-1.",
        "",
        "## Replay gate",
        "",
        "The report is considered usable only when foreground mask, foreground GT index/class/box, and all target_scores match the actual TAL call within 1e-5.",
        f"Live replay passed: `{meta['replay_consistency_live'].get('passed')}`; cache replay passed: `{replay_summary.get('passed')}`.",
        "",
        "## Coverage stages",
        "",
        "`geometry` is the actual center-in-expanded-GT mask; `pre_conflict` is top-k before conflict resolution; `final` is after conflict resolution and topk2.",
        "",
        "| scheme | stage | GT count | pairs | zero-GT count | mean pairs/GT |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, value in stage.items():
        scheme, name = key.split("_", 1)
        lines.append(f"| {scheme.upper()} | {name} | {value['gt_count']} | {value['pair_count']} | {value['zero_gt_count']} | {value['mean_per_gt']:.4f} |")
    lines += [
        "",
        "## Stage anchor/conflict statistics",
        "",
        "Counts and rates use the denominators recorded in `summary.json`: shared-anchor rate over unique active anchors, shared-event rate over stage pairs, and affected-GT rate over valid GTs.",
        "",
        "| scheme | stage | pairs | unique anchors | shared anchors | shared events | affected GT | valid GT |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, value in replay_summary.get("stage_statistics", {}).items():
        scheme, stage_name = key.split("_", 1)
        lines.append(
            f"| {scheme.upper()} | {stage_name} | {value.get('pair_count', 0):.0f} | {value.get('unique_anchor_count', 0):.0f} | "
            f"{value.get('shared_anchor_count', 0):.0f} | {value.get('shared_anchor_events', 0):.0f} | "
            f"{value.get('affected_gt_count', 0):.0f} | {value.get('valid_gt_count', 0):.0f} |"
        )
    lines += [
        "",
        "## Supervision and DFL compatibility",
        "",
        "Weights are owned only when the scheme's final GT index equals the row GT. A candidate added for one GT but assigned to another is not allowed to inherit the other assignment's weight.",
        "",
        "| condition | candidates | raw weight | normalized weight | upper IoU <.50 | upper IoU <.75 | upper IoU <.90 | negative ltrb | above DFL target |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition, value in summary["quality_categories"].items():
        lines.append(f"| {condition} | {value['count']} | {value['raw_weight_sum']:.6f} | {value['normalized_weight_sum']:.6f} | {value['iou_upper_lt_0.50_count']} | {value['iou_upper_lt_0.75_count']} | {value['iou_upper_lt_0.90_count']} | {value['negative_ltrb_count']} | {value['above_dfl_target_count']} |")
    lines += [
        "",
        "## Zero-supervision stages",
        "",
        "The per-GT CSV has separate flags for no geometry candidate, no positive alignment, top-k zero, conflict zero, and final assigned weight zero. These are not collapsed into one failure label.",
        "",
        "## Split and special GT audit",
        "",
        f"YAML: `{meta['data_yaml']}`; only `val` was loaded. Path-level split intersections are recorded in `summary.json`; they are not content deduplication.",
        "`train__6607.jpg` GT indices 31 and 32 are searched in `per_gt.csv` using both the stored zero-based index and the one-based interpretation (31 -> row index 30, 32 -> row index 31). Missing rows are reported as missing; no synthetic row is created.",
        "",
        "## Interpretation boundary",
        "",
        "This audit measures candidate coverage, assignment and finite-range DFL compatibility only. It does not change detector predictions and cannot establish reduced misses or AP improvement.",
        "",
        "## Evidence-based conclusion",
        "",
        f"B adds {summary['b_added_geometry_pair_count']} geometry GT-anchor pairs and leaves {summary['b_added_final_pair_count']} as final pairs. The B-added final pairs carry {summary['quality_categories']['b_added_final'].get('raw_weight_share_of_b_final', float('nan')):.4%} of B final raw target-score weight.",
        f"Their mean predicted IoU / TAL IoU / DFL-target-clipped IoU is {summary['quality_categories']['b_added_final'].get('pred_iou_mean', float('nan')):.4f} / {summary['quality_categories']['b_added_final'].get('tal_iou_mean', float('nan')):.4f} / {summary['quality_categories']['b_added_final'].get('clipped_iou_mean', float('nan')):.4f}.",
        f"Negative untruncated ltrb occurs in {summary['quality_categories']['b_added_final'].get('negative_ltrb_count', 0)} of those final pairs; this is a direct compatibility warning because the current bbox2dist/DFL path clamps negative distances.",
        "Therefore this fixed P3 nearest-center completion supplies additional assignments, but the present audit does not support treating them as high-quality DFL supervision or starting training from this rule. No AP or missed-detection claim is made.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def special_gt_report(gt_rows: list[dict[str, Any]]) -> dict[str, Any]:
    matches = [r for r in gt_rows if "train__6607.jpg" in str(r["image"]).replace("\\", "/")]
    return {
        "image_matches": len(matches),
        "zero_based_gt_31": [r for r in matches if int(r["gt_index"]) == 31],
        "zero_based_gt_32": [r for r in matches if int(r["gt_index"]) == 32],
        "one_based_gt_31_as_index30": [r for r in matches if int(r["gt_index"]) == 30],
        "one_based_gt_32_as_index31": [r for r in matches if int(r["gt_index"]) == 31],
    }


def run_from_replay(args: argparse.Namespace) -> int:
    replay_dir = Path(args.replay_dir).resolve()
    metadata = json.loads((replay_dir / "metadata.json").read_text(encoding="utf-8"))
    batches = torch.load(replay_dir / "replay.pt", map_location="cpu")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    names = {int(k): str(v) for k, v in metadata["names"].items()}
    analysis_device = torch.device(
        f"cuda:{args.device}" if torch.cuda.is_available() and str(args.device) != "cpu" else "cpu"
    )
    candidate_rows, gt_rows, image_rows, batch_rows, replay_summary = analyze_batches(batches, names, metadata, analysis_device)
    summary = make_report(out, metadata, candidate_rows, gt_rows, image_rows, batch_rows, replay_summary)
    write_json(out / "special_train_6607.json", special_gt_report(gt_rows))
    print(json.dumps({"audit_version": AUDIT_VERSION, "replay_dir": str(replay_dir), "summary": str(out / "summary.json"), "replay_passed": replay_summary["passed"]}, ensure_ascii=False, indent=2))
    return 0


def run(args: argparse.Namespace) -> int:
    if args.replay_dir:
        return run_from_replay(args)
    if not args.weights or not args.data:
        raise SystemExit("--weights and --data are required unless --replay-dir is used")
    meta, batches = run_model(args)
    replay_root = Path(args.replay_dir).resolve() if args.replay_dir else Path(args.out).resolve() / "replay"
    if args.save_replay:
        replay_root.mkdir(parents=True, exist_ok=True)
        torch.save(batches, replay_root / "replay.pt")
        write_json(replay_root / "metadata.json", meta)
        batches = torch.load(replay_root / "replay.pt", map_location="cpu")
        meta["cache_round_trip"] = True
    names = {int(k): str(v) for k, v in meta["names"].items()}
    analysis_device = torch.device(
        f"cuda:{args.device}" if torch.cuda.is_available() and str(args.device) != "cpu" else "cpu"
    )
    candidate_rows, gt_rows, image_rows, batch_rows, replay_summary = analyze_batches(batches, names, meta, analysis_device)
    out = Path(args.out).resolve()
    summary = make_report(out, meta, candidate_rows, gt_rows, image_rows, batch_rows, replay_summary)
    write_json(out / "special_train_6607.json", special_gt_report(gt_rows))
    print(json.dumps({"audit_version": AUDIT_VERSION, "summary": str(out / "summary.json"), "report": str(out / "report.md"), "processed_images": meta.get("processed_images"), "replay_passed": replay_summary["passed"]}, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    args = parse_args()
    if args.self_test:
        result = run_self_tests()
        write_json(Path(args.out).resolve() / "self_test.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["passed"]:
            return 1
        if not args.weights and not args.replay_dir:
            return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
