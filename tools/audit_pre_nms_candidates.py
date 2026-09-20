#!/usr/bin/env python3
"""Audit pre-NMS candidates for the fixed DUO and URPC2021 UDDCA+SRCF models.

The script is evaluation-only. It captures the decoded [xywh, class-score]
tensor before NMS, reproduces the project's class-aware NMS trace, and checks
whether high-IoU same-class candidates are removed by higher-score, lower-IoU
boxes. It does not modify models, checkpoints, labels, or splits.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLASS_NAMES = ["holothurian", "echinus", "scallop", "starfish"]
STATUS_CODES = {
    "nms_kept": 0,
    "nms_suppressed": 1,
    "max_det_truncated": 2,
    "max_nms_truncated": 3,
}
STATUS_NAMES = {value: key for key, value in STATUS_CODES.items()}
SIZE_NAMES = ["small", "medium", "large"]
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit NMS-before candidates for DUO and URPC2021.")
    parser.add_argument("--device", default="1", help="CUDA device, for example 0, 1, or cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.70)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--out", default=str(ROOT / "runs/diagnostics/pre_nms_candidate_audit"))
    return parser.parse_args()


def jobs() -> list[dict[str, Any]]:
    return [
        {
            "dataset": "DUO",
            "data_yaml": ROOT / "duo.yaml",
            "weight": ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-109/weights/best.pt",
            "reference_args": ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-109/args.yaml",
        },
        {
            "dataset": "URPC2021",
            "data_yaml": ROOT / "urpc2021_nonempty_balanced_811.yaml",
            "weight": ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-150/weights/best.pt",
            "reference_args": ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-150/args.yaml",
        },
    ]


def iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if boxes.size == 0:
        return np.empty((0,), dtype=np.float32)
    lt = np.maximum(box[:2], boxes[:, :2])
    rb = np.minimum(box[2:], boxes[:, 2:])
    wh = np.maximum(rb - lt, 0.0)
    inter = wh[:, 0] * wh[:, 1]
    area_a = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    area_b = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return inter / np.maximum(area_a + area_b - inter, 1e-12)


def pairwise_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.maximum(rb - lt, 0.0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.maximum(boxes_a[:, 2] - boxes_a[:, 0], 0.0) * np.maximum(boxes_a[:, 3] - boxes_a[:, 1], 0.0)
    area_b = np.maximum(boxes_b[:, 2] - boxes_b[:, 0], 0.0) * np.maximum(boxes_b[:, 3] - boxes_b[:, 1], 0.0)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def size_group(area: float) -> str:
    if area < 32.0**2:
        return "small"
    if area < 96.0**2:
        return "medium"
    return "large"


def trace_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    iou_threshold: float,
    max_det: int,
    max_nms: int = 30000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Trace the same class-aware greedy NMS used by the project.

    Returns status, suppressor candidate index, candidate-to-suppressor IoU,
    the candidates selected before max_det, and the final candidates.
    """
    count = len(scores)
    status = np.full(count, STATUS_CODES["nms_suppressed"], dtype=np.int8)
    suppressor = np.full(count, -1, dtype=np.int32)
    suppress_iou = np.zeros(count, dtype=np.float32)
    if count == 0:
        empty = np.empty((0,), dtype=np.int32)
        return status, suppressor, suppress_iou, empty, empty

    score_order = np.argsort(-scores, kind="mergesort")
    pool = score_order[:max_nms]
    if len(score_order) > max_nms:
        status[score_order[max_nms:]] = STATUS_CODES["max_nms_truncated"]

    order = pool.copy()
    selected: list[int] = []
    while len(order):
        current = int(order[0])
        selected.append(current)
        if len(order) == 1:
            break
        rest = order[1:]
        ious = iou_one_to_many(boxes[current], boxes[rest])
        same_class = classes[rest] == classes[current]
        remove = same_class & (ious > iou_threshold)
        for removed, overlap in zip(rest[remove], ious[remove]):
            suppressor[int(removed)] = current
            suppress_iou[int(removed)] = float(overlap)
        order = rest[~remove]

    selected_array = np.asarray(selected, dtype=np.int32)
    final = selected_array[:max_det]
    status[selected_array[max_det:]] = STATUS_CODES["max_det_truncated"]
    status[final] = STATUS_CODES["nms_kept"]
    return status, suppressor, suppress_iou, selected_array, final


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(values: list[float] | np.ndarray) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    return float(array.mean()) if len(array) else float("nan")


def safe_rate(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else float("nan")


def fmt(value: Any, digits: int = 4) -> str:
    try:
        value = float(value)
        return "nan" if not math.isfinite(value) else f"{value:.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def candidate_summary(candidate_data: dict[str, np.ndarray], target_rows: list[dict[str, Any]], dataset: str) -> dict[str, Any]:
    status = candidate_data["status"]
    same_iou = candidate_data["same_iou"]
    result: dict[str, Any] = {
        "dataset": dataset,
        "images": int(candidate_data["image_id"].max() + 1) if len(status) else 0,
        "gt": len(target_rows),
        "pre_nms_candidates": int(len(status)),
    }
    for name, code in STATUS_CODES.items():
        result[name] = int(np.sum(status == code))
    for threshold_name, threshold in (("75", 0.75), ("90", 0.90)):
        good = same_iou >= threshold
        result[f"candidate_same_iou_ge_{threshold_name}"] = int(good.sum())
        result[f"candidate_same_iou_ge_{threshold_name}_suppressed"] = int(
            np.sum(good & (status == STATUS_CODES["nms_suppressed"])))
        result[f"candidate_same_iou_ge_{threshold_name}_kept"] = int(
            np.sum(good & (status == STATUS_CODES["nms_kept"])))
        result[f"candidate_same_iou_ge_{threshold_name}_suppression_rate"] = safe_rate(
            result[f"candidate_same_iou_ge_{threshold_name}_suppressed"],
            result[f"candidate_same_iou_ge_{threshold_name}"],
        )
        result[f"gt_with_same_iou_ge_{threshold_name}"] = int(sum(row[f"has_{threshold_name}"] for row in target_rows))
        result[f"gt_with_same_iou_ge_{threshold_name}_final_kept"] = int(
            sum(row[f"has_{threshold_name}_final"] for row in target_rows))
        result[f"gt_good_{threshold_name}_only_nms_suppressed"] = int(
            sum(row[f"good_{threshold_name}_only_nms_suppressed"] for row in target_rows))
        result[f"gt_good_{threshold_name}_no_final_max_det"] = int(
            sum(row[f"good_{threshold_name}_no_final_max_det"] for row in target_rows))
        result[f"gt_worse_high_score_{threshold_name}"] = int(
            sum(row[f"worse_high_score_{threshold_name}"] > 0 for row in target_rows))
        result[f"candidate_worse_high_score_{threshold_name}"] = int(
            sum(row[f"worse_high_score_{threshold_name}"] for row in target_rows))
    result["gt_top_score_not_best_iou"] = int(sum(row["top_score_not_best_iou"] for row in target_rows))
    result["gt_top_score_not_best_iou_rate"] = safe_rate(result["gt_top_score_not_best_iou"], len(target_rows))
    result["mean_best_iou_minus_top_score_iou"] = finite_mean(
        [row["best_iou_minus_top_score_iou"] for row in target_rows]
    )
    result["inversion_pairs"] = int(sum(row["inversion_pairs"] for row in target_rows))
    result["comparable_pairs"] = int(sum(row["comparable_pairs"] for row in target_rows))
    result["inversion_rate"] = safe_rate(result["inversion_pairs"], result["comparable_pairs"])
    return result


def target_row(
    dataset: str,
    image_id: int,
    image_path: str,
    gt_index: int,
    gt_class: int,
    gt_box: np.ndarray,
    candidate_indices: np.ndarray,
    candidate_data: dict[str, np.ndarray],
    target_ious: np.ndarray,
) -> dict[str, Any]:
    same_iou_all = candidate_data["same_iou"]
    scores_all = candidate_data["score"]
    statuses = candidate_data["status"]
    best_gt_all = candidate_data["best_gt"]
    suppressors = candidate_data["suppressor"]
    candidates = candidate_indices
    gt_area = max(0.0, float(gt_box[2] - gt_box[0])) * max(0.0, float(gt_box[3] - gt_box[1]))
    row: dict[str, Any] = {
        "dataset": dataset,
        "image_id": image_id,
        "image_path": image_path,
        "gt_index": gt_index,
        "class_id": gt_class,
        "class_name": CLASS_NAMES[gt_class] if 0 <= gt_class < len(CLASS_NAMES) else str(gt_class),
        "size": size_group(gt_area),
        "area_input": gt_area,
        "gt_x1": float(gt_box[0]),
        "gt_y1": float(gt_box[1]),
        "gt_x2": float(gt_box[2]),
        "gt_y2": float(gt_box[3]),
        "same_class_candidate_count": int(len(candidates)),
    }
    for name, threshold in (("75", 0.75), ("90", 0.90)):
        good = candidates[target_ious[candidates] >= threshold]
        row[f"n_{name}"] = int(len(good))
        row[f"n_{name}_suppressed"] = int(np.sum(statuses[good] == STATUS_CODES["nms_suppressed"]))
        row[f"n_{name}_kept"] = int(np.sum(statuses[good] == STATUS_CODES["nms_kept"]))
        row[f"n_{name}_max_det_truncated"] = int(
            np.sum(statuses[good] == STATUS_CODES["max_det_truncated"])
        )
        row[f"has_{name}"] = int(len(good) > 0)
        row[f"has_{name}_final"] = int(np.any(statuses[good] == STATUS_CODES["nms_kept"]))
        row[f"good_{name}_only_suppressed"] = int(
            len(good) > 0 and not np.any(statuses[good] == STATUS_CODES["nms_kept"])
        )
        row[f"good_{name}_only_nms_suppressed"] = int(
            len(good) > 0
            and not np.any(statuses[good] == STATUS_CODES["nms_kept"])
            and np.all(statuses[good] == STATUS_CODES["nms_suppressed"])
        )
        row[f"good_{name}_no_final_max_det"] = int(
            len(good) > 0
            and not np.any(statuses[good] == STATUS_CODES["nms_kept"])
            and np.any(statuses[good] == STATUS_CODES["max_det_truncated"])
        )
        worse = 0
        for candidate_index in good:
            if statuses[candidate_index] != STATUS_CODES["nms_suppressed"]:
                continue
            suppressor_index = int(suppressors[candidate_index])
            if suppressor_index < 0:
                continue
            if (
                target_ious[suppressor_index] > 0.0
                and target_ious[suppressor_index] < target_ious[candidate_index]
                and scores_all[suppressor_index] > scores_all[candidate_index]
            ):
                worse += 1
        row[f"worse_high_score_{name}"] = worse

    assigned = candidates[best_gt_all[candidates] == gt_index]
    if len(assigned):
        top_score_index = int(assigned[np.argmax(scores_all[assigned])])
        best_iou_index = int(assigned[np.argmax(target_ious[assigned])])
        top_iou = float(target_ious[top_score_index])
        best_iou = float(target_ious[best_iou_index])
        score_values = scores_all[assigned]
        iou_values = target_ious[assigned]
        score_diff = score_values[:, None] - score_values[None, :]
        iou_diff = iou_values[:, None] - iou_values[None, :]
        upper = np.triu(np.ones((len(assigned), len(assigned)), dtype=bool), k=1)
        comparable = upper & (score_diff != 0.0) & (iou_diff != 0.0)
        inversions = comparable & (score_diff * iou_diff < 0.0)
        row.update(
            {
                "top_score": float(scores_all[top_score_index]),
                "top_score_iou": top_iou,
                "top_score_status": STATUS_NAMES[int(statuses[top_score_index])],
                "top_score_candidate": top_score_index,
                "best_iou": best_iou,
                "best_iou_score": float(scores_all[best_iou_index]),
                "best_iou_status": STATUS_NAMES[int(statuses[best_iou_index])],
                "best_iou_candidate": best_iou_index,
                "top_score_not_best_iou": int(top_score_index != best_iou_index),
                "best_iou_minus_top_score_iou": best_iou - top_iou,
                "inversion_pairs": int(inversions.sum()),
                "comparable_pairs": int(comparable.sum()),
            }
        )
    else:
        row.update(
            {
                "top_score": float("nan"),
                "top_score_iou": float("nan"),
                "top_score_status": "none",
                "top_score_candidate": -1,
                "best_iou": float("nan"),
                "best_iou_score": float("nan"),
                "best_iou_status": "none",
                "best_iou_candidate": -1,
                "top_score_not_best_iou": 0,
                "best_iou_minus_top_score_iou": float("nan"),
                "inversion_pairs": 0,
                "comparable_pairs": 0,
            }
        )
    return row


def process_image(
    dataset: str,
    image_id: int,
    image_path: str,
    raw: torch.Tensor,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    conf: float,
    nms_iou: float,
    max_det: int,
    max_nms: int = 30000,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    """Extract candidates and per-GT records for one image."""
    raw = raw.detach().float().cpu()
    nc = raw.shape[0] - 4
    from ultralytics.utils.ops import xywh2xyxy

    boxes = xywh2xyxy(raw[:4].transpose(0, 1)).numpy().astype(np.float32)
    scores_all = raw[4:].transpose(0, 1).numpy().astype(np.float32)
    anchor_indices, class_indices = np.where(scores_all > conf)
    boxes = boxes[anchor_indices]
    scores = scores_all[anchor_indices, class_indices]
    classes = class_indices.astype(np.int16)
    status, suppressor, suppress_iou, selected, final = trace_nms(
        boxes, scores, classes, nms_iou, max_det, max_nms=max_nms
    )

    image_ids = np.full(len(scores), image_id, dtype=np.int32)
    best_gt = np.full(len(scores), -1, dtype=np.int16)
    same_iou = np.zeros(len(scores), dtype=np.float32)
    any_iou = np.zeros(len(scores), dtype=np.float32)
    if len(gt_boxes):
        ious = pairwise_iou(boxes, gt_boxes)
        any_best = ious.argmax(axis=1)
        any_iou = ious[np.arange(len(ious)), any_best].astype(np.float32)
        class_match = classes[:, None] == gt_classes[None, :]
        same_ious = np.where(class_match, ious, -1.0)
        best_gt = same_ious.argmax(axis=1).astype(np.int16)
        same_iou = same_ious[np.arange(len(same_ious)), best_gt].astype(np.float32)
        no_same = ~class_match.any(axis=1)
        best_gt[no_same] = -1
        same_iou[no_same] = 0.0

    global_data = {
        "image_id": image_ids,
        "anchor_id": anchor_indices.astype(np.int32),
        "pred_cls": classes,
        "score": scores.astype(np.float32),
        "xyxy": boxes.astype(np.float32),
        "same_iou": same_iou,
        "any_iou": any_iou,
        "best_gt": best_gt,
        "status": status,
        "suppressor": suppressor.astype(np.int32),
        "suppress_iou": suppress_iou.astype(np.float32),
    }
    rows = []
    for gt_index, (gt_class, gt_box) in enumerate(zip(gt_classes.tolist(), gt_boxes)):
        candidates = np.flatnonzero(classes == gt_class)
        target_ious = ious[:, gt_index].astype(np.float32)
        rows.append(
            target_row(
                dataset,
                image_id,
                image_path,
                gt_index,
                int(gt_class),
                gt_box,
                candidates,
                global_data,
                target_ious,
            )
        )

    meta = {
        "dataset": dataset,
        "image_id": image_id,
        "image_path": image_path,
        "gt_count": int(len(gt_boxes)),
        "candidate_count": int(len(scores)),
        "nms_selected_before_max_det": int(len(selected)),
        "nms_final_count": int(len(final)),
        "input_gt_count": int(len(gt_boxes)),
    }
    return global_data, rows, meta


def concatenate_chunks(chunks: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.concatenate(values) if values else np.empty((0,), dtype=np.float32) for key, values in chunks.items()}


def load_and_run_job(job: dict[str, Any], args: argparse.Namespace, device: torch.device, out_dir: Path) -> dict[str, Any]:
    from ultralytics import YOLO
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.models.yolo.detect.val import DetectionValidator

    if not job["weight"].is_file():
        raise FileNotFoundError(job["weight"])
    if not job["data_yaml"].is_file():
        raise FileNotFoundError(job["data_yaml"])

    model = YOLO(str(job["weight"]), task="detect", verbose=False).model.to(device).float().eval()
    eval_args = {
        "task": "detect",
        "mode": "val",
        "data": str(job["data_yaml"]),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": str(device),
        "workers": args.workers,
        "conf": args.conf,
        "iou": args.nms_iou,
        "max_det": args.max_det,
        "rect": True,
        "half": False,
        "augment": False,
        "plots": False,
        "verbose": False,
        "single_cls": False,
        "agnostic_nms": False,
        "seed": SEED,
        "deterministic": True,
    }
    validator = DetectionValidator(args=eval_args)
    validator.data = check_det_dataset(str(job["data_yaml"]))
    validator.device = device
    validator.stride = int(model.stride.max())
    validator.dataloader = validator.get_dataloader(validator.data["val"], args.batch)
    validator.init_metrics(model)

    chunks: dict[str, list[np.ndarray]] = defaultdict(list)
    target_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    image_meta: list[dict[str, Any]] = []
    nms_checks: list[dict[str, Any]] = []
    candidate_offset = 0

    print(
        f"[{job['dataset']}] val={validator.data['val']} images={len(validator.dataloader.dataset)} "
        f"weight={job['weight']}",
        flush=True,
    )
    with torch.inference_mode():
        for batch_index, batch in enumerate(validator.dataloader):
            batch = validator.preprocess(batch)
            output = model(batch["img"], augment=False)
            raw_predictions = output[0] if isinstance(output, tuple) else output
            if raw_predictions.ndim != 3 or raw_predictions.shape[1] != 4 + len(CLASS_NAMES):
                raise RuntimeError(f"Unexpected decoded model output shape: {tuple(raw_predictions.shape)}")

            for sample_index, image_path in enumerate(batch["im_file"]):
                image_id = len(image_rows)
                prepared = validator._prepare_batch(sample_index, batch)
                gt_boxes = prepared["bboxes"].detach().cpu().numpy().astype(np.float32)
                gt_classes = prepared["cls"].detach().cpu().numpy().astype(np.int16)
                data, rows, meta = process_image(
                    job["dataset"],
                    image_id,
                    str(image_path),
                    raw_predictions[sample_index],
                    gt_boxes,
                    gt_classes,
                    args.conf,
                    args.nms_iou,
                    args.max_det,
                )
                for key, values in data.items():
                    if key == "suppressor":
                        values = np.where(values >= 0, values + candidate_offset, values)
                    chunks[key].append(values)
                for row in rows:
                    for key in ("top_score_candidate", "best_iou_candidate"):
                        if row[key] >= 0:
                            row[key] += candidate_offset
                    target_rows.append(row)
                image_rows.append(
                    {
                        "dataset": job["dataset"],
                        "image_id": image_id,
                        "image_path": str(image_path),
                        "input_h": int(batch["img"].shape[2]),
                        "input_w": int(batch["img"].shape[3]),
                        "gt_count": int(len(gt_boxes)),
                        "candidate_count": int(len(data["score"])),
                    }
                )
                image_meta.append(meta)
                if len(nms_checks) == 0:
                    from ultralytics.utils import nms as project_nms

                    actual, actual_indices = project_nms.non_max_suppression(
                        raw_predictions[sample_index : sample_index + 1],
                        args.conf,
                        args.nms_iou,
                        nc=len(CLASS_NAMES),
                        multi_label=True,
                        agnostic=False,
                        max_det=args.max_det,
                        return_idxs=True,
                    )
                    actual_keys = {
                        (int(anchor), int(round(cls)))
                        for anchor, cls in zip(actual_indices[0].detach().cpu().tolist(), actual[0][:, 5].detach().cpu().tolist())
                    }
                    final_keys = {
                        (int(data["anchor_id"][candidate]), int(data["pred_cls"][candidate]))
                        for candidate in np.flatnonzero(data["status"] == STATUS_CODES["nms_kept"])
                    }
                    nms_checks.append(
                        {
                            "image_path": str(image_path),
                            "project_final_count": len(actual_keys),
                            "trace_final_count": len(final_keys),
                            "exact_final_candidate_set": actual_keys == final_keys,
                            "project_only_count": len(actual_keys - final_keys),
                            "trace_only_count": len(final_keys - actual_keys),
                        }
                    )
                candidate_offset += len(data["score"])
            if (batch_index + 1) % 20 == 0 or batch_index == 0:
                print(f"[{job['dataset']}] batches={batch_index + 1}/{len(validator.dataloader)} candidates={candidate_offset}", flush=True)

    candidate_data = concatenate_chunks(chunks)
    # All local suppressor indices have been converted to global indices above.
    dataset_dir = out_dir / job["dataset"].lower()
    dataset_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dataset_dir / "pre_nms_candidates.npz", **candidate_data)
    (dataset_dir / "status_codes.json").write_text(json.dumps(STATUS_NAMES, indent=2), encoding="utf-8")
    write_csv(dataset_dir / "image_manifest.csv", image_rows)
    write_csv(dataset_dir / "target_ranking.csv", target_rows)
    write_csv(dataset_dir / "image_meta.csv", image_meta)
    (dataset_dir / "nms_trace_check.json").write_text(json.dumps(nms_checks, indent=2), encoding="utf-8")

    suspicious: list[dict[str, Any]] = []
    status = candidate_data["status"]
    for row in target_rows:
        for threshold_name, threshold in (("75", 0.75), ("90", 0.90)):
            if row[f"worse_high_score_{threshold_name}"] <= 0:
                continue
            same_class_candidates = np.flatnonzero(
                (candidate_data["image_id"] == row["image_id"])
                & (candidate_data["pred_cls"] == row["class_id"])
            )
            gt_box = np.asarray([row["gt_x1"], row["gt_y1"], row["gt_x2"], row["gt_y2"]], dtype=np.float32)
            target_iou = iou_one_to_many(gt_box, candidate_data["xyxy"][same_class_candidates])
            candidates = same_class_candidates[
                (target_iou >= threshold)
                & (status[same_class_candidates] == STATUS_CODES["nms_suppressed"])
            ]
            target_iou_by_candidate = {
                int(candidate): float(value) for candidate, value in zip(same_class_candidates, target_iou)
            }
            for candidate in candidates:
                suppressor = int(candidate_data["suppressor"][candidate])
                if suppressor < 0:
                    continue
                candidate_iou = target_iou_by_candidate[int(candidate)]
                suppressor_iou = float(iou_one_to_many(gt_box, candidate_data["xyxy"][suppressor : suppressor + 1])[0])
                if suppressor_iou <= 0.0 or suppressor_iou >= candidate_iou:
                    continue
                suspicious.append(
                    {
                        "dataset": job["dataset"],
                        "threshold": threshold,
                        "image_id": row["image_id"],
                        "image_path": row["image_path"],
                        "gt_index": row["gt_index"],
                        "class_name": row["class_name"],
                        "size": row["size"],
                        "candidate_score": float(candidate_data["score"][candidate]),
                        "candidate_same_iou": candidate_iou,
                        "candidate_box": json.dumps(candidate_data["xyxy"][candidate].tolist()),
                        "suppressor_score": float(candidate_data["score"][suppressor]),
                        "suppressor_same_iou": suppressor_iou,
                        "suppressor_box": json.dumps(candidate_data["xyxy"][suppressor].tolist()),
                        "candidate_suppressor_iou": float(candidate_data["suppress_iou"][candidate]),
                    }
                )
    suspicious.sort(key=lambda row: (row["threshold"], -row["candidate_same_iou"], -row["suppressor_score"]))
    write_csv(dataset_dir / "worse_high_score_suppressions.csv", suspicious[:2000])

    summary = candidate_summary(candidate_data, target_rows, job["dataset"])
    summary.update(
        {
            "images": len(image_rows),
            "data_yaml": str(job["data_yaml"]),
            "weight": str(job["weight"]),
            "reference_args": str(job["reference_args"]),
            "val_path": str(validator.data["val"]),
            "nms_trace_check": nms_checks[0] if nms_checks else {},
            "worse_high_score_rows": len(suspicious),
        }
    )
    (dataset_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "job": job,
        "candidate_data": candidate_data,
        "target_rows": target_rows,
        "image_rows": image_rows,
        "summary": summary,
    }


def group_rows(dataset_result: dict[str, Any]) -> list[dict[str, Any]]:
    target_rows = dataset_result["target_rows"]
    rows: list[dict[str, Any]] = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        for size in SIZE_NAMES:
            subset = [row for row in target_rows if row["class_id"] == class_id and row["size"] == size]
            if not subset:
                continue
            comparable = sum(row["comparable_pairs"] for row in subset)
            inversions = sum(row["inversion_pairs"] for row in subset)
            rows.append(
                {
                    "dataset": dataset_result["summary"]["dataset"],
                    "class_id": class_id,
                    "class_name": class_name,
                    "size": size,
                    "gt": len(subset),
                    "gt_with_good75": sum(row["has_75"] for row in subset),
                    "gt_good75_only_nms_suppressed": sum(row["good_75_only_nms_suppressed"] for row in subset),
                    "gt_good75_no_final_max_det": sum(row["good_75_no_final_max_det"] for row in subset),
                    "good75_candidate_count": sum(row["n_75"] for row in subset),
                    "good75_suppressed_count": sum(row["n_75_suppressed"] for row in subset),
                    "good75_suppression_rate": safe_rate(sum(row["n_75_suppressed"] for row in subset), sum(row["n_75"] for row in subset)),
                    "worse_high_score75_gt": sum(row["worse_high_score_75"] > 0 for row in subset),
                    "worse_high_score75_candidates": sum(row["worse_high_score_75"] for row in subset),
                    "gt_with_good90": sum(row["has_90"] for row in subset),
                    "gt_good90_only_nms_suppressed": sum(row["good_90_only_nms_suppressed"] for row in subset),
                    "gt_good90_no_final_max_det": sum(row["good_90_no_final_max_det"] for row in subset),
                    "good90_candidate_count": sum(row["n_90"] for row in subset),
                    "good90_suppressed_count": sum(row["n_90_suppressed"] for row in subset),
                    "good90_suppression_rate": safe_rate(sum(row["n_90_suppressed"] for row in subset), sum(row["n_90"] for row in subset)),
                    "worse_high_score90_gt": sum(row["worse_high_score_90"] > 0 for row in subset),
                    "worse_high_score90_candidates": sum(row["worse_high_score_90"] for row in subset),
                    "top_score_not_best_iou_rate": safe_rate(sum(row["top_score_not_best_iou"] for row in subset), len(subset)),
                    "mean_iou_gap": finite_mean([row["best_iou_minus_top_score_iou"] for row in subset]),
                    "inversion_rate": safe_rate(inversions, comparable),
                    "inversion_pairs": inversions,
                    "comparable_pairs": comparable,
                }
            )
    return rows


def plot_results(results: list[dict[str, Any]], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(SEED)
    colors = {0: "#4c78a8", 1: "#f58518", 2: "#54a24b", 3: "#e45756"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for axis, result in zip(axes, results):
        data = result["candidate_data"]
        labels = ["kept", "suppressed", "max_det", "max_nms"]
        matrix = np.zeros((len(CLASS_NAMES), len(labels)), dtype=np.int64)
        for class_id in range(len(CLASS_NAMES)):
            for status_name, status_code in STATUS_CODES.items():
                if status_name == "nms_kept":
                    column = 0
                elif status_name == "nms_suppressed":
                    column = 1
                elif status_name == "max_det_truncated":
                    column = 2
                else:
                    column = 3
                matrix[class_id, column] = int(np.sum((data["pred_cls"] == class_id) & (data["status"] == status_code)))
        bottom = np.zeros(len(CLASS_NAMES), dtype=np.int64)
        for column, label in enumerate(labels):
            axis.bar(CLASS_NAMES, matrix[:, column], bottom=bottom, label=label)
            bottom += matrix[:, column]
        axis.set_title(result["summary"]["dataset"])
        axis.set_ylabel("pre-NMS candidates")
        axis.tick_params(axis="x", rotation=25)
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "candidate_status_by_class.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for axis, result in zip(axes, results):
        data = result["candidate_data"]
        valid = np.flatnonzero(data["same_iou"] > 0)
        if len(valid) > 20000:
            valid = rng.choice(valid, 20000, replace=False)
        axis.scatter(
            data["score"][valid],
            data["same_iou"][valid],
            s=2,
            alpha=0.18,
            c=[colors[int(x)] for x in data["pred_cls"][valid]],
        )
        axis.axhline(0.75, color="black", linestyle="--", linewidth=0.8)
        axis.axhline(0.90, color="black", linestyle=":", linewidth=0.8)
        axis.set_title(result["summary"]["dataset"])
        axis.set_xlabel("candidate class score")
        axis.set_ylabel("same-class IoU to best GT")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_dir / "score_vs_same_class_iou.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for axis, result in zip(axes, results):
        rows = group_rows(result)
        matrix = np.full((len(CLASS_NAMES), len(SIZE_NAMES)), np.nan, dtype=np.float64)
        for row in rows:
            matrix[row["class_id"], SIZE_NAMES.index(row["size"])] = row["top_score_not_best_iou_rate"]
        image = axis.imshow(matrix, vmin=0, vmax=1, cmap="magma")
        axis.set_xticks(range(len(SIZE_NAMES)), SIZE_NAMES)
        axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
        axis.set_title(result["summary"]["dataset"])
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if np.isfinite(matrix[i, j]):
                    axis.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white")
    fig.colorbar(image, ax=axes, label="top-score candidate is not best-IoU candidate")
    fig.tight_layout()
    fig.savefig(out_dir / "ranking_loss_class_size.png", dpi=180)
    plt.close(fig)


def write_report(results: list[dict[str, Any]], group_summary: list[dict[str, Any]], path: Path, args: argparse.Namespace) -> None:
    lines = [
        "# DUO / URPC2021 NMS 前候选审计",
        "",
        "本报告只使用 validation split 的解码后、NMS 前候选；没有使用 NMS 后缓存来推断被删除候选，也没有训练或修改模型、数据和标签。",
        "",
        f"统一设置：imgsz={args.imgsz}，batch={args.batch}，conf={args.conf}，NMS IoU={args.nms_iou}，max_det={args.max_det}，TTA=关闭，FP32，seed={SEED}。",
        "NMS 前候选定义为每个 anchor-class 分数大于 conf 的候选，符合当前验证器的 multi_label=True 路径；同一 anchor 可能有多个类别候选。",
        "目标尺寸按验证预处理后的输入坐标面积分组：small < 32²，medium 32²–96²，large ≥ 96²。",
        "“好框”指与同类别 GT 的 IoU 达到阈值；“坏的高分抑制框”要求：同一 GT、抑制框分数更高、候选框被同类 NMS 抑制、且抑制框对该 GT 的 IoU 更低。",
        "",
        "## 数据与 NMS 追踪核对",
        "",
        "| 数据集 | val路径 | 权重 | 图片 | GT | pre-NMS候选 | NMS追踪集合核对 |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for result in results:
        s = result["summary"]
        check = s.get("nms_trace_check", {})
        lines.append(
            f"| {s['dataset']} | `{s['val_path']}` | `{s['weight']}` | {len(result['image_rows'])} | {len(result['target_rows'])} | "
            f"{s['pre_nms_candidates']} | {check.get('exact_final_candidate_set', 'not checked')} |"
        )
    lines += [
        "",
        "## 总体候选流",
        "",
        "| 数据集 | pre-NMS | NMS保留 | 被NMS抑制 | max_det截断 | IoU≥0.75候选 | 其中被抑制 | IoU≥0.90候选 | 其中被抑制 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        s = result["summary"]
        lines.append(
            f"| {s['dataset']} | {s['pre_nms_candidates']} | {s['nms_kept']} | {s['nms_suppressed']} | {s['max_det_truncated']} | "
            f"{s['candidate_same_iou_ge_75']} | {s['candidate_same_iou_ge_75_suppressed']} ({fmt(s['candidate_same_iou_ge_75_suppression_rate'])}) | "
            f"{s['candidate_same_iou_ge_90']} | {s['candidate_same_iou_ge_90_suppressed']} ({fmt(s['candidate_same_iou_ge_90_suppression_rate'])}) |"
        )
    lines += [
        "",
        "## 逐 GT 结果",
        "",
        "| 数据集 | 阈值 | 有好候选的GT | 至少一个最终保留 | 好候选全被NMS抑制 | 发生坏的高分抑制的GT | 坏的高分抑制候选数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        s = result["summary"]
        for name, label in (("75", "0.75"), ("90", "0.90")):
            lines.append(
                f"| {s['dataset']} | {label} | {s[f'gt_with_same_iou_ge_{name}']} | {s[f'gt_with_same_iou_ge_{name}_final_kept']} | "
                f"{s[f'gt_good_{name}_only_nms_suppressed']} | {s[f'gt_good_{name}_no_final_max_det']} | "
                f"{s[f'gt_worse_high_score_{name}']} | {s[f'candidate_worse_high_score_{name}']} |"
            )
    lines += [
        "",
        "## 排序损失总体指标",
        "",
        "| 数据集 | top-score不是best-IoU的GT比例 | mean(best-IoU−top-score-IoU) | inversion rate |",
        "|---|---:|---:|---:|",
    ]
    for result in results:
        s = result["summary"]
        lines.append(
            f"| {s['dataset']} | {fmt(s['gt_top_score_not_best_iou_rate'])} | {fmt(s['mean_best_iou_minus_top_score_iou'])} | {fmt(s['inversion_rate'])} |"
        )
    lines += [
        "",
        "## 类别 × 尺寸",
        "",
        "以下保留原始计数和比例，重点用于判断排序损失是否集中在 small、holothurian 或 scallop。",
        "",
        "| 数据集 | 类别 | 尺寸 | GT | good@0.75候选 | @0.75抑制率 | 坏的高分抑制GT | good@0.90候选 | @0.90抑制率 | top-score非best-IoU | inversion rate |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in group_summary:
        lines.append(
            f"| {row['dataset']} | {row['class_name']} | {row['size']} | {row['gt']} | {row['good75_candidate_count']} | "
            f"{fmt(row['good75_suppression_rate'])} | {row['worse_high_score75_gt']} | {row['good90_candidate_count']} | "
            f"{fmt(row['good90_suppression_rate'])} | {fmt(row['top_score_not_best_iou_rate'])} | {fmt(row['inversion_rate'])} |"
        )
    lines += [
        "",
        "## 解释边界",
        "",
        "- NMS 前存在高 IoU 候选，只能证明网络输出过候选；如果该候选被 NMS 抑制，才支持“后处理可能删除好框”的审计事实。",
        "- “坏的高分抑制”是按同一 GT 且同类的局部证据定义的，不把所有 NMS 抑制都算成问题。",
        "- 低分背景候选数量不直接等于 AP 瓶颈；本报告重点看同一 GT 的候选排序和 NMS 去留。",
        "- 如果某组 GT 数很少，类别×尺寸比例会不稳定，应结合原始计数解读。",
        "",
        "## 文件",
        "",
        "- `duo/pre_nms_candidates.npz`、`urpc2021/pre_nms_candidates.npz`：全量 NMS 前候选及状态数组。",
        "- `*/target_ranking.csv`：逐 GT 的高 IoU 候选、NMS 去留和排序指标。",
        "- `*/worse_high_score_suppressions.csv`：坏的高分抑制候选明细，含候选框、抑制框、分数、IoU 和路径。",
        "- `candidate_status_by_class.png`、`score_vs_same_class_iou.png`、`ranking_loss_class_size.png`：可视化。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_english_report(
    results: list[dict[str, Any]], group_summary: list[dict[str, Any]], path: Path, args: argparse.Namespace
) -> None:
    lines = [
        "# DUO / URPC2021 Pre-NMS Candidate Audit",
        "",
        "This report uses validation predictions decoded before NMS. It does not modify models, checkpoints, labels, or dataset splits.",
        f"Settings: imgsz={args.imgsz}, batch={args.batch}, conf={args.conf}, NMS IoU={args.nms_iou}, max_det={args.max_det}, FP32, TTA=False, seed={SEED}.",
        "A candidate is an anchor-class pair whose class score is above conf. Per-GT IoU statistics use the direct IoU between that candidate and the specific GT, not the maximum IoU to another same-class GT.",
        "Size groups use post-preprocessing input-space GT area: small < 32^2, medium < 96^2, large >= 96^2.",
        "A worse higher-score suppression requires the same class and GT, the good candidate to be NMS-suppressed, a higher score for the suppressor, and lower suppressor IoU to that GT.",
        "",
        "## Dataset and NMS trace",
        "",
        "| Dataset | Images | GT | Pre-NMS candidates | NMS kept | NMS suppressed | max_det truncated | Project NMS set exact |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for result in results:
        s = result["summary"]
        check = s.get("nms_trace_check", {})
        lines.append(
            f"| {s['dataset']} | {len(result['image_rows'])} | {len(result['target_rows'])} | {s['pre_nms_candidates']} | "
            f"{s['nms_kept']} | {s['nms_suppressed']} | {s['max_det_truncated']} | {check.get('exact_final_candidate_set', 'not checked')} |"
        )
    lines += [
        "",
        "## High-IoU candidates and target-level loss",
        "",
        "The `only NMS-suppressed` column excludes max_det truncation. `no final good + max_det` is reported separately.",
        "",
        "| Dataset | IoU | GT with a good candidate | GT with a final good box | GT whose good candidates were all NMS-suppressed | GT with no final good box and max_det involvement | GT with worse higher-score suppression | Suppressed candidates in that relation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        s = result["summary"]
        for name, threshold in (("75", "0.75"), ("90", "0.90")):
            lines.append(
                f"| {s['dataset']} | {threshold} | {s[f'gt_with_same_iou_ge_{name}']} | {s[f'gt_with_same_iou_ge_{name}_final_kept']} | "
                f"{s[f'gt_good_{name}_only_nms_suppressed']} | {s[f'gt_good_{name}_no_final_max_det']} | "
                f"{s[f'gt_worse_high_score_{name}']} | {s[f'candidate_worse_high_score_{name}']} |"
            )
    lines += [
        "",
        "## Score-IoU ranking",
        "",
        "| Dataset | GT where top-score is not best-IoU | Mean(best-IoU - top-score-IoU) | Inversion rate |",
        "|---|---:|---:|---:|",
    ]
    for result in results:
        s = result["summary"]
        lines.append(
            f"| {s['dataset']} | {fmt(s['gt_top_score_not_best_iou_rate'])} | {fmt(s['mean_best_iou_minus_top_score_iou'])} | {fmt(s['inversion_rate'])} |"
        )
    lines += [
        "",
        "## Class x size",
        "",
        "| Dataset | Class | Size | GT | Good@0.75 candidates | @0.75 suppression rate | Good@0.75 only NMS-suppressed GT | Good@0.90 candidates | @0.90 suppression rate | Good@0.90 only NMS-suppressed GT | Top-score not best-IoU | Inversion rate |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in group_summary:
        lines.append(
            f"| {row['dataset']} | {row['class_name']} | {row['size']} | {row['gt']} | {row['good75_candidate_count']} | "
            f"{fmt(row['good75_suppression_rate'])} | {row['gt_good75_only_nms_suppressed']} | {row['good90_candidate_count']} | "
            f"{fmt(row['good90_suppression_rate'])} | {row['gt_good90_only_nms_suppressed']} | "
            f"{fmt(row['top_score_not_best_iou_rate'])} | {fmt(row['inversion_rate'])} |"
        )
    lines += [
        "",
        "## Interpretation limits",
        "",
        "- Many high-IoU candidates are duplicate anchors; their suppression alone is not an AP loss if another good candidate remains.",
        "- The strongest direct NMS-loss evidence is a GT with a good pre-NMS candidate but no final good candidate, with all good candidates marked NMS-suppressed.",
        "- A high inversion rate is evidence of score-localization ranking mismatch, not by itself proof that a particular feature module is wrong.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(f"cuda:{args.device}" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}, split=val, NMS pre-candidate audit, training_started=False", flush=True)

    results = []
    for job in jobs():
        result = load_and_run_job(job, args, device, out_dir)
        results.append(result)
        print(
            f"[{job['dataset']}] images={len(result['image_rows'])} gt={len(result['target_rows'])} "
            f"pre_nms={result['summary']['pre_nms_candidates']} "
            f"good75_suppressed={result['summary']['candidate_same_iou_ge_75_suppressed']} "
            f"good90_suppressed={result['summary']['candidate_same_iou_ge_90_suppressed']}",
            flush=True,
        )

    summary_rows = []
    group_summary = []
    for result in results:
        summary_rows.append(result["summary"])
        group_summary.extend(group_rows(result))
    write_csv(out_dir / "summary.csv", summary_rows)
    write_csv(out_dir / "class_size_summary.csv", group_summary)
    (out_dir / "config.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "split": "val",
                "imgsz": args.imgsz,
                "batch": args.batch,
                "workers": args.workers,
                "conf": args.conf,
                "nms_iou": args.nms_iou,
                "max_det": args.max_det,
                "device": str(device),
                "status_codes": STATUS_CODES,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_results(results, out_dir)
    write_report(results, group_summary, out_dir / "nms_pre_candidate_audit_report.md", args)
    write_english_report(results, group_summary, out_dir / "nms_pre_candidate_audit_report.md", args)
    print(f"Wrote audit to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
