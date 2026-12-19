"""Audit whether FPS suppression has class-dependent evidence.

This is a read-only diagnostic.  It evaluates the four historical checkpoints,
then probes the current FPS implementation on a fixed 128-image train sample.
It never updates detector parameters and never evaluates the test split.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml

# When this file is executed as ``python tools/...py``, Python places the
# tools directory first on sys.path.  Prefer this repository's Ultralytics
# source so local custom modules used by the historical checkpoints resolve.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import unwrap_model


TRAIN_ROOT = ROOT / "ultralytics" / "runs" / "detect" / "runs" / "train"

EXPERIMENTS = [
    {
        "dataset": "DUO",
        "role": "baseline",
        "exp": "exp109",
        "run_dir": TRAIN_ROOT / "baseline_exp_25-109",
        "fps_rule_run_dir": TRAIN_ROOT / "baseline_exp_25-126",
        "data": ROOT / "duo.yaml",
    },
    {
        "dataset": "DUO",
        "role": "fps",
        "exp": "exp126",
        "run_dir": TRAIN_ROOT / "baseline_exp_25-126",
        "fps_rule_run_dir": TRAIN_ROOT / "baseline_exp_25-126",
        "data": ROOT / "duo.yaml",
    },
    {
        "dataset": "URPC2021",
        "role": "baseline",
        "exp": "exp150",
        "run_dir": TRAIN_ROOT / "baseline_exp_25-150",
        "fps_rule_run_dir": TRAIN_ROOT / "baseline_exp_25-151",
        "data": ROOT / "urpc2021_nonempty_balanced_811.yaml",
    },
    {
        "dataset": "URPC2021",
        "role": "fps",
        "exp": "exp151",
        "run_dir": TRAIN_ROOT / "baseline_exp_25-151",
        "fps_rule_run_dir": TRAIN_ROOT / "baseline_exp_25-151",
        "data": ROOT / "urpc2021_nonempty_balanced_811.yaml",
    },
]

PARAM_KEYS = (
    "data",
    "epochs",
    "patience",
    "batch",
    "imgsz",
    "device",
    "workers",
    "seed",
    "deterministic",
    "pretrained",
    "optimizer",
    "lr0",
    "lrf",
    "cos_lr",
    "momentum",
    "weight_decay",
    "close_mosaic",
    "amp",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "scale",
    "mosaic",
)


def jsonable(value: Any) -> Any:
    """Convert common checkpoint/config values to JSON-safe values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file without changing it."""
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def write_json(path: Path, value: Any) -> None:
    """Write readable JSON diagnostic output."""
    path.write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def names_as_list(names: Any) -> list[str]:
    """Normalize YAML class names to an ordered list."""
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    return [str(x) for x in names]


def load_args(run_dir: Path) -> dict[str, Any]:
    """Load the historical args.yaml for one run."""
    return read_yaml(run_dir / "args.yaml")


def best_results_row(run_dir: Path) -> dict[str, Any] | None:
    """Return the best historical results.csv row by validation mAP50-95."""
    path = run_dir / "results.csv"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        rows = [{key.strip(): value.strip() for key, value in row.items()} for row in csv.DictReader(file)]
    if not rows:
        return None
    key = next((k for k in rows[0] if "mAP50-95" in k), None)
    if key is None:
        return {"row": rows[-1], "selection": "last_row_no_map_key"}
    finite = []
    for row in rows:
        try:
            value = float(row[key])
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            finite.append((value, row))
    if not finite:
        return {"row": rows[-1], "selection": "last_row_nonfinite_map"}
    value, row = max(finite, key=lambda item: item[0])
    return {"row": row, "selection": f"max_{key}", "value": value}


def resolve_split(data_info: dict[str, Any], split: str) -> list[str]:
    """Resolve a split using the paths returned by check_det_dataset."""
    value = data_info.get(split)
    values = value if isinstance(value, list) else [value]
    root = Path(data_info.get("path", ""))
    result = []
    for item in values:
        path = Path(str(item))
        if not path.is_absolute():
            path = root / path
        result.append(str(path.resolve()))
    return result


def image_count(paths: list[str]) -> int:
    """Count image files in resolved split paths."""
    suffixes = {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp", ".pfm"}
    count = 0
    for raw in paths:
        path = Path(raw)
        if path.is_file() and path.suffix.lower() in suffixes:
            count += 1
        elif path.is_dir():
            count += sum(1 for item in path.rglob("*") if item.is_file() and item.suffix.lower() in suffixes)
    return count


def historical_metadata(spec: dict[str, Any], model: torch.nn.Module) -> dict[str, Any]:
    """Collect serialized experiment and checkpoint configuration evidence."""
    args = load_args(spec["run_dir"])
    data_path = Path(str(args.get("data", spec["data"]))).resolve()
    if not data_path.exists():
        data_path = Path(spec["data"]).resolve()
    data_info = check_det_dataset(str(data_path), autodownload=False)
    model_yaml = deepcopy(getattr(model, "yaml", {}))
    fps = model_yaml.get("fps", {}) or {}
    variant_explicit = "variant" in fps
    results = best_results_row(spec["run_dir"])
    split_info = {
        split: {
            "paths": resolve_split(data_info, split),
            "image_count": image_count(resolve_split(data_info, split)),
        }
        for split in ("train", "val", "test")
        if split in data_info
    }
    return {
        "dataset": spec["dataset"],
        "experiment": spec["exp"],
        "role": spec["role"],
        "run_dir": str(spec["run_dir"].resolve()),
        "args_path": str((spec["run_dir"] / "args.yaml").resolve()),
        "args": args,
        "checkpoint_yaml": model_yaml,
        "checkpoint_yaml_file": model_yaml.get("yaml_file"),
        "fps": fps,
        "fps_variant_evidence": (
            f"explicit:{fps.get('variant')}" if variant_explicit else "missing_in_checkpoint_current_code_default:v2"
        ),
        "data_yaml": str(data_path),
        "data_splits": split_info,
        "historical_best_results": results,
        "current_loss_source": "ultralytics/utils/loss.py:v8DetectionLoss FPS methods",
        "historical_loss_commit": "not embedded (checkpoint git metadata is None)",
    }


def compare_configs(metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare baseline/FPS args and split paths inside each dataset."""
    rows = []
    for dataset in ("DUO", "URPC2021"):
        pair = [item for item in metadata if item["dataset"] == dataset]
        base = next(item for item in pair if item["role"] == "baseline")
        fps = next(item for item in pair if item["role"] == "fps")
        differences = {}
        for key in PARAM_KEYS:
            if base["args"].get(key) != fps["args"].get(key):
                differences[key] = {"baseline": base["args"].get(key), "fps": fps["args"].get(key)}
        split_differences = {}
        for split in ("train", "val", "test"):
            if base["data_splits"].get(split) != fps["data_splits"].get(split):
                split_differences[split] = {
                    "baseline": base["data_splits"].get(split),
                    "fps": fps["data_splits"].get(split),
                }
        rows.append({"dataset": dataset, "args_differences": differences, "split_differences": split_differences})
    return rows


def cfg_for_dataset(model: torch.nn.Module) -> IterableSimpleNamespace:
    """Build a deterministic validation-style dataset config from checkpoint args."""
    model_args = getattr(model, "args", {})
    values = dict(DEFAULT_CFG_DICT)
    values.update(dict(model_args) if isinstance(model_args, dict) else dict(vars(model_args)))
    values.update(
        {
            "task": "detect",
            "imgsz": 640,
            "rect": False,
            "cache": False,
            "fraction": 1.0,
            "classes": None,
            "single_cls": False,
        }
    )
    return IterableSimpleNamespace(**values)


def build_dataset_for_split(model: torch.nn.Module, data_info: dict[str, Any], split: str, batch: int):
    """Build a no-augmentation YOLO dataset using the project data pipeline."""
    cfg = cfg_for_dataset(model)
    paths = resolve_split(data_info, split)
    stride = max(int(unwrap_model(model).stride.max()), 32)
    return build_yolo_dataset(cfg, paths, batch, data_info, mode="val", rect=False, stride=stride)


def clone_batch(batch: dict[str, Any]) -> dict[str, Any]:
    """Clone the tensor portion of a collated batch so models share identical input."""
    output = {}
    for key, value in batch.items():
        output[key] = value.clone() if isinstance(value, torch.Tensor) else value
    return output


def build_fixed_train_batches(
    model: torch.nn.Module, data_info: dict[str, Any], batch_size: int, sample_size: int, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Uniformly sample a fixed training subset and collate deterministic batches."""
    dataset = build_dataset_for_split(model, data_info, "train", batch_size)
    if len(dataset) < sample_size:
        raise RuntimeError(f"Training split has {len(dataset)} images, fewer than requested {sample_size}.")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=sample_size, replace=False).tolist()
    manifest = []
    class_counts = {str(i): 0 for i in range(len(data_info["names"]))}
    batches = []
    for start in range(0, sample_size, batch_size):
        selected = indices[start : start + batch_size]
        items = [dataset[int(index)] for index in selected]
        collated = dataset.collate_fn(items)
        batches.append(clone_batch(collated))
        for index in selected:
            sample = dataset[int(index)]
            cls = np.asarray(sample["cls"]).reshape(-1).astype(int).tolist()
            for class_id in cls:
                class_counts[str(class_id)] += 1
            manifest.append({"order": len(manifest), "dataset_index": int(index), "image": dataset.im_files[int(index)]})
    return batches, manifest, class_counts


def forward_raw_head(model: torch.nn.Module, image: torch.Tensor) -> dict[str, Any]:
    """Run the exact model backbone/neck and return Detect raw one-to-many outputs."""
    model = unwrap_model(model)
    layers = model.model
    head = layers[-1]
    x = image
    saved = []
    for module in layers[:-1]:
        if module.f != -1:
            x = saved[module.f] if isinstance(module.f, int) else [x if j == -1 else saved[j] for j in module.f]
        x = module(x)
        saved.append(x if module.i in model.save else None)
    features = [saved[index] for index in head.f]
    return head.forward_head(features, **head.one2many)


def assignment_from_raw(
    criterion: v8DetectionLoss, preds: dict[str, Any], batch: dict[str, Any]
) -> dict[str, Any]:
    """Reproduce the current v8DetectionLoss target preprocessing and TAL call."""
    pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
    pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
    anchor_points, stride_tensor = make_anchors_local(preds["feats"], criterion.stride)
    dtype = pred_scores.dtype
    batch_size = pred_scores.shape[0]
    imgsz = torch.tensor(preds["feats"][0].shape[2:], device=criterion.device, dtype=dtype) * criterion.stride[0]
    targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
    targets = criterion.preprocess(targets.to(criterion.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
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
    # The current loss uses max(sum(target_scores), 1).  Keep the same value as
    # a device tensor so the standalone logit probe has one scalar denominator
    # even for an all-background batch.
    target_scores_sum = torch.maximum(target_scores.sum(), target_scores.new_tensor(1.0))
    return {
        "pred_distri": pred_distri,
        "pred_scores": pred_scores,
        "anchor_points": anchor_points,
        "stride_tensor": stride_tensor,
        "imgsz": imgsz,
        "gt_labels": gt_labels,
        "gt_bboxes": gt_bboxes,
        "mask_gt": mask_gt,
        "pred_bboxes": pred_bboxes,
        "target_bboxes": target_bboxes,
        "target_scores": target_scores,
        "target_scores_sum": target_scores_sum,
        "fg_mask": fg_mask,
        "target_gt_idx": target_gt_idx,
    }


def make_anchors_local(feats: list[torch.Tensor], strides: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Import the project's anchor implementation without duplicating its logic."""
    from ultralytics.utils.tal import make_anchors

    return make_anchors(feats, strides, 0.5)


def fps_rule_config(rule_model: torch.nn.Module) -> dict[str, Any]:
    """Read FPS rule values from the historical FPS checkpoint YAML."""
    config = deepcopy(getattr(rule_model, "yaml", {}).get("fps", {}) or {})
    config.setdefault("variant", "v2")
    return config


def configure_fps_probe(criterion: v8DetectionLoss, config: dict[str, Any]) -> None:
    """Apply only serialized FPS rule values to a probe criterion."""
    criterion.fps_enabled = True
    criterion.fps_variant = str(config.get("variant", "v2")).lower()
    criterion.fps_lambda = float(config["lambda"])
    criterion.fps_min_score = float(config["min_score"])
    criterion.fps_iou_thr = float(config["iou_thr"])
    criterion.fps_safe_region_scale = float(config["safe_region_scale"])
    criterion.fps_per_level_k = int(config["per_level_k"])
    criterion.fps_per_class_k = int(config["per_class_k"])
    criterion.fps_warmup_start = float(config["warmup_start"])
    criterion.fps_warmup_end = float(config["warmup_end"])


def class_name(names: list[str], class_id: int) -> str:
    return names[class_id] if 0 <= class_id < len(names) else f"class_{class_id}"


def finite_float(value: Any) -> float:
    """Convert a scalar to a finite float or NaN for CSV/JSON reporting."""
    value = float(value)
    return value if math.isfinite(value) else float("nan")


def ratio_or_na(numerator: float, denominator: float) -> float | str:
    """Return a ratio or the explicit NA marker required for zero denominators."""
    return numerator / denominator if denominator else "NA"


def report_ratio(value: Any) -> str:
    """Format finite and NA ratio values for Markdown."""
    if isinstance(value, str):
        return value
    return f"{float(value):.6f}" if math.isfinite(float(value)) else "NA"


def run_gradient_probe(
    model: torch.nn.Module,
    rule_model: torch.nn.Module,
    batches: list[dict[str, Any]],
    names: list[str],
    dataset_name: str,
    checkpoint_role: str,
    rule_source: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Probe BCE/FPS logit gradients while keeping detector tensors and assignment fixed."""
    model = unwrap_model(model)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    criterion = v8DetectionLoss(model)
    rule_criterion = v8DetectionLoss(model)
    configure_fps_probe(rule_criterion, fps_rule_config(rule_model))
    fps_cfg = fps_rule_config(rule_model)
    nc = len(names)
    stats = {
        str(c): {
            "gt_count": 0,
            "tal_positive_count": 0,
            "target_score_sum": 0.0,
            "fps_selected_count": 0,
            "selected_scores": [],
            "selected_levels": [0, 0, 0],
            "fps_grad_positive_sum": 0.0,
            "fps_grad_negative_sum": 0.0,
            "fps_grad_positive_count": 0,
            "fps_grad_negative_count": 0,
            "bce_u": 0.0,
            "bce_d": 0.0,
            "fps_images_with_selection": set(),
        }
        for c in range(nc)
    }
    total_images = 0
    total_target_score_sum = 0.0
    total_fps_selected = 0
    total_fps_candidates = 0
    total_target_score_entries = 0
    level_sizes_seen = None
    batch_rows = []
    image_offset = 0
    selected_images_any = set()
    for batch_number, original_batch in enumerate(batches):
        batch = {key: value.to(criterion.device) if isinstance(value, torch.Tensor) else value for key, value in original_batch.items()}
        image = batch["img"].float() / 255.0
        with torch.no_grad():
            preds = forward_raw_head(model, image)
            assignment = assignment_from_raw(criterion, preds, batch)
            rule_candidate, p_max, pred_class, max_iou = rule_criterion._fps_candidate_mask(
                assignment["pred_scores"],
                assignment["pred_bboxes"],
                assignment["anchor_points"],
                assignment["stride_tensor"],
                assignment["gt_bboxes"],
                assignment["mask_gt"],
                assignment["fg_mask"],
            )
            level_sizes = [int(feat.shape[2] * feat.shape[3]) for feat in preds["feats"]]
            selected_batch, selected_anchor, selected_class, selected_score = rule_criterion._fps_select_indices(
                rule_candidate, p_max, pred_class, level_sizes
            )
        if level_sizes_seen is None:
            level_sizes_seen = level_sizes
        elif level_sizes_seen != level_sizes:
            raise RuntimeError(f"Inconsistent feature level sizes: {level_sizes_seen} vs {level_sizes}.")

        batch_size = int(assignment["pred_scores"].shape[0])
        total_images += batch_size
        target_scores = assignment["target_scores"].float()
        target_scores_sum = float(assignment["target_scores_sum"].detach().cpu())
        total_target_score_sum += target_scores_sum
        total_target_score_entries += int(target_scores.numel())
        valid_gt = assignment["mask_gt"].squeeze(-1).bool()
        labels = assignment["gt_labels"].squeeze(-1).long()
        for c in range(nc):
            key = str(c)
            stats[key]["gt_count"] += int(((labels == c) & valid_gt).sum().item())
            if labels.shape[1]:
                assigned_labels = labels.gather(
                    1, assignment["target_gt_idx"].clamp_min(0).clamp_max(labels.shape[1] - 1)
                )
                stats[key]["tal_positive_count"] += int(
                    (assignment["fg_mask"] & assigned_labels.eq(c)).sum().item()
                )
            stats[key]["target_score_sum"] += float(target_scores[..., c].sum().detach().cpu())

        candidate_count = int(rule_candidate.sum().item())
        total_fps_candidates += candidate_count
        total_fps_selected += int(selected_batch.numel())
        selected_images_any.update(image_offset + int(i) for i in selected_batch.detach().cpu().tolist())
        selected_by_image = set(selected_batch.detach().cpu().tolist())
        for c in range(nc):
            key = str(c)
            values = selected_score[selected_class == c].detach().cpu().tolist()
            stats[key]["fps_selected_count"] += len(values)
            stats[key]["selected_scores"].extend(values)
            stats[key]["fps_images_with_selection"].update(
                image_offset + int(i) for i in selected_batch[selected_class == c].detach().cpu().tolist()
            )
        for level_id, level_size in enumerate(level_sizes):
            start = sum(level_sizes[:level_id])
            end = start + level_size
            mask = (selected_anchor >= start) & (selected_anchor < end)
            for class_id in range(nc):
                stats[str(class_id)]["selected_levels"][level_id] += int(
                    (mask & selected_class.eq(class_id)).sum().item()
                )

        logits_bce = assignment["pred_scores"].detach().float().clone().requires_grad_(True)
        bce_raw = F.binary_cross_entropy_with_logits(logits_bce, target_scores, reduction="none").sum() / assignment[
            "target_scores_sum"
        ].float()
        cls_gain = float(getattr(criterion.hyp, "cls", 0.5))
        common_scale = float(batch_size)
        g_bce = torch.autograd.grad(bce_raw * cls_gain * common_scale, logits_bce)[0]

        if selected_batch.numel():
            logits_fps = assignment["pred_scores"].detach().float().clone().requires_grad_(True)
            selected_logits = logits_fps[selected_batch, selected_anchor, selected_class]
            tau = float(rule_criterion.fps_min_score)
            if rule_criterion.fps_variant == "v2":
                loss_fps = F.relu(selected_logits.sigmoid() - tau).square().mean()
            elif rule_criterion.fps_variant == "v3":
                target = torch.full_like(selected_logits, tau)
                bce_tau = F.binary_cross_entropy_with_logits(selected_logits, target, reduction="none")
                tau_tensor = selected_logits.new_tensor(tau)
                entropy_tau = -(
                    tau_tensor * torch.log(tau_tensor.clamp_min(1e-6))
                    + (1.0 - tau_tensor) * torch.log((1.0 - tau_tensor).clamp_min(1e-6))
                )
                loss_fps = (bce_tau - entropy_tau).clamp_min(0.0).mean()
            else:
                raise RuntimeError(f"Unsupported historical FPS variant for probe: {rule_criterion.fps_variant}")
            fps_weighted = loss_fps * float(rule_criterion.fps_lambda) * cls_gain * common_scale
            g_fps = torch.autograd.grad(fps_weighted, logits_fps)[0]
        else:
            g_fps = torch.zeros_like(assignment["pred_scores"], dtype=torch.float32)

        for c in range(nc):
            key = str(c)
            bce_class = g_bce[..., c]
            fps_class = g_fps[..., c]
            stats[key]["bce_u"] += float((-bce_class).clamp_min(0).sum().detach().cpu())
            stats[key]["bce_d"] += float(bce_class.clamp_min(0).sum().detach().cpu())
            stats[key]["fps_grad_positive_sum"] += float(fps_class.clamp_min(0).sum().detach().cpu())
            stats[key]["fps_grad_negative_sum"] += float((-fps_class).clamp_min(0).sum().detach().cpu())
            stats[key]["fps_grad_positive_count"] += int((fps_class > 0).sum().item())
            stats[key]["fps_grad_negative_count"] += int((fps_class < 0).sum().item())

        batch_rows.append(
            {
                "dataset": dataset_name,
                "checkpoint_role": checkpoint_role,
                "rule_source": rule_source,
                "batch": batch_number,
                "images": batch_size,
                "target_scores_sum": target_scores_sum,
                "fps_candidate_count": candidate_count,
                "fps_selected_count": int(selected_batch.numel()),
                "fps_variant": rule_criterion.fps_variant,
                "fps_lambda": float(rule_criterion.fps_lambda),
                "fps_warmup_factor": 1.0,
                "cls_gain": cls_gain,
                "common_loss_batch_scale": common_scale,
                "prediction_dtype": str(assignment["pred_scores"].dtype),
                "model_eval": not model.training,
            }
        )
        image_offset += batch_size

    gradient_rows = []
    class_rows = []
    for c, name in enumerate(names):
        key = str(c)
        item = stats[key]
        u, d, f = item["bce_u"], item["bce_d"], item["fps_grad_positive_sum"]
        class_rows.append(
            {
                "dataset": dataset_name,
                "checkpoint_role": checkpoint_role,
                "rule_source": rule_source,
                "class_id": c,
                "class_name": name,
                "gt_count_scope": "fixed_train_sample_128",
                "gt_count": item["gt_count"],
                "tal_positive_count": item["tal_positive_count"],
                "target_scores_sum": item["target_score_sum"],
                "fps_selected_count": item["fps_selected_count"],
                "fps_selected_score_median": float(np.median(item["selected_scores"])) if item["selected_scores"] else float("nan"),
                "fps_selected_score_p90": float(np.percentile(item["selected_scores"], 90)) if item["selected_scores"] else float("nan"),
                "fps_selected_P3": item["selected_levels"][0],
                "fps_selected_P4": item["selected_levels"][1],
                "fps_selected_P5": item["selected_levels"][2],
                "fps_images_without_selection_ratio": 1.0 - len(item["fps_images_with_selection"]) / max(total_images, 1),
                "fps_images_without_any_selection_ratio": 1.0 - len(selected_images_any) / max(total_images, 1),
                "total_images": total_images,
                "fps_candidate_total": total_fps_candidates,
                "fps_selected_total": total_fps_selected,
                "fps_rule_variant": rule_criterion.fps_variant,
                "fps_lambda": float(rule_criterion.fps_lambda),
                "fps_fully_enabled_factor": 1.0,
            }
        )
        gradient_rows.append(
            {
                "dataset": dataset_name,
                "checkpoint_role": checkpoint_role,
                "rule_source": rule_source,
                "class_id": c,
                "class_name": name,
                "U_BCE_raise_logit": u,
                "D_BCE_lower_logit": d,
                "F_FPS_lower_logit": f,
                "BCE_D_over_U": ratio_or_na(d, u),
                "FPS_F_over_U": ratio_or_na(f, u),
                "FPS_F_over_D": ratio_or_na(f, d),
                "FPS_negative_gradient_raise_logit": item["fps_grad_negative_sum"],
                "FPS_positive_gradient_count": item["fps_grad_positive_count"],
                "FPS_negative_gradient_count": item["fps_grad_negative_count"],
                "target_scores_sum_all_classes": total_target_score_sum,
                "target_score_entries": total_target_score_entries,
            }
        )
    return class_rows, gradient_rows, batch_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows with a stable union of columns."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_standard_val(
    yolo: YOLO, data_yaml: Path, output_dir: Path, key: str, device: str, batch: int, imgsz: int, workers: int
) -> dict[str, Any]:
    """Run one standard validation evaluation; never invoke the test split."""
    metrics = yolo.val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        batch=batch,
        conf=0.001,
        iou=0.70,
        max_det=300,
        augment=False,
        half=False,
        device=device,
        workers=workers,
        plots=False,
        verbose=False,
        project=str(output_dir / "val_runs"),
        name=key,
        exist_ok=True,
        save_json=False,
    )
    box = metrics.box
    result = {
        "dataset": key.split("_")[0],
        "checkpoint": key,
        "split": "val",
        "imgsz": imgsz,
        "batch": batch,
        "conf": 0.001,
        "iou": 0.70,
        "max_det": 300,
        "augment": False,
        "half": False,
        "P": float(box.mp),
        "R": float(box.mr),
        "AP50": float(box.map50),
        "mAP50-95": float(box.map),
        "class": [],
    }
    names = names_as_list(metrics.names)
    for class_id, name in enumerate(names):
        p, r, ap50, ap = box.class_result(class_id)
        result["class"].append(
            {
                "class_id": class_id,
                "class_name": name,
                "P": finite_float(p),
                "R": finite_float(r),
                "AP50": finite_float(ap50),
                "AP50-95": finite_float(ap),
            }
        )
    return result


def load_model(weights: Path, device: str) -> tuple[YOLO, torch.nn.Module]:
    """Load a checkpoint and freeze it for diagnostics."""
    yolo = YOLO(str(weights))
    model = unwrap_model(yolo.model)
    torch_device = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
    model.to(torch_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return yolo, model


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    write_csv(path, rows)


def load_completed_val_results(path: Path) -> list[dict[str, Any]] | None:
    """Reuse a complete four-checkpoint val result file after an interrupted report step."""
    if not path.exists():
        return None
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    aliases = {
        "urpc2021_baseline_exp150": "urpc_baseline_exp150",
        "urpc2021_fps_exp151": "urpc_fps_exp151",
    }
    for item in values if isinstance(values, list) else []:
        item["checkpoint"] = aliases.get(item.get("checkpoint"), item.get("checkpoint"))
    required = {"duo_baseline_exp109", "duo_fps_exp126", "urpc_baseline_exp150", "urpc_fps_exp151"}
    if not isinstance(values, list) or {item.get("checkpoint") for item in values} != required:
        return None
    return values


def report_markdown(
    path: Path,
    metadata: list[dict[str, Any]],
    config_comparison: list[dict[str, Any]],
    val_results: list[dict[str, Any]],
    class_rows: list[dict[str, Any]],
    gradient_rows: list[dict[str, Any]],
    sample_counts: dict[str, dict[str, int]],
    commands: str,
) -> None:
    """Write a concise evidence-focused report."""
    lines = [
        "# FPS 类别机制核对报告",
        "",
        "本报告是固定 checkpoint 的 val 与训练集 128 张样本梯度探测；不重训、不更新权重、不运行 test。",
        "梯度探测把 TAL 分配、软 target_scores 和 FPS 候选选择固定，只对独立分类 logits 求梯度，不能还原完整训练过程。",
        "",
        "## 1. 历史证据与可复现性",
        "",
        "- 当前代码中 FPS 规则来自 `ultralytics/utils/loss.py`；FPS-v2 为 `relu(sigmoid(logit)-min_score)^2` 的候选均值，FPS-v3 为另一条 BCE/熵分支。",
        "- 四个 checkpoint 的 git 提交信息未嵌入；exp126/151 的 checkpoint YAML 未显式保存 `variant`，当前代码对缺失值默认 v2。因此以下重放标记为“当前规则 v2 探测”，不是历史训练全过程复现。",
        "- FPS 的 warmup 在本探测中固定为 fully-enabled factor=1.0；这与训练前期 warmup 不同。",
        "",
        "### checkpoint / 配置摘要",
        "",
        "|数据集|实验|FPS|模型 YAML|FPS 参数证据|历史 best 结果来源|",
        "|---|---|---:|---|---|---|",
    ]
    for item in metadata:
        fps = item["fps"]
        result = item.get("historical_best_results") or {}
        row = result.get("row", {})
        map_key = next((k for k in row if "mAP50-95" in k), None)
        lines.append(
            f"|{item['dataset']}|{item['experiment']}|{'是' if fps.get('enabled') else '否'}|"
            f"{item.get('checkpoint_yaml_file')}|{item['fps_variant_evidence']}|"
            f"results.csv {map_key}={row.get(map_key, 'NA') if map_key else 'NA'}|"
        )
    lines += ["", "### baseline/FPS 配置差异", ""]
    for item in config_comparison:
        lines.append(f"- **{item['dataset']}**：args 差异 `{json.dumps(item['args_differences'], ensure_ascii=False) or '无'}`；split 差异 `{json.dumps(item['split_differences'], ensure_ascii=False) or '无'}`。")
    lines += ["", "### checkpoint 中可确认的 FPS 参数", ""]
    for item in metadata:
        if item["fps"].get("enabled"):
            fps = item["fps"]
            lines.append(
                f"- {item['experiment']}: variant={item['fps_variant_evidence']}, lambda={fps.get('lambda')}, "
                f"min_score={fps.get('min_score')}, iou_thr={fps.get('iou_thr')}, "
                f"safe_region_scale={fps.get('safe_region_scale')}, per_level_k={fps.get('per_level_k')}, "
                f"per_class_k={fps.get('per_class_k')}, warmup=[{fps.get('warmup_start')}, {fps.get('warmup_end')}]."
            )
    lines += ["", "## 2. val 分类别结果", "", "|数据集|类别|baseline AP50|FPS AP50|Δ pp|baseline AP50–95|FPS AP50–95|Δ pp|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for dataset in ("DUO", "URPC2021"):
        base = next(x for x in val_results if x["checkpoint"] == ("duo_baseline_exp109" if dataset == "DUO" else "urpc_baseline_exp150"))
        fps = next(x for x in val_results if x["checkpoint"] == ("duo_fps_exp126" if dataset == "DUO" else "urpc_fps_exp151"))
        for base_class, fps_class in zip(base["class"], fps["class"]):
            lines.append(
                f"|{dataset}|{base_class['class_name']}|{base_class['AP50']:.6f}|{fps_class['AP50']:.6f}|"
                f"{(fps_class['AP50']-base_class['AP50'])*100:+.3f}|{base_class['AP50-95']:.6f}|"
                f"{fps_class['AP50-95']:.6f}|{(fps_class['AP50-95']-base_class['AP50-95'])*100:+.3f}|"
            )
    lines += ["", "整体 val："]
    for result in val_results:
        lines.append(f"- {result['checkpoint']}: P={result['P']:.6f}, R={result['R']:.6f}, AP50={result['AP50']:.6f}, mAP50–95={result['mAP50-95']:.6f}。")
    lines += ["", "## 3. 固定训练样本与梯度口径", "", "- 每个数据集使用 seed=42 从实际 train split 均匀抽取 128 张；baseline/FPS 共享同一清单、顺序、imgsz=640 和 batch=16。", "- 模型保持 eval，参数 `requires_grad=False`；探测只对独立 raw classification logits 求梯度。", "- `g_BCE` 包含当前代码的 target_scores_sum 归一化、cls gain 和 loss 返回时的 batch_size 公共缩放。`g_FPS` 包含当前规则的候选均值、lambda、cls gain、同一公共缩放；warmup 固定为 1。", "- F/U 是 FPS 额外降低 logit 的正梯度总量与 BCE 提高 logit 的负梯度总量；分母为零保留 NA。", ""]
    for dataset, counts in sample_counts.items():
        lines.append(f"- {dataset} 样本 GT 数：{counts}。")
    lines += ["", "## 4. 判断", "", "- 不能仅凭 FPS 选中数量判断抑制强度；当前实现对选中项取均值，报告同时给出 lambda、候选/选中数量和梯度量。", "- `FPS_negative_gradient_raise_logit` 若为 0，说明该探测中 FPS 没有提高分类 logit 的梯度；若非 0，只能说明当前候选/公式下存在该方向梯度，不能推断训练全过程。"]
    for dataset in ("DUO", "URPC2021"):
        rows = [x for x in gradient_rows if x["dataset"] == dataset]
        lines.append(f"- **{dataset}** 类别梯度对照见 `fps_gradient_probe.csv`；需与上面的 AP 差值并排读取，不把相关性当成因果。")
        for row in rows:
            lines.append(f"  - {row['checkpoint_role']} / {row['class_name']}: F/U={report_ratio(row['FPS_F_over_U'])}, F/D={report_ratio(row['FPS_F_over_D'])}。")
    lines += ["", "## 5. 对用户问题的直接回答", "", "1. URPC 的退化/受益类别以 val 分类表为准；梯度表检查其是否同时有较高 F/U 或较弱 U，但这只能是固定 checkpoint 的关联证据。", "2. 若某退化类 F/U 高且 U 弱，可支持‘该类更容易受到额外抑制’这一候选解释；不能单独证明因果。", "3. 若 baseline 反事实探测也出现相同 F/U 结构，现象更像数据/规则层面的共同现象；若只有 FPS checkpoint 出现，则可能与训练后分数分布变化有关。", "4. DUO 若同样存在高 F/U 但 AP 上升，则该统计量不能简单作为 URPC 失败原因。", "5. 是否值得训练‘按类别调整 FPS’：只有当退化类别、F/U、弱正向监督三者在两个 checkpoint 角色及数据集间呈稳定且不被 DUO 反例推翻的模式时，才有理由做受控训练；本报告不设拍脑袋阈值，不自动启动该实验。", "", "## 6. 运行命令", "", "```powershell", commands, "```", "", "## 输出文件", "", "- `fps_class_metrics.csv`：类别 GT、TAL 正样本、FPS 候选/选中、分层、分数分位数。", "- `fps_gradient_probe.csv`：U、D、F、比值及 FPS 反向梯度方向。", "- `val_metrics.json`：四次标准 val 的整体及分类别 AP。", "- `historical_metadata.json`：args、checkpoint YAML、split 路径、历史 results.csv 摘要。", "- `sample_manifest.csv`：两套 128 张固定训练样本清单。", "- `batch_probe.csv`：逐 batch 归一化分母、候选与选中数量、实际 dtype 和评分系数。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0", help="CUDA device such as 0, 1, or cpu")
    parser.add_argument("--out", default="runs/diagnostics/fps_class_gradient_audit", help="Output directory")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--sample-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    output_dir = (ROOT / args.out).resolve() if not Path(args.out).is_absolute() else Path(args.out).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = []
    config_models = {}
    for spec in EXPERIMENTS:
        weights = spec["run_dir"] / "weights" / "best.pt"
        if not weights.exists():
            raise FileNotFoundError(weights)
        yolo, model = load_model(weights, args.device)
        metadata.append(historical_metadata(spec, model))
        config_models[spec["exp"]] = (yolo, model)
    write_json(output_dir / "historical_metadata.json", metadata)
    write_json(output_dir / "config_comparison.json", compare_configs(metadata))

    data_cache = {}
    sample_cache = {}
    sample_counts = {}
    manifest_rows = []
    for dataset in ("DUO", "URPC2021"):
        item = next(x for x in metadata if x["dataset"] == dataset and x["role"] == "baseline")
        data_info = check_det_dataset(item["data_yaml"], autodownload=False)
        data_cache[dataset] = data_info
        _, baseline_model = config_models["exp109" if dataset == "DUO" else "exp150"]
        batches, manifest, counts = build_fixed_train_batches(
            baseline_model, data_info, args.batch, args.sample_size, args.seed
        )
        sample_cache[dataset] = batches
        sample_counts[dataset] = {class_name(names_as_list(data_info["names"]), int(k)): v for k, v in counts.items()}
        manifest_rows.extend({"dataset": dataset, **row} for row in manifest)
    write_manifest(output_dir / "sample_manifest.csv", manifest_rows)

    val_results = load_completed_val_results(output_dir / "val_metrics.json") or []
    probe_class_rows = []
    probe_gradient_rows = []
    probe_batch_rows = []
    for spec in EXPERIMENTS:
        dataset_prefix = "duo" if spec["dataset"] == "DUO" else "urpc"
        key = f"{dataset_prefix}_{spec['role']}_{spec['exp']}"
        yolo, model = config_models[spec["exp"]]
        if not any(item.get("checkpoint") == key for item in val_results):
            val_results.append(
                run_standard_val(
                    yolo,
                    Path(next(x for x in metadata if x["experiment"] == spec["exp"])["data_yaml"]),
                    output_dir,
                    key,
                    args.device,
                    args.batch,
                    args.imgsz,
                    args.workers,
                )
            )
            write_json(output_dir / "val_metrics_partial.json", val_results)
        dataset = spec["dataset"]
        rule_exp = "exp126" if dataset == "DUO" else "exp151"
        _, rule_model = config_models[rule_exp]
        names = names_as_list(data_cache[dataset]["names"])
        class_rows, gradient_rows, batch_rows = run_gradient_probe(
            model,
            rule_model,
            sample_cache[dataset],
            names,
            dataset,
            spec["role"],
            rule_exp,
        )
        probe_class_rows.extend(class_rows)
        probe_gradient_rows.extend(gradient_rows)
        probe_batch_rows.extend(batch_rows)
        del yolo
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json(output_dir / "val_metrics.json", val_results)
    val_by_checkpoint = {item["checkpoint"]: item for item in val_results}
    baseline_keys = {"DUO": "duo_baseline_exp109", "URPC2021": "urpc_baseline_exp150"}
    for row in probe_class_rows:
        checkpoint = (
            "duo_baseline_exp109" if row["dataset"] == "DUO" and row["checkpoint_role"] == "baseline" else
            "duo_fps_exp126" if row["dataset"] == "DUO" else
            "urpc_baseline_exp150" if row["checkpoint_role"] == "baseline" else
            "urpc_fps_exp151"
        )
        result = val_by_checkpoint[checkpoint]
        class_metric = result["class"][int(row["class_id"])]
        baseline_result = val_by_checkpoint[baseline_keys[row["dataset"]]]
        baseline_metric = baseline_result["class"][int(row["class_id"])]
        row.update(
            {
                "val_AP50": class_metric["AP50"],
                "val_AP50_95": class_metric["AP50-95"],
                "val_AP50_delta_vs_baseline_pp": (class_metric["AP50"] - baseline_metric["AP50"]) * 100,
                "val_AP50_95_delta_vs_baseline_pp": (class_metric["AP50-95"] - baseline_metric["AP50-95"]) * 100,
            }
        )
    write_csv(output_dir / "fps_class_metrics.csv", probe_class_rows)
    write_csv(output_dir / "fps_gradient_probe.csv", probe_gradient_rows)
    write_csv(output_dir / "batch_probe.csv", probe_batch_rows)
    commands = (
        "python tools/audit_fps_class_gradient.py --device 0 "
        "--out runs/diagnostics/fps_class_gradient_audit --batch 16 --imgsz 640 --workers 8 --sample-size 128 --seed 42"
    )
    report_markdown(
        output_dir / "fps_report.md",
        metadata,
        compare_configs(metadata),
        val_results,
        probe_class_rows,
        probe_gradient_rows,
        sample_counts,
        commands,
    )
    print(f"FPS audit complete: {output_dir}")


if __name__ == "__main__":
    main()
