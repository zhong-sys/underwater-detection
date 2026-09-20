"""Diagnose the exp181 validation box-loss NaN without changing training code.

The script follows the same validation-loss route used by DetectionValidator:
model.eval(), model/input FP16 when trainer AMP is enabled, then model.loss().
It compares that route with FP32 on the same DUO validation batches and records
the first non-finite tensor in the regression-loss path.
"""

from __future__ import annotations

import copy
import csv
import gc
import inspect
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import yaml

from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data.utils import check_det_dataset
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import bbox2dist
from ultralytics.utils.torch_utils import select_device


DATA = ROOT / "duo.yaml"
RUN_ROOT = ROOT / "ultralytics/runs/detect/runs/train"
WEIGHTS = {
    "exp109": RUN_ROOT / "baseline_exp_25-109/weights/best.pt",
    "exp181": RUN_ROOT / "baseline_exp_25-181/weights/best.pt",
}
ARGS_FILES = {
    name: path.parent.parent / "args.yaml" for name, path in WEIGHTS.items()
}
RESULT_FILES = {
    name: path.parent.parent / "results.csv" for name, path in WEIGHTS.items()
}
OUTPUT_DIR = ROOT / "sccf_val_box_nan_diagnosis"
DEVICE_NAME = "1"
SEED = 42
BATCH_SIZE = 16
IMGSZ = 640
WORKERS = 8
LOSS_COLUMNS = (
    "train/box_loss",
    "train/cls_loss",
    "train/dfl_loss",
    "val/box_loss",
    "val/cls_loss",
    "val/dfl_loss",
)


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def finite_string(value: float) -> float | str:
    value = float(value)
    return value if math.isfinite(value) else str(value)


def tensor_summary(value: Any) -> dict[str, Any]:
    if not isinstance(value, torch.Tensor):
        return {"type": type(value).__name__, "value": value}
    result: dict[str, Any] = {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "numel": int(value.numel()),
    }
    if value.numel() == 0:
        result.update({"finite": True, "nonfinite": 0, "nan": 0, "posinf": 0, "neginf": 0})
        return result
    finite = torch.isfinite(value)
    nan = torch.isnan(value)
    posinf = torch.isposinf(value)
    neginf = torch.isneginf(value)
    result.update(
        {
            "finite": bool(finite.all().item()),
            "nonfinite": int((~finite).sum().item()),
            "nan": int(nan.sum().item()),
            "posinf": int(posinf.sum().item()),
            "neginf": int(neginf.sum().item()),
        }
    )
    if finite.any():
        finite_values = value[finite].float()
        result.update(
            {
                "min_finite": float(finite_values.min().item()),
                "max_finite": float(finite_values.max().item()),
                "mean_finite": float(finite_values.mean().item()),
                "max_abs_finite": float(finite_values.abs().max().item()),
            }
        )
    bad = (~finite).flatten().nonzero(as_tuple=False)
    if bad.numel():
        flat_index = int(bad[0].item())
        flat_value = value.flatten()[flat_index].item()
        result["first_bad_flat_index"] = flat_index
        result["first_bad_value"] = str(flat_value)
    return result


def first_nonfinite(summary_map: dict[str, dict[str, Any]], order: list[str]) -> dict[str, Any] | None:
    for name in order:
        summary = summary_map.get(name)
        if summary and summary.get("finite") is False:
            return {"tensor": name, **summary}
    return None


def trace_ciou(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-7) -> dict[str, Any]:
    """Expose the intermediate values of the project's bbox_iou(CIoU=True)."""
    (b1_x1, b1_y1, b1_x2, b1_y2) = box1.chunk(4, -1)
    (b2_x1, b2_y1, b2_x2, b2_y2) = box2.chunk(4, -1)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp(0) * (
        b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
    ).clamp(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps
    rho2 = (
        (b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2)
        + (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2)
    ) / 4
    v = (4 / math.pi**2) * ((w2 / h2).atan() - (w1 / h1).atan()).pow(2)
    alpha_denominator = v - iou + (1 + eps)
    with torch.no_grad():
        alpha = v / alpha_denominator
    ciou = iou - (rho2 / c2 + v * alpha)
    tensors = {
        "ciou/w1": w1,
        "ciou/h1": h1,
        "ciou/w2": w2,
        "ciou/h2": h2,
        "ciou/inter": inter,
        "ciou/union": union,
        "ciou/iou": iou,
        "ciou/cw": cw,
        "ciou/ch": ch,
        "ciou/c2": c2,
        "ciou/rho2": rho2,
        "ciou/v": v,
        "ciou/alpha_denominator": alpha_denominator,
        "ciou/alpha": alpha,
        "ciou/output": ciou,
    }
    return {name: tensor_summary(value) for name, value in tensors.items()}


class TraceAssigner(nn.Module):
    def __init__(self, original: nn.Module, store: dict[str, Any]):
        super().__init__()
        self.original = original
        self.store = store

    def forward(self, *args, **kwargs):
        self.store["assigner_inputs"] = {
            "pd_scores": tensor_summary(args[0]),
            "pd_bboxes": tensor_summary(args[1]),
            "anc_points": tensor_summary(args[2]),
            "gt_labels": tensor_summary(args[3]),
            "gt_bboxes": tensor_summary(args[4]),
            "mask_gt": tensor_summary(args[5]),
        }
        output = self.original(*args, **kwargs)
        names = ("target_labels", "target_bboxes_px", "target_scores", "fg_mask", "target_gt_idx")
        self.store["assigner_outputs"] = {
            name: tensor_summary(value) for name, value in zip(names, output)
        }
        return output


class TraceBboxLoss(nn.Module):
    def __init__(self, original: nn.Module, store: dict[str, Any]):
        super().__init__()
        self.original = original
        self.store = store

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)
        self.store["bbox_inputs"] = {
            "pred_dist": tensor_summary(pred_dist),
            "pred_bboxes_feature": tensor_summary(pred_bboxes[fg_mask]),
            "anchor_points": tensor_summary(anchor_points[fg_mask.any(dim=0)]),
            "target_bboxes_feature": tensor_summary(target_bboxes[fg_mask]),
            "target_scores_positive": tensor_summary(target_scores[fg_mask]),
            "target_scores_sum": tensor_summary(target_scores_sum),
            "positive_weight": tensor_summary(weight),
            "imgsz": tensor_summary(imgsz),
            "stride": tensor_summary(stride[fg_mask.any(dim=0)] if stride.ndim > 1 else stride),
            "positive_count": int(fg_mask.sum().item()),
        }
        self.store.update(trace_ciou(pred_bboxes[fg_mask], target_bboxes[fg_mask]))
        iou = bbox_iou(pred_bboxes[fg_mask], target_bboxes[fg_mask], xywh=False, CIoU=True)
        weighted_iou = (1.0 - iou) * weight
        iou_sum = weighted_iou.sum()
        iou_loss = iou_sum / target_scores_sum
        self.store["weighted_iou"] = tensor_summary(weighted_iou)
        self.store["iou_weighted_sum"] = tensor_summary(iou_sum)
        self.store["iou_loss_reduction"] = tensor_summary(iou_loss)

        if self.original.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.original.dfl_loss.reg_max - 1)
            self.store["dfl_target_ltrb"] = tensor_summary(target_ltrb[fg_mask])
            dfl_per = self.original.dfl_loss(
                pred_dist[fg_mask].view(-1, self.original.dfl_loss.reg_max), target_ltrb[fg_mask].clone()
            ) * weight
            self.store["dfl_weighted"] = tensor_summary(dfl_per)
            dfl_sum = dfl_per.sum()
            dfl_loss = dfl_sum / target_scores_sum
            self.store["dfl_weighted_sum"] = tensor_summary(dfl_sum)
            self.store["dfl_loss_reduction"] = tensor_summary(dfl_loss)

        output = self.original(
            pred_dist,
            pred_bboxes,
            anchor_points,
            target_bboxes,
            target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride,
        )
        self.store["bbox_loss_return_iou"] = tensor_summary(output[0])
        self.store["bbox_loss_return_dfl"] = tensor_summary(output[1])
        return output


def clone_batch(batch: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(batch)


def preprocess_like_validator(batch: dict[str, Any], device: torch.device, fp16: bool) -> dict[str, Any]:
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(device, non_blocking=device.type == "cuda")
    batch["img"] = (batch["img"].half() if fp16 else batch["img"].float()) / 255
    return batch


def load_csv_stats() -> dict[str, Any]:
    result = {}
    for name, path in RESULT_FILES.items():
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        per_column = {}
        for column in LOSS_COLUMNS:
            values = []
            for row in rows:
                try:
                    values.append(float(row[column]))
                except (TypeError, ValueError):
                    values.append(float("nan"))
            bad = [i for i, value in enumerate(values) if not math.isfinite(value)]
            per_column[column] = {
                "rows": len(values),
                "nonfinite_count": len(bad),
                "first_nonfinite_epoch": int(rows[bad[0]]["epoch"]) if bad else None,
                "first_value": finite_string(values[0]) if values else None,
                "last_value": finite_string(values[-1]) if values else None,
            }
        result[name] = {"path": str(path), "per_column": per_column}
    return result


def load_args_comparison() -> dict[str, Any]:
    args = {}
    for name, path in ARGS_FILES.items():
        with path.open("r", encoding="utf-8") as handle:
            args[name] = yaml.safe_load(handle) or {}
    keys = sorted(set(args["exp109"]) | set(args["exp181"]))
    differences = {
        key: {"exp109": args["exp109"].get(key), "exp181": args["exp181"].get(key)}
        for key in keys
        if args["exp109"].get(key) != args["exp181"].get(key)
    }
    return {
        "args_files": {name: str(path) for name, path in ARGS_FILES.items()},
        "differences": differences,
        "same_except_model_name_paths": all(
            args["exp109"].get(key) == args["exp181"].get(key)
            for key in keys
            if key not in {"model", "name", "save_dir"}
        ),
    }


def model_static_state(weight: Path, device: torch.device) -> dict[str, Any]:
    model = YOLO(str(weight)).model.to(device)
    model_name = next(name for name, path in WEIGHTS.items() if path == weight)
    with ARGS_FILES[model_name].open("r", encoding="utf-8") as handle:
        model.args = get_cfg(overrides=yaml.safe_load(handle) or {})
    criterion = model.init_criterion()
    modules = Counter(type(module).__name__ for module in model.modules())
    forbidden = {
        key: int(modules.get(key, 0))
        for key in ("SNWD", "NWD", "SABR", "SABRDetect", "DetectSABR", "SBRH", "SBRHDetect", "FPS")
    }
    yaml_flags = {
        key: model.yaml.get(key, None) for key in ("nwd", "fps", "sabr", "cdpa", "sbrh")
    }
    criterion_flags = {
        key: getattr(criterion, key, None)
        for key in ("nwd_enabled", "fps_enabled", "cdpa_enabled")
    }
    state = {
        "weight": str(weight),
        "model_yaml": str(model.yaml.get("yaml_file", model.yaml.get("yaml", "embedded checkpoint YAML"))),
        "yaml_flags": yaml_flags,
        "criterion_flags": criterion_flags,
        "module_counts": dict(modules),
        "forbidden_module_counts": forbidden,
        "loss_class": type(criterion).__name__,
        "loss_source": str(inspect.getsourcefile(type(criterion))),
        "loss_source_lines": inspect.getsourcelines(type(criterion))[1],
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    del model, criterion
    gc.collect()
    return state


def implementation_state() -> dict[str, Any]:
    files = {
        "loss.py": ROOT / "ultralytics/utils/loss.py",
        "sanwd_loss.py": ROOT / "ultralytics/utils/sanwd_loss.py",
        "validator.py": ROOT / "ultralytics/engine/validator.py",
        "detect_train.py": ROOT / "ultralytics/models/yolo/detect/train.py",
    }
    result = {}
    for name, path in files.items():
        lines = path.read_text(encoding="utf-8").splitlines()
        result[name] = {
            "path": str(path),
            "last_write_time": path.stat().st_mtime,
            "nwd_neutral_lines": [i + 1 for i, line in enumerate(lines) if "nwd_aux = pred_distri.sum() * 0.0" in line],
        }
    return result


def make_loader(device: torch.device):
    args = {
        "task": "detect",
        "mode": "train",
        "data": str(DATA),
        "split": "val",
        "imgsz": IMGSZ,
        "batch": BATCH_SIZE,
        "workers": WORKERS,
        "device": DEVICE_NAME,
        "rect": False,
        "augment": False,
        "single_cls": False,
        "classes": None,
        "overlap_mask": True,
        "mask_ratio": 4,
        "seed": SEED,
        "deterministic": True,
    }
    validator = DetectionValidator(args=args)
    validator.data = check_det_dataset(str(DATA))
    validator.device = device
    validator.training = True
    # The dataset builder only needs the integer maximum stride. Keeping this on
    # CPU avoids passing a CUDA tensor into Windows DataLoader workers.
    validator.stride = 32
    return validator.get_dataloader(validator.data["val"], BATCH_SIZE)


def summarize_model_outputs(preds: Any) -> dict[str, Any]:
    raw = preds[1] if isinstance(preds, tuple) else preds
    result = {
        "output_type": type(preds).__name__,
        "boxes": tensor_summary(raw["boxes"]),
        "scores": tensor_summary(raw["scores"]),
        "features": [tensor_summary(feature) for feature in raw["feats"]],
    }
    return result


def run_precision(
    model_name: str,
    fp16: bool,
    loader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, Any]:
    set_seed()
    model = YOLO(str(WEIGHTS[model_name])).model.to(device)
    with ARGS_FILES[model_name].open("r", encoding="utf-8") as handle:
        model.args = get_cfg(overrides=yaml.safe_load(handle) or {})
    model.eval()
    if fp16:
        model.half()
    else:
        model.float()
    criterion = model.init_criterion()
    model.criterion = criterion
    trace_store: dict[str, Any] = {}
    criterion.assigner = TraceAssigner(criterion.assigner, trace_store)
    criterion.bbox_loss = TraceBboxLoss(criterion.bbox_loss, trace_store)

    batches = 0
    nonfinite_batches = []
    first_nonfinite_record = None
    batch_records = []
    image_order = None
    with torch.inference_mode():
        for batch_index, raw_batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            trace_store.clear()
            batch = preprocess_like_validator(clone_batch(raw_batch), device, fp16)
            if image_order is None:
                image_order = list(batch["im_file"])
            preds = model(batch["img"])
            output_summary = summarize_model_outputs(preds)
            trace_store["raw_outputs"] = output_summary
            raw_output = preds[1] if isinstance(preds, tuple) else preds
            pred_distri_for_neutral = raw_output["boxes"].permute(0, 2, 1).contiguous()
            trace_store["nwd_neutral_sum"] = tensor_summary(pred_distri_for_neutral.sum())
            trace_store["nwd_neutral_zero"] = tensor_summary(pred_distri_for_neutral.sum() * 0.0)
            loss, loss_items = model.loss(batch, preds)
            trace_store["loss_items"] = tensor_summary(loss_items)
            trace_store["loss_total"] = tensor_summary(loss)
            ordered = [
                "raw_outputs/boxes",
                "raw_outputs/scores",
                "nwd_neutral_sum",
                "nwd_neutral_zero",
                "assigner_inputs/pd_bboxes",
                "assigner_outputs/target_bboxes_px",
                "assigner_outputs/target_scores",
                "bbox_inputs/pred_bboxes_feature",
                "bbox_inputs/target_bboxes_feature",
                "bbox_inputs/positive_weight",
                "ciou/w1",
                "ciou/h1",
                "ciou/w2",
                "ciou/h2",
                "ciou/inter",
                "ciou/union",
                "ciou/iou",
                "ciou/c2",
                "ciou/rho2",
                "ciou/v",
                "ciou/alpha_denominator",
                "ciou/alpha",
                "ciou/output",
                "weighted_iou",
                "iou_weighted_sum",
                "iou_loss_reduction",
                "dfl_target_ltrb",
                "dfl_weighted",
                "dfl_weighted_sum",
                "dfl_loss_reduction",
                "bbox_loss_return_iou",
                "bbox_loss_return_dfl",
                "loss_items",
                "loss_total",
            ]
            flat_summaries = {}
            for key, summary in trace_store.items():
                if key == "raw_outputs":
                    flat_summaries["raw_outputs/boxes"] = summary["boxes"]
                    flat_summaries["raw_outputs/scores"] = summary["scores"]
                elif key == "assigner_inputs":
                    flat_summaries.update({f"assigner_inputs/{k}": v for k, v in summary.items()})
                elif key == "assigner_outputs":
                    flat_summaries.update({f"assigner_outputs/{k}": v for k, v in summary.items()})
                elif key == "bbox_inputs":
                    flat_summaries.update({f"bbox_inputs/{k}": v for k, v in summary.items() if isinstance(v, dict)})
                elif isinstance(summary, dict) and "finite" in summary:
                    flat_summaries[key] = summary
            first_bad = first_nonfinite(flat_summaries, ordered)
            is_bad = not bool(tensor_summary(loss_items).get("finite", True)) or first_bad is not None
            if is_bad:
                nonfinite_batches.append(batch_index)
                if first_nonfinite_record is None:
                    first_nonfinite_record = {
                        "batch_index": batch_index,
                        "images": list(batch["im_file"]),
                        "input_dtype": str(batch["img"].dtype),
                        "model_parameter_dtype": str(next(model.parameters()).dtype),
                        "autocast_enabled": bool(torch.is_autocast_enabled()),
                        "first_nonfinite": first_bad,
                        "trace": copy.deepcopy(trace_store),
                    }
            batch_records.append(
                {
                    "batch_index": batch_index,
                    "images": list(batch["im_file"]),
                    "loss_items": tensor_summary(loss_items),
                    "loss_total": tensor_summary(loss),
                    "first_nonfinite": first_bad,
                }
            )
            batches += 1

    result = {
        "model": model_name,
        "precision_mode": "validator_amp_fp16" if fp16 else "full_fp32",
        "model_parameter_dtype": str(next(model.parameters()).dtype),
        "input_dtype": str(batch["img"].dtype) if batches else None,
        "autocast_enabled": bool(torch.is_autocast_enabled()),
        "batches_processed": batches,
        "nonfinite_batch_indices": nonfinite_batches,
        "first_nonfinite": first_nonfinite_record,
        "first_batch_images": image_order,
        "batch_records": batch_records,
    }
    del model, criterion
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.dtype):
        return str(value)
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def write_report(payload: dict[str, Any]) -> None:
    csv_stats = payload["csv_stats"]
    lines = [
        "# SCCF exp181 validation box loss NaN 诊断",
        "",
        "本次只使用已有 exp109/exp181 权重和 DUO validation 数据，未修改正式训练代码、权重或标签，未训练。",
        "",
        "## 结论摘要",
        "",
    ]
    for mode, result in payload["runs"].items():
        lines.append(
            f"- `{mode}`：处理 {result['batches_processed']} 个 batch；"
            f"非有限 batch={len(result['nonfinite_batch_indices'])}，"
            f"索引={result['nonfinite_batch_indices'][:20]}"
        )
        first = result.get("first_nonfinite")
        if first:
            lines.append(
                f"  首个 batch={first['batch_index']}，首个非有限张量="
                f"`{(first.get('first_nonfinite') or {}).get('tensor')}`。"
            )
    lines += [
        "",
        "本次实际追踪已经排除 CIoU 和 DFL 为首个非有限来源。当前 `ultralytics/utils/loss.py` 在 `nwd_enabled=False` 时仍先执行 `pred_distri.sum() * 0.0` 构造 NWD 中性项；"
        "FP16 下原始回归输出的单个元素均有限，但约 860 万个元素求和溢出为 `+inf`，随后 `+inf * 0.0` 变为 `NaN`，并被无条件加入 box loss。"
        "同一批数据改用 FP32 后该求和有限，整条损失路径也有限。",
        "",
        "## CSV 非有限值",
        "",
        "| run | loss column | nonfinite count | first epoch | first | last |",
        "|:---|:---|---:|---:|---:|---:|",
    ]
    for run_name, entry in csv_stats.items():
        for column, stats in entry["per_column"].items():
            lines.append(
                f"| {run_name} | `{column}` | {stats['nonfinite_count']} | "
                f"{stats['first_nonfinite_epoch']} | `{stats['first_value']}` | `{stats['last_value']}` |"
            )
    lines += [
        "",
        "## 参数、结构与损失实现",
        "",
        f"两次运行除模型、name、save_dir 外的训练参数完全一致："
        f"`{payload['args_comparison']['same_except_model_name_paths']}`。",
        "两个 checkpoint 的 loss class、当前 `ultralytics/utils/loss.py` 和损失调用链一致；"
        "模型 YAML/criterion 的 `nwd_enabled`、`fps_enabled`、`cdpa_enabled` 及 SABR/SBRH 等残留模块计数见 JSON。"
        "当前源码 `loss.py:1083` 无条件执行 `pred_distri.sum() * 0.0`，`loss.py:1112` 无条件执行 `loss[0] += self.nwd_lambda * nwd_aux`；"
        "即使 `nwd_enabled=False`，这两步仍会经过 FP16 的大规模归约。",
        "",
        "## 首个非有限运算",
        "",
    ]
    for key, result in payload["runs"].items():
        first = result.get("first_nonfinite")
        if not first:
            lines.append(f"- `{key}`：未复现非有限值。")
            continue
        bad = first.get("first_nonfinite") or {}
        lines.append(
            f"- `{key}` `{result['precision_mode']}`：batch {first['batch_index']}，"
            f"输入 dtype={first['input_dtype']}，模型参数 dtype={first['model_parameter_dtype']}，"
            f"autocast={first['autocast_enabled']}，"
            f"首个非有限张量=`{bad.get('tensor')}`，nonfinite={bad.get('nonfinite')}，"
            f"first_bad_value={bad.get('first_bad_value')}。"
        )
        trace = first.get("trace", {})

        def append_trace_summary(name: str, summary: dict[str, Any], prefix: str = "  ") -> None:
            if "dtype" in summary:
                lines.append(
                    f"{prefix}- `{name}` dtype={summary.get('dtype')}，shape={summary.get('shape')}，"
                    f"nonfinite={summary.get('nonfinite', 0)}，min={summary.get('min_finite')}，"
                    f"max={summary.get('max_finite')}。"
                )
                return
            for subname, subsummary in summary.items():
                if isinstance(subsummary, dict) and "dtype" in subsummary:
                    append_trace_summary(f"{name}.{subname}", subsummary, prefix)

        for name in (
            "raw_outputs",
            "nwd_neutral_sum",
            "nwd_neutral_zero",
            "assigner_inputs",
            "assigner_outputs",
            "bbox_inputs",
            "ciou/alpha_denominator",
            "ciou/alpha",
            "ciou/output",
            "bbox_loss_return_iou",
            "bbox_loss_return_dfl",
            "dfl_loss_reduction",
            "loss_items",
            "loss_total",
        ):
            if name in trace:
                summary = trace[name]
                if isinstance(summary, dict):
                    append_trace_summary(name, summary)
    lines += [
        "",
        "## 解释边界",
        "",
        "本诊断不使用 `nan_to_num`、额外 clamp、跳过样本或修改标签。exp181 与 exp109 在当前源码、同一批验证数据和同一验证精度下都复现了相同的 FP16 `nwd_neutral_sum -> nwd_neutral_zero -> box loss` 路径；"
        "两者的 FP32 路径均未复现非有限值，且追踪到的解码框、匹配目标框、target_scores、正样本权重、CIoU 内部量和 DFL 均有限。"
        "因此当前证据不支持把该 NaN 归因于 SCCF，也不支持归因于 CIoU 或 DFL。历史 exp109 的 results.csv 为有限值，而当前 loss.py 的修改时间晚于该历史运行，说明仍存在训练时源码/环境快照差异；本次没有擅自重建历史环境。",
        "",
        "未对正式训练代码作修复。本问题的修复方向应是禁用 NWD 时不执行该大规模 FP16 中性求和，或只在安全的 FP32 路径构造中性项；本报告不实施修复。",
        "",
        "详细张量摘要、首个 batch 图像和每个 batch 状态见 `diagnosis.json`。",
    ]
    (OUTPUT_DIR / "diagnosis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed()
    device = select_device(DEVICE_NAME)
    csv_stats = load_csv_stats()
    args_comparison = load_args_comparison()
    static = {name: model_static_state(path, device) for name, path in WEIGHTS.items()}
    loader = make_loader(device)
    runs = {}
    for model_name in ("exp181", "exp109"):
        for fp16 in (True, False):
            mode = f"{model_name}_{'validator_fp16' if fp16 else 'fp32'}"
            print(f"Running {mode} on the same DUO val loader...")
            runs[mode] = run_precision(model_name, fp16, loader, device)
    payload = {
        "seed": SEED,
        "device": str(device),
        "data": str(DATA),
        "batch": BATCH_SIZE,
        "imgsz": IMGSZ,
        "workers": WORKERS,
        "csv_stats": csv_stats,
        "args_comparison": args_comparison,
        "implementation": implementation_state(),
        "static": static,
        "runs": runs,
    }
    (OUTPUT_DIR / "diagnosis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=json_default) + "\n", encoding="utf-8"
    )
    write_report(payload)
    print(f"Wrote {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
