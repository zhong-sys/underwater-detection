"""Audit TAL candidate coverage and validation misses for the CBAC ablations.

This script is inference-only.  It temporarily records the mask returned by
``TaskAlignedAssigner.get_pos_mask`` (before multi-GT conflict resolution),
then compares it with the final ``fg_mask``/``target_gt_idx`` assignment.
It does not modify model weights, datasets, labels, or the formal evaluator.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.data import build_dataloader, build_yolo_dataset  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402
from ultralytics.utils.nms import non_max_suppression  # noqa: E402


DATA_DEFAULT = ROOT / "duo.yaml"
OUT_DEFAULT = ROOT / "runs" / "diagnostics" / "cbac_tal_coverage_duo_val"
IMGSZ = 640
BATCH = 16
CONF = 0.001
NMS_IOU = 0.70
MATCH_IOU = 0.50
MAX_DET = 300
WORKERS = 0
SEED = 42

MODEL_DEFAULTS = (
    (
        "A_exp109_single_view",
        ROOT / "ultralytics" / "runs" / "detect" / "runs" / "train" / "baseline_exp_25-109" / "weights" / "best.pt",
    ),
    (
        "B_exp186_reference_pair",
        ROOT / "ultralytics" / "runs" / "detect" / "runs" / "train" / "baseline_exp_25-186" / "weights" / "best.pt",
    ),
    (
        "C_exp185_reference_consistency",
        ROOT / "ultralytics" / "runs" / "detect" / "runs" / "train" / "baseline_exp_25-185" / "weights" / "best.pt",
    ),
)


def image_id(path: str | Path, image_root: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(image_root.resolve()).as_posix()
    except ValueError:
        return path.name


def box_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)
    area_a = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    area_b = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def size_group(area: float) -> str:
    if area < 32.0**2:
        return "small"
    if area < 96.0**2:
        return "medium"
    return "large"


def csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def finite_mean(values: list[float]) -> float | None:
    values = [float(value) for value in values if math.isfinite(float(value))]
    return float(np.mean(values)) if values else None


def safe_rate(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator) / float(denominator) if denominator else None


class AssignmentRecorder:
    """Temporarily capture pre-conflict and post-conflict TAL tensors."""

    def __init__(self, assigner: torch.nn.Module):
        self.assigner = assigner
        self.original_get_pos_mask = assigner.get_pos_mask
        self.original_forward = assigner.forward
        self.raw_mask_pos: torch.Tensor | None = None
        self.latest: dict[str, torch.Tensor] | None = None
        self.had_get = "get_pos_mask" in assigner.__dict__
        self.had_forward = "forward" in assigner.__dict__
        self.previous_get = assigner.__dict__.get("get_pos_mask")
        self.previous_forward = assigner.__dict__.get("forward")

    def install(self) -> None:
        def wrapped_get_pos_mask(pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt):
            result = self.original_get_pos_mask(
                pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt
            )
            self.raw_mask_pos = result[0].detach().cpu().bool()
            return result

        def wrapped_forward(pred_scores, pred_bboxes, anchor_points, gt_labels, gt_bboxes, mask_gt):
            result = self.original_forward(
                pred_scores, pred_bboxes, anchor_points, gt_labels, gt_bboxes, mask_gt
            )
            names = ("gt_labels", "gt_bboxes", "mask_gt", "fg_mask", "target_gt_idx")
            values = (gt_labels, gt_bboxes, mask_gt, result[3], result[4])
            self.latest = {name: value.detach().cpu() for name, value in zip(names, values)}
            if self.raw_mask_pos is None:
                raise RuntimeError("TAL forward returned without calling get_pos_mask.")
            self.latest["raw_mask_pos"] = self.raw_mask_pos
            return result

        self.assigner.get_pos_mask = wrapped_get_pos_mask
        self.assigner.forward = wrapped_forward

    def clear(self) -> None:
        self.latest = None
        self.raw_mask_pos = None

    def restore(self) -> None:
        if self.had_get:
            self.assigner.get_pos_mask = self.previous_get
        elif "get_pos_mask" in self.assigner.__dict__:
            delattr(self.assigner, "get_pos_mask")
        if self.had_forward:
            self.assigner.forward = self.previous_forward
        elif "forward" in self.assigner.__dict__:
            delattr(self.assigner, "forward")


def preprocess_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(device, non_blocking=True)
    batch["img"] = batch["img"].float().div_(255.0)
    return batch


def make_loader(model: torch.nn.Module, data: dict[str, Any], device: str):
    cfg = get_cfg(
        DEFAULT_CFG,
        overrides={
            "task": "detect",
            "mode": "val",
            "data": str(DATA_DEFAULT),
            "imgsz": IMGSZ,
            "batch": BATCH,
            "device": device,
            "workers": WORKERS,
            "rect": False,
            "cache": False,
            "augment": False,
            "half": False,
            "split": "val",
        },
    )
    image_root = Path(data["val"])
    stride = int(model.stride.max().item())
    dataset = build_yolo_dataset(cfg, str(image_root), BATCH, data, mode="val", rect=False, stride=stride)
    loader = build_dataloader(
        dataset,
        BATCH,
        WORKERS,
        shuffle=False,
        rank=-1,
        drop_last=False,
        pin_memory=True,
    )
    return loader, image_root


def extract_inference(model_output: Any) -> torch.Tensor:
    if isinstance(model_output, tuple):
        return model_output[0]
    return model_output


def match_validation_predictions(gt_by_image: dict[str, list[dict[str, Any]]], pred_by_image: dict[str, torch.Tensor]):
    """Greedy confidence-ordered, same-class, one-to-one IoU matching."""
    matched: dict[str, set[int]] = {}
    for image_key, gt_boxes in gt_by_image.items():
        used: set[int] = set()
        predictions = pred_by_image.get(image_key)
        if predictions is None:
            matched[image_key] = used
            continue
        for prediction in predictions:
            pred_box = tuple(float(value) for value in prediction[:4])
            pred_class = int(prediction[5])
            best_iou = 0.0
            best_index = -1
            for gt_index, gt in enumerate(gt_boxes):
                if gt_index in used or int(gt["class_id"]) != pred_class:
                    continue
                current = box_iou_xyxy(pred_box, gt["bbox"])
                if current > best_iou:
                    best_iou = current
                    best_index = gt_index
            if best_index >= 0 and best_iou >= MATCH_IOU:
                used.add(best_index)
        matched[image_key] = used
    return matched


def group_gt(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    result = []
    for value, subset in sorted(groups.items(), key=lambda item: str(item[0])):
        gt_count = len(subset)
        miss = sum(int(row["missed"]) for row in subset)
        conflict = sum(int(row["conflict_gt"]) for row in subset)
        result.append(
            {
                "group": value,
                "gt_count": gt_count,
                "miss_count": miss,
                "miss_rate": safe_rate(miss, gt_count),
                "raw_candidate_mean": finite_mean([row["raw_candidate_count"] for row in subset]),
                "final_positive_mean": finite_mean([row["final_positive_count"] for row in subset]),
                "zero_final_rate": safe_rate(sum(row["final_positive_count"] == 0 for row in subset), gt_count),
                "conflict_gt_rate": safe_rate(conflict, gt_count),
            }
        )
    return result


def group_images(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    result = []
    for value, subset in sorted(groups.items(), key=lambda item: str(item[0])):
        gt_count = sum(int(row["gt_count"]) for row in subset)
        raw_events = sum(int(row["raw_candidate_events"]) for row in subset)
        union = sum(int(row["raw_candidate_anchors"]) for row in subset)
        conflicts = sum(int(row["conflict_anchors"]) for row in subset)
        result.append(
            {
                "group": value,
                "image_count": len(subset),
                "gt_count": gt_count,
                "conflict_image_count": sum(row["conflict_anchors"] > 0 for row in subset),
                "conflict_image_rate": safe_rate(sum(row["conflict_anchors"] > 0 for row in subset), len(subset)),
                "conflict_anchor_rate": safe_rate(conflicts, union),
                "lost_candidate_rate": safe_rate(raw_events - sum(int(row["final_positive_anchors"]) for row in subset), raw_events),
            }
        )
    return result


def fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> list[str]:
    if not rows:
        return ["（无记录）"]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(fmt(row.get(column)) for column in columns) + " |")
    return lines


def main() -> int:
    global DATA_DEFAULT, WORKERS, MODEL_DEFAULTS
    parser = argparse.ArgumentParser(description="Audit TAL candidate coverage for DUO validation.")
    parser.add_argument("--data", type=Path, default=DATA_DEFAULT)
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--device", default="1")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--model", action="append", help="Optional LABEL=WEIGHT override; may be repeated.")
    args = parser.parse_args()

    DATA_DEFAULT = args.data.resolve()
    WORKERS = args.workers
    if args.model:
        parsed_models = []
        for item in args.model:
            if "=" not in item:
                raise ValueError(f"--model must use LABEL=WEIGHT, got: {item}")
            label, weight = item.split("=", 1)
            parsed_models.append((label, Path(weight).resolve()))
        MODEL_DEFAULTS = tuple(parsed_models)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if not DATA_DEFAULT.is_file():
        raise FileNotFoundError(DATA_DEFAULT)
    data = check_det_dataset(str(DATA_DEFAULT), autodownload=False)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    if args.device != "cpu" and device.type != "cuda":
        raise RuntimeError(f"CUDA device {args.device} requested but CUDA is unavailable.")

    print("CBAC TAL COVERAGE DIAGNOSTIC")
    print(f"data={DATA_DEFAULT}")
    print(f"val={data['val']}")
    print(f"imgsz={IMGSZ}, batch={BATCH}, conf={CONF}, nms_iou={NMS_IOU}, match_iou={MATCH_IOU}, max_det={MAX_DET}")
    print(f"device={device}, workers={WORKERS}, seed={SEED}, training_started=False")

    all_gt_rows: list[dict[str, Any]] = []
    all_image_rows: list[dict[str, Any]] = []
    model_meta = []
    for label, weight in MODEL_DEFAULTS:
        print(f"\nMODEL={label}\nWEIGHT={weight}")
        # The full implementation is intentionally kept in a dedicated helper below.
        result = run_model_with_matching(label, weight, data, device, str(args.device))
        all_gt_rows.extend(result["gt_rows"])
        all_image_rows.extend(result["image_rows"])
        model_meta.append(result["meta"])

    baseline = [row for row in all_gt_rows if row["model"] == MODEL_DEFAULTS[0][0]]
    baseline_counts = [int(row["raw_candidate_count"]) for row in baseline]
    topk = int(model_meta[0]["assigner_topk"])
    q25 = int(np.floor(np.percentile(baseline_counts, 25))) if baseline_counts else 0
    low_threshold = max(1, min(max(topk - 1, 1), q25))
    image_counts = [int(row["gt_count"]) for row in all_image_rows if row["model"] == MODEL_DEFAULTS[0][0]]
    q33 = int(np.floor(np.percentile(image_counts, 33))) if image_counts else 0
    q66 = int(np.floor(np.percentile(image_counts, 66))) if image_counts else 0

    by_image_model = {(row["model"], row["image_id"]): row for row in all_image_rows}
    for row in all_image_rows:
        count = int(row["gt_count"])
        row["density_group"] = "low" if count <= q33 else ("medium" if count <= q66 else "high")
    for row in all_gt_rows:
        image_row = by_image_model[(row["model"], row["image_id"])]
        row["density_group"] = image_row["density_group"]
        row["low_coverage_group"] = (
            "no_candidate" if row["raw_candidate_count"] == 0 else ("low" if row["raw_candidate_count"] <= low_threshold else "normal")
        )

    summary_rows = []
    for label, _ in MODEL_DEFAULTS:
        gts = [row for row in all_gt_rows if row["model"] == label]
        images = [row for row in all_image_rows if row["model"] == label]
        raw_events = sum(row["raw_candidate_count"] for row in gts)
        union = sum(row["raw_candidate_anchors"] for row in images)
        conflicts = sum(row["conflict_anchors"] for row in images)
        conflict_memberships = sum(row["conflict_memberships"] for row in images)
        final_pos = sum(row["final_positive_count"] for row in gts)
        miss = sum(row["missed"] for row in gts)
        summary_rows.append(
            {
                "model": label,
                "images": len(images),
                "gt_count": len(gts),
                "raw_candidate_events": raw_events,
                "raw_candidate_anchors": union,
                "conflict_anchors": conflicts,
                "conflict_anchor_rate": safe_rate(conflicts, union),
                "conflict_membership_rate": safe_rate(conflict_memberships, raw_events),
                "conflict_gt_count": sum(row["conflict_gt"] for row in gts),
                "conflict_gt_rate": safe_rate(sum(row["conflict_gt"] for row in gts), len(gts)),
                "final_positive_count": final_pos,
                "candidate_lost_after_assignment": raw_events - final_pos,
                "candidate_lost_rate": safe_rate(raw_events - final_pos, raw_events),
                "no_candidate_gt": sum(row["raw_candidate_count"] == 0 for row in gts),
                "zero_final_positive_gt": sum(row["final_positive_count"] == 0 for row in gts),
                "missed_gt": miss,
                "miss_rate": safe_rate(miss, len(gts)),
                "low_coverage_threshold": low_threshold,
            }
        )

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out / "gt_coverage.csv", all_gt_rows)
    csv_write(out / "image_conflict.csv", all_image_rows)
    csv_write(out / "summary.csv", summary_rows)
    class_rows = []
    size_rows = []
    gt_density_rows = []
    image_density_rows = []
    coverage_rows = []
    for label, _ in MODEL_DEFAULTS:
        gts = [row for row in all_gt_rows if row["model"] == label]
        images = [row for row in all_image_rows if row["model"] == label]
        for key, target in (("class_name", class_rows), ("size_group", size_rows), ("density_group", gt_density_rows), ("low_coverage_group", coverage_rows)):
            grouped = group_gt(gts, key)
            for row in grouped:
                row["model"] = label
                target.append(row)
        for row in group_images(images, "density_group"):
            row["model"] = label
            image_density_rows.append(row)
    csv_write(out / "gt_by_class.csv", class_rows)
    csv_write(out / "gt_by_size.csv", size_rows)
    csv_write(out / "gt_by_density.csv", gt_density_rows)
    csv_write(out / "gt_by_coverage.csv", coverage_rows)
    csv_write(out / "conflict_by_density.csv", image_density_rows)

    metadata = {
        "data": str(DATA_DEFAULT),
        "val": str(data["val"]),
        "models": {label: str(weight) for label, weight in MODEL_DEFAULTS},
        "settings": {"imgsz": IMGSZ, "batch": BATCH, "conf": CONF, "nms_iou": NMS_IOU, "match_iou": MATCH_IOU, "max_det": MAX_DET, "workers": WORKERS, "seed": SEED},
        "assigner_topk": topk,
        "low_coverage_definition": f"raw candidate count == 0: no_candidate; 1..{low_threshold}: low; >{low_threshold}: normal; threshold is floor({MODEL_DEFAULTS[0][0]} P25), fixed for all models",
        "density_definition": f"image GT count <= {q33}: low; {q33} < count <= {q66}: medium; > {q66}: high, cutpoints from {MODEL_DEFAULTS[0][0]} validation images",
        "training_started": False,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    model_description = "; ".join(f"{label}={weight}" for label, weight in MODEL_DEFAULTS)
    report: list[str] = [
        "# DUO validation：A/B/C TAL 候选覆盖与漏检诊断",
        "",
        "## 结论先行",
        "",
        "本诊断只使用 validation，未训练、未修改模型权重、标签或数据划分。A=exp109 原单视图组合，B=exp186 双视图参考检测监督无一致性，C=exp185 双视图参考检测监督＋实例一致性。",
        "",
        "TAL 的候选数是 `get_pos_mask` 在多 GT 冲突消解前的候选 mask 计数；最终正样本数来自同一次 TAL 返回的 `fg_mask` 与 `target_gt_idx`。因此候选数与最终正样本数不是同一个量。",
        "",
        "## 设置与定义",
        "",
        f"- 数据：`{DATA_DEFAULT}`，`val={data['val']}`；输入 `imgsz={IMGSZ}`，batch={BATCH}，FP32，关闭 TTA。",
        f"- 漏检匹配：项目 NMS，`conf={CONF}`、NMS IoU={NMS_IOU}、`max_det={MAX_DET}`；预测按置信度降序、同类别、一对一、IoU≥{MATCH_IOU} 视为检测到 GT。",
        f"- TAL 冲突：同一 anchor 在冲突前 raw mask 中被两个或以上 GT 选中；最终只保留 `select_highest_overlaps` 的一个 GT。",
        f"- 尺度：输入 640 坐标中的 GT 面积，small < 32²，medium < 96²，其余 large。低覆盖固定定义见 `metadata.json`：A 的 raw candidate P25={q25}，实际阈值={low_threshold}。",
        f"- 图像密度切点来自 A：GT 数 <= {q33} 为 low，{q33}–{q66} 为 medium，>{q66} 为 high。",
        "",
        "## 总体",
        "",
    ]
    report += markdown_table(summary_rows, ["model", "images", "gt_count", "raw_candidate_events", "final_positive_count", "conflict_anchor_rate", "conflict_gt_rate", "candidate_lost_rate", "miss_rate"])
    report += ["", "字段说明：`conflict_anchor_rate` 是冲突 anchor / 至少被一个 GT 选中的 anchor；`conflict_gt_rate` 是至少触发过冲突的 GT / 全部 GT；`candidate_lost_rate` 是 raw 候选事件在最终分配中未保留的比例；`miss_rate` 是统一 NMS 后 IoU=0.5 的逐 GT 漏检率。", ""]

    report += ["## 按类别：冲突与漏检", ""]
    for label, _ in MODEL_DEFAULTS:
        report += [f"### {label}", ""]
        report += markdown_table([row for row in class_rows if row["model"] == label], ["group", "gt_count", "raw_candidate_mean", "final_positive_mean", "conflict_gt_rate", "zero_final_rate", "miss_rate"])
        report.append("")
    report += ["## 按尺度：冲突与漏检", ""]
    for label, _ in MODEL_DEFAULTS:
        report += [f"### {label}", ""]
        report += markdown_table([row for row in size_rows if row["model"] == label], ["group", "gt_count", "raw_candidate_mean", "final_positive_mean", "conflict_gt_rate", "zero_final_rate", "miss_rate"])
        report.append("")
    report += ["## 按图像密度：冲突比例", ""]
    report += markdown_table(image_density_rows, ["model", "group", "image_count", "gt_count", "conflict_image_rate", "conflict_anchor_rate", "lost_candidate_rate"])
    report += ["", "## 低覆盖 GT 与正常 GT 的漏检率", ""]
    for label, _ in MODEL_DEFAULTS:
        report += [f"### {label}", ""]
        report += markdown_table([row for row in coverage_rows if row["model"] == label], ["group", "gt_count", "raw_candidate_mean", "final_positive_mean", "zero_final_rate", "conflict_gt_rate", "miss_rate"])
        report.append("")
    report += [
        "## 解释边界",
        "",
        "- raw candidate 多不等于最终能监督：多 GT 争抢时，一个 anchor 只能归给一个 GT；因此同时报告 conflict anchor、conflict GT 和 candidate lost。",
        "- final positive=0 是 TAL 覆盖不足的信号，但不是检测器漏检的同义词；漏检率单独按 NMS 后预测与 GT 的统一匹配计算。",
        "- NMS 后漏检仍可能来自分类错误、定位不足或 NMS 抑制，不能仅凭候选覆盖统计断言原因。",
        "- A/B/C 的统计使用各自 checkpoint 的输出，能够比较训练后 TAL 覆盖变化，但不能把 B/C 的差异单独归因于 CBAC；B 和 C 还包含不同训练监督机制。",
        "",
        "## 输出文件",
        "",
        "- `summary.csv`：每模型总体候选、冲突、最终正样本和漏检率。",
        "- `gt_coverage.csv`：每个 GT 的 raw 候选数、最终正样本数、冲突候选数和漏检标记。",
        "- `image_conflict.csv`：每图候选冲突与最终正样本统计。",
        "- `gt_by_class.csv`、`gt_by_size.csv`、`gt_by_coverage.csv`、`conflict_by_density.csv`：交叉汇总。",
        "",
    ]
    # Keep the persisted report ASCII-readable even when the shell encoding is not UTF-8.
    report = [
        f"# Validation TAL candidate coverage and miss audit: {MODEL_DEFAULTS[0][0]}",
        "",
        "## Scope",
        "",
        f"This is an inference-only audit. Models: {model_description}. No training, weight, label, split, or test evaluation was run.",
        "",
        "`raw_candidate_count` is counted from `TaskAlignedAssigner.get_pos_mask` before multi-GT conflict resolution. `final_positive_count` is counted from the same call's final `fg_mask` and `target_gt_idx`.",
        "",
        "## Fixed settings",
        "",
        f"- Data: `{DATA_DEFAULT}`; validation: `{data['val']}`; input=640, batch={BATCH}, FP32, no TTA.",
        f"- NMS: conf={CONF}, IoU={NMS_IOU}, max_det={MAX_DET}, multi-label=True, class-aware.",
        f"- Miss definition: confidence-ordered, same-class, one-to-one matching at IoU >= {MATCH_IOU}.",
        f"- Size: small < 32^2, medium < 96^2, large otherwise (GT area in the transformed 640 coordinate system).",
        f"- Low coverage: raw count=0 is `no_candidate`; 1..{low_threshold} is `low`; >{low_threshold} is `normal`. The threshold is fixed from {MODEL_DEFAULTS[0][0]}'s raw-candidate P25 and applies to all models.",
        f"- Image density: <= {q33} GT is low, {q33} < count <= {q66} is medium, > {q66} is high; cut points are fixed from {MODEL_DEFAULTS[0][0]}.",
        "",
        "## Overall",
        "",
    ]
    report += markdown_table(summary_rows, ["model", "images", "gt_count", "raw_candidate_events", "final_positive_count", "conflict_anchor_rate", "conflict_gt_rate", "candidate_lost_rate", "miss_rate"])
    report += [
        "",
        "`conflict_anchor_rate` = conflicted anchors / anchors selected by at least one GT; `conflict_gt_rate` = GTs touched by at least one conflict / all GTs; `candidate_lost_rate` = raw candidate memberships not retained after final assignment; `miss_rate` = NMS-level GT miss rate.",
        "",
        "## By class",
        "",
    ]
    for label, _ in MODEL_DEFAULTS:
        report += [f"### {label}", ""]
        report += markdown_table([row for row in class_rows if row["model"] == label], ["group", "gt_count", "raw_candidate_mean", "final_positive_mean", "conflict_gt_rate", "zero_final_rate", "miss_rate"])
        report.append("")
    report += ["## By GT size", ""]
    for label, _ in MODEL_DEFAULTS:
        report += [f"### {label}", ""]
        report += markdown_table([row for row in size_rows if row["model"] == label], ["group", "gt_count", "raw_candidate_mean", "final_positive_mean", "conflict_gt_rate", "zero_final_rate", "miss_rate"])
        report.append("")
    report += ["## By image density", ""]
    report += markdown_table(image_density_rows, ["model", "group", "image_count", "gt_count", "conflict_image_rate", "conflict_anchor_rate", "lost_candidate_rate"])
    report += ["", "## Low-coverage versus normal-coverage GTs", ""]
    for label, _ in MODEL_DEFAULTS:
        report += [f"### {label}", ""]
        report += markdown_table([row for row in coverage_rows if row["model"] == label], ["group", "gt_count", "raw_candidate_mean", "final_positive_mean", "zero_final_rate", "conflict_gt_rate", "miss_rate"])
        report.append("")
    report += [
        "## Interpretation limits",
        "",
        "- More raw candidates do not imply more usable supervision: a shared anchor can be retained by only one GT.",
        "- A GT with zero final positives is a TAL coverage warning, not automatically a detector miss; misses are measured separately after NMS.",
        "- NMS-level misses can also come from classification, localization, or suppression, so this audit alone does not identify a single cause.",
        "- B/C differences cannot be attributed to consistency alone because their complete training supervision differs from A and from each other.",
        "",
        "## Output files",
        "",
        "- `summary.csv`: overall candidate, conflict, final-positive, and miss statistics.",
        "- `gt_coverage.csv`: one row per GT with raw candidates, final positives, conflicts, size, density, and miss flag.",
        "- `image_conflict.csv`: one row per validation image.",
        "- `gt_by_class.csv`, `gt_by_size.csv`, `gt_by_density.csv`, `gt_by_coverage.csv`, `conflict_by_density.csv`: cross-group summaries.",
        "",
    ]
    (out / "tal_coverage_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"\nREPORT={out / 'tal_coverage_report.md'}")
    print("TRAINING_STARTED=False")
    return 0


def run_model_with_matching(label: str, weight: Path, data: dict[str, Any], device: torch.device, device_arg: str):
    """Run one checkpoint and retain GT boxes so NMS matching uses the same 640-space geometry."""
    if not weight.is_file():
        raise FileNotFoundError(f"Missing checkpoint for {label}: {weight}")
    yolo = YOLO(str(weight))
    network = yolo.model.to(device).float().eval()
    criterion = network.init_criterion()
    criterion.hyp = get_cfg(DEFAULT_CFG, overrides=network.args)
    loader, image_root = make_loader(network, data, device_arg)
    recorder = AssignmentRecorder(criterion.assigner)
    recorder.install()
    gt_rows: list[dict[str, Any]] = []
    image_rows: list[dict[str, Any]] = []
    gt_by_image: dict[str, list[dict[str, Any]]] = {}
    pred_by_image: dict[str, torch.Tensor] = {}
    assigner_topk = int(criterion.assigner.topk)
    try:
        with torch.inference_mode():
            for batch in tqdm(loader, desc=f"{label} TAL/val", leave=True):
                batch = preprocess_batch(batch, device)
                model_output = network(batch["img"])
                recorder.clear()
                criterion(model_output, batch)
                captured = recorder.latest
                if captured is None:
                    raise RuntimeError(f"No TAL assignment captured for {label}.")
                inference = extract_inference(model_output)
                nms_outputs = non_max_suppression(
                    inference,
                    conf_thres=CONF,
                    iou_thres=NMS_IOU,
                    multi_label=True,
                    max_det=MAX_DET,
                    agnostic=False,
                )
                image_ids = [image_id(path, image_root) for path in batch["im_file"]]
                valid_mask = captured["mask_gt"].squeeze(-1).bool()
                raw_mask = captured["raw_mask_pos"]
                fg_mask = captured["fg_mask"].bool()
                target_gt_idx = captured["target_gt_idx"].long()
                if raw_mask.shape[:2] != valid_mask.shape:
                    raise RuntimeError(f"Raw TAL mask shape mismatch for {label}: {raw_mask.shape} vs {valid_mask.shape}")
                for batch_index, image_key in enumerate(image_ids):
                    valid_count = int(valid_mask[batch_index].sum())
                    gt_boxes: list[dict[str, Any]] = []
                    for gt_index in range(valid_count):
                        cls_id = int(captured["gt_labels"][batch_index, gt_index, 0])
                        box_tensor = captured["gt_bboxes"][batch_index, gt_index].float()
                        box = tuple(float(value) for value in box_tensor)
                        width = max(box[2] - box[0], 0.0)
                        height = max(box[3] - box[1], 0.0)
                        gt_boxes.append({"class_id": cls_id, "bbox": box, "area": width * height})
                    if image_key in pred_by_image:
                        raise RuntimeError(f"Duplicate validation image encountered: {image_key}")
                    gt_by_image[image_key] = gt_boxes
                    pred_by_image[image_key] = nms_outputs[batch_index].detach().cpu()
                    raw_per_anchor = raw_mask[batch_index].sum(dim=0)
                    image_rows.append(
                        {
                            "model": label,
                            "image_id": image_key,
                            "gt_count": len(gt_boxes),
                            "raw_candidate_events": int(raw_mask[batch_index].sum()),
                            "raw_candidate_anchors": int((raw_per_anchor > 0).sum()),
                            "conflict_anchors": int((raw_per_anchor > 1).sum()),
                            "conflict_memberships": int(raw_per_anchor[raw_per_anchor > 1].sum()),
                            "final_positive_anchors": int(fg_mask[batch_index].sum()),
                            "nms_predictions": int(len(nms_outputs[batch_index])),
                        }
                    )
                    raw_counts = raw_mask[batch_index].sum(dim=-1).long()
                    conflict_anchor_mask = raw_per_anchor > 1
                    for gt_index, gt in enumerate(gt_boxes):
                        raw_count = int(raw_counts[gt_index])
                        final_count = int((fg_mask[batch_index] & (target_gt_idx[batch_index] == gt_index)).sum())
                        conflict_count = int((raw_mask[batch_index, gt_index] & conflict_anchor_mask).sum())
                        gt_rows.append(
                            {
                                "model": label,
                                "image_id": image_key,
                                "gt_index": gt_index,
                                "class_id": gt["class_id"],
                                "class_name": {0: "holothurian", 1: "echinus", 2: "scallop", 3: "starfish"}.get(gt["class_id"], f"class_{gt['class_id']}"),
                                "area": gt["area"],
                                "size_group": size_group(gt["area"]),
                                "raw_candidate_count": raw_count,
                                "final_positive_count": final_count,
                                "candidate_lost_after_assignment": raw_count - final_count,
                                "conflicting_candidate_count": conflict_count,
                                "conflict_gt": int(conflict_count > 0),
                            }
                        )
    finally:
        recorder.restore()

    matched = match_validation_predictions(gt_by_image, pred_by_image)
    for row in gt_rows:
        row["detected_iou50"] = int(row["gt_index"] in matched[row["image_id"]])
        row["missed"] = 1 - row["detected_iou50"]
    image_counts = defaultdict(int)
    for image_key, boxes in gt_by_image.items():
        image_counts[image_key] = len(boxes)
    for row in image_rows:
        row["gt_count"] = image_counts[row["image_id"]]
    return {"gt_rows": gt_rows, "image_rows": image_rows, "meta": {"assigner_topk": assigner_topk}}


if __name__ == "__main__":
    raise SystemExit(main())
