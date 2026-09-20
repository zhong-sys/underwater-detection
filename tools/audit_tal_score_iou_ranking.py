"""TAL positive score-IoU ranking audit for the DUO and UTDAC UDDCA models.

The audit is evaluation-only.  It calls the repository's actual
TaskAlignedAssigner through the detection criterion, then summarizes the
final anchors assigned to each ground-truth object.  No model parameters or
training code are modified.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = ("holothurian", "echinus", "scallop", "starfish")
LEVEL_NAMES = ("P3", "P4", "P5")
JOBS = (
    {
        "name": "DUO_UDDCA97",
        "weights": ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-97/weights/best.pt",
        "data": Path(r"D:/duo/DUO_811"),
    },
    {
        "name": "UTDAC_UDDCA133",
        "weights": ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-133/weights/best.pt",
        "data": Path(r"D:/UTDAC2020_refined_yolo_811"),
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit score-IoU ranking within TAL positives.")
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default=str(ROOT / "runs/diagnostics/tal_score_iou_ranking"))
    return parser.parse_args()


def bootstrap_local_ultralytics() -> None:
    """Make sure custom checkpoint classes resolve from this workspace."""
    root = str(ROOT)
    sys.path[:] = [path for path in sys.path if path != root]
    sys.path.insert(0, root)
    for module_name in list(sys.modules):
        if module_name == "ultralytics" or module_name.startswith("ultralytics."):
            del sys.modules[module_name]


def image_id(path: str | Path, image_root: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(image_root.resolve()).as_posix()
    except ValueError:
        return path.name


def normalize_names(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    return {index: str(value) for index, value in enumerate(names)}


def make_loader(model: torch.nn.Module, data_yaml: Path, data_root: Path, args: argparse.Namespace):
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_dataloader, build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils import DEFAULT_CFG

    data = check_det_dataset(str(data_yaml), autodownload=False)
    image_path = data.get("test")
    if not image_path:
        image_path = str(data_root / "images" / "test")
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
            "split": "test",
        },
    )
    stride = int(model.stride.max().item())
    dataset = build_yolo_dataset(
        cfg,
        image_path,
        args.batch,
        data,
        mode="val",
        rect=False,
        stride=stride,
    )
    loader = build_dataloader(
        dataset,
        args.batch,
        args.workers,
        shuffle=False,
        rank=-1,
        drop_last=False,
        pin_memory=True,
    )
    return loader, Path(image_path), data


def preprocess(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.to(device, non_blocking=True)
    batch["img"] = batch["img"].float().div_(255.0)
    return batch


class AssignerCapture:
    """Capture the exact inputs/outputs of the criterion's TAL assigner."""

    def __init__(self, assigner: torch.nn.Module):
        self.assigner = assigner
        self.original_forward = assigner.forward
        self.latest: dict[str, torch.Tensor] | None = None

    @staticmethod
    def cpu(value: torch.Tensor) -> torch.Tensor:
        return value.detach().cpu()

    def install(self) -> None:
        def wrapped(pred_scores, pred_bboxes, anchor_points, gt_labels, gt_bboxes, mask_gt):
            result = self.original_forward(
                pred_scores, pred_bboxes, anchor_points, gt_labels, gt_bboxes, mask_gt
            )
            self.latest = {
                "pred_scores": self.cpu(pred_scores),
                "pred_bboxes": self.cpu(pred_bboxes),
                "anchor_points": self.cpu(anchor_points),
                "gt_labels": self.cpu(gt_labels),
                "gt_bboxes": self.cpu(gt_bboxes),
                "mask_gt": self.cpu(mask_gt),
                "fg_mask": self.cpu(result[3]),
                "target_gt_idx": self.cpu(result[4]),
            }
            return result

        self.assigner.forward = wrapped

    def restore(self) -> None:
        self.assigner.forward = self.original_forward


def iou_many(box: torch.Tensor, boxes: torch.Tensor) -> np.ndarray:
    """IoU of one xyxy box against an [N,4] tensor, returned as numpy."""
    if boxes.numel() == 0:
        return np.empty(0, dtype=np.float64)
    lt = torch.maximum(box[:2], boxes[:, :2])
    rb = torch.minimum(box[2:], boxes[:, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[:, 0] * wh[:, 1]
    area_a = (box[2] - box[0]).clamp_min(0.0) * (box[3] - box[1]).clamp_min(0.0)
    area_b = (boxes[:, 2] - boxes[:, 0]).clamp_min(0.0) * (boxes[:, 3] - boxes[:, 1]).clamp_min(0.0)
    return (inter / (area_a + area_b - inter).clamp_min(1e-9)).numpy().astype(np.float64)


def spearman_value(scores: np.ndarray, ious: np.ndarray) -> float:
    if len(scores) < 2 or np.all(scores == scores[0]) or np.all(ious == ious[0]):
        return float("nan")
    value = spearmanr(scores, ious).statistic
    return float(value) if np.isfinite(value) else float("nan")


def group_metrics(scores: np.ndarray, ious: np.ndarray) -> dict[str, float | int]:
    """Compute ranking metrics for one GT's final TAL positive anchors."""
    count = len(scores)
    result: dict[str, float | int] = {
        "positive_count": count,
        "within_gt_spearman": spearman_value(scores, ious),
        "top_score_anchor": int(np.argmax(scores)) if count else -1,
        "top_iou_anchor": int(np.argmax(ious)) if count else -1,
        "top_score_not_top_iou": int(count > 0 and np.argmax(scores) != np.argmax(ious)),
        "q_best_iou": float(np.max(ious)) if count else float("nan"),
        "q_topscore_iou": float(ious[np.argmax(scores)]) if count else float("nan"),
        "delta_q": float(np.max(ious) - ious[np.argmax(scores)]) if count else float("nan"),
        "inversion_pairs": 0,
        "comparable_pairs": 0,
        "inversion_rate": float("nan"),
    }
    if count >= 2:
        score_diff = scores[:, None] - scores[None, :]
        iou_diff = ious[:, None] - ious[None, :]
        upper = np.triu(np.ones((count, count), dtype=bool), k=1)
        comparable = upper & (score_diff != 0.0) & (iou_diff != 0.0)
        inversions = comparable & ((score_diff * iou_diff) < 0.0)
        comparable_count = int(comparable.sum())
        inversion_count = int(inversions.sum())
        result["inversion_pairs"] = inversion_count
        result["comparable_pairs"] = comparable_count
        result["inversion_rate"] = (
            inversion_count / comparable_count if comparable_count else float("nan")
        )
    return result


def finite_values(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    values = np.asarray([row[key] for row in rows], dtype=np.float64)
    return values[np.isfinite(values)]


def summarize_dataset(name: str, rows: list[dict[str, Any]], num_images: int | None = None) -> dict[str, Any]:
    all_rows = rows
    active = [row for row in rows if int(row["positive_count"]) > 0]
    valid_spearman = finite_values(rows, "within_gt_spearman")
    delta = finite_values(rows, "delta_q")
    inversion = finite_values(rows, "inversion_pairs")
    inversion_rate = finite_values(rows, "inversion_rate")
    positive_counts = np.asarray([row["positive_count"] for row in rows], dtype=np.float64)
    changed = np.asarray([row["top_score_not_top_iou"] for row in active], dtype=np.float64)
    all_scores = []
    all_ious = []
    for row in active:
        # Per-GT arrays are not retained in the compact table; pooled
        # Spearman is filled by analyze_job when available.
        all_scores.append(row.get("_scores", []))
        all_ious.append(row.get("_ious", []))
    result: dict[str, Any] = {
        "dataset": name,
        "num_images": int(num_images) if num_images is not None else len({row["image"] for row in rows}),
        "num_gt": len(all_rows),
        "num_gt_with_positive": len(active),
        "zero_positive_gt_rate": float(np.mean(positive_counts == 0)) if len(rows) else float("nan"),
        "total_positive": int(positive_counts.sum()) if len(rows) else 0,
        "avg_positives_per_gt": float(positive_counts.mean()) if len(rows) else float("nan"),
        "median_positives_per_gt": float(np.median(positive_counts)) if len(rows) else float("nan"),
        "within_gt_spearman_mean": float(np.mean(valid_spearman)) if len(valid_spearman) else float("nan"),
        "within_gt_spearman_median": float(np.median(valid_spearman)) if len(valid_spearman) else float("nan"),
        "within_gt_spearman_valid_gt": int(len(valid_spearman)),
        "r_mis": float(changed.mean()) if len(changed) else float("nan"),
        "top_score_not_top_iou_rate": float(changed.mean()) if len(changed) else float("nan"),
        "r_mis_gt_denominator": int(len(changed)),
        "mean_q_best_minus_q_topscore": float(delta.mean()) if len(delta) else float("nan"),
        "median_q_best_minus_q_topscore": float(np.median(delta)) if len(delta) else float("nan"),
        "delta_q_ge_0.05_rate": float(np.mean(delta >= 0.05)) if len(delta) else float("nan"),
        "delta_q_ge_0.10_rate": float(np.mean(delta >= 0.10)) if len(delta) else float("nan"),
        "delta_q_valid_gt": int(len(delta)),
        "inversion_pairs_total": int(inversion.sum()) if len(inversion) else 0,
        "inversion_pairs_per_gt_mean": float(inversion.mean()) if len(inversion) else float("nan"),
        "inversion_pairs_per_gt_median": float(np.median(inversion)) if len(inversion) else float("nan"),
        "inversion_rate_mean": float(inversion_rate.mean()) if len(inversion_rate) else float("nan"),
        "inversion_valid_gt": int(len(inversion_rate)),
    }
    pooled_scores = np.concatenate([np.asarray(values, dtype=np.float64) for values in all_scores if len(values)]) if any(all_scores) else np.empty(0)
    pooled_ious = np.concatenate([np.asarray(values, dtype=np.float64) for values in all_ious if len(values)]) if any(all_ious) else np.empty(0)
    result["pooled_spearman_score_iou"] = spearman_value(pooled_scores, pooled_ious)
    return result


def analyze_job(job: dict[str, Any], args: argparse.Namespace, device: torch.device) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    bootstrap_local_ultralytics()
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG

    if not job["weights"].is_file():
        raise FileNotFoundError(f"Missing checkpoint: {job['weights']}")
    data_yaml = ROOT / ("duo.yaml" if job["name"].startswith("DUO") else "utdac.yaml")
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Missing dataset YAML: {data_yaml}")

    yolo = YOLO(str(job["weights"]))
    network = yolo.model.to(device).float().eval()
    criterion = network.init_criterion()
    # Checkpoints retain only a partial args namespace; restore the current
    # project defaults plus checkpoint overrides for the criterion gains.
    criterion.hyp = get_cfg(DEFAULT_CFG, overrides=network.args)
    if hasattr(criterion.bbox_loss, "eval"):
        criterion.bbox_loss.eval()
    loader, image_root, data = make_loader(network, data_yaml, job["data"], args)
    names = normalize_names(data["names"])
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    total_images = sum(1 for path in Path(image_root).rglob("*") if path.suffix.lower() in image_extensions)

    capture = AssignerCapture(criterion.assigner)
    capture.install()
    rows: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for batch in tqdm(loader, desc=f"TAL audit {job['name']}"):
                batch = preprocess(batch, device)
                output = network(batch["img"])
                prediction = output[1] if isinstance(output, tuple) and isinstance(output[1], dict) else output
                capture.latest = None
                criterion(output, batch)
                captured = capture.latest
                if captured is None:
                    raise RuntimeError("The criterion did not call TaskAlignedAssigner.")

                fg = captured["fg_mask"].bool()
                gt_idx = captured["target_gt_idx"].long()
                valid_gt = captured["mask_gt"].squeeze(-1).bool()
                scores = captured["pred_scores"]
                pred_boxes = captured["pred_bboxes"]
                gt_boxes = captured["gt_bboxes"]
                gt_labels = captured["gt_labels"].squeeze(-1).long()
                image_ids = [image_id(path, image_root) for path in batch["im_file"]]

                for b, current_image in enumerate(image_ids):
                    gt_count = int(valid_gt[b].sum().item())
                    for gi in range(gt_count):
                        class_id = int(gt_labels[b, gi].item())
                        pos_anchors = torch.where(fg[b] & gt_idx[b].eq(gi))[0]
                        if len(pos_anchors):
                            score_values = scores[b, pos_anchors, class_id].numpy().astype(np.float64)
                            iou_values = iou_many(gt_boxes[b, gi], pred_boxes[b, pos_anchors])
                        else:
                            score_values = np.empty(0, dtype=np.float64)
                            iou_values = np.empty(0, dtype=np.float64)
                        metrics = group_metrics(score_values, iou_values)
                        rows.append(
                            {
                                "dataset": job["name"],
                                "image": current_image,
                                "gt_index": gi,
                                "class_id": class_id,
                                "class_name": names.get(class_id, CLASS_NAMES[class_id] if class_id < len(CLASS_NAMES) else str(class_id)),
                                "_scores": score_values.tolist(),
                                "_ious": iou_values.tolist(),
                                **metrics,
                            }
                        )
    finally:
        capture.restore()
    summary = summarize_dataset(job["name"], rows, num_images=total_images)
    for row in rows:
        row.pop("_scores", None)
        row.pop("_ious", None)

    class_rows: list[dict[str, Any]] = []
    for class_id, class_name in names.items():
        subset = [row for row in rows if int(row["class_id"]) == int(class_id)]
        if not subset:
            continue
        class_active = [row for row in subset if int(row["positive_count"]) > 0]
        class_delta = finite_values(subset, "delta_q")
        class_spearman = finite_values(subset, "within_gt_spearman")
        class_inversions = finite_values(subset, "inversion_pairs")
        class_changed = np.asarray([row["top_score_not_top_iou"] for row in class_active], dtype=np.float64)
        class_rows.append(
            {
                "dataset": job["name"],
                "class_id": int(class_id),
                "class_name": class_name,
                "num_gt": len(subset),
                "avg_positives_per_gt": float(np.mean([row["positive_count"] for row in subset])),
                "within_gt_spearman_mean": float(np.mean(class_spearman)) if len(class_spearman) else float("nan"),
                "r_mis": float(class_changed.mean()) if len(class_changed) else float("nan"),
                "mean_delta_q": float(class_delta.mean()) if len(class_delta) else float("nan"),
                "delta_q_ge_0.05_rate": float(np.mean(class_delta >= 0.05)) if len(class_delta) else float("nan"),
                "delta_q_ge_0.10_rate": float(np.mean(class_delta >= 0.10)) if len(class_delta) else float("nan"),
                "inversion_pairs_per_gt_mean": float(class_inversions.mean()) if len(class_inversions) else float("nan"),
            }
        )
    return rows, summary, class_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: Any, digits: int = 4) -> str:
    try:
        value = float(value)
        return "nan" if not math.isfinite(value) else f"{value:.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def write_report(path: Path, summaries: list[dict[str, Any]]) -> None:
    lines = [
        "# TAL positive score–IoU ranking audit",
        "",
        "本报告只统计最终 TaskAlignedAssigner 分配给每个 GT 的正样本 anchor；未修改模型、TAL 参数或 checkpoint。",
        "`q_best-IoU` 定义为该 GT 正样本中最高 IoU，`q_highest-score` 为类别分数最高正样本的 IoU，`Δq=q_best-IoU-q_highest-score`。",
        "`R_mis` 在有至少一个正样本的 GT 上计算：最高类别分数 anchor 与最高 IoU anchor 不同的比例。",
        "",
        "| Dataset | GT | Pos/GT | within-GT Spearman | R_mis | mean Δq | Δq≥0.05 | Δq≥0.10 | inversion pairs/GT |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['dataset']} | {int(row['num_gt'])} | {fmt(row['avg_positives_per_gt'])} | "
            f"{fmt(row['within_gt_spearman_mean'])} | {fmt(row['r_mis'])} | "
            f"{fmt(row['mean_q_best_minus_q_topscore'])} | {fmt(row['delta_q_ge_0.05_rate'])} | "
            f"{fmt(row['delta_q_ge_0.10_rate'])} | {fmt(row['inversion_pairs_per_gt_mean'])} |"
        )
    lines += ["", "## 详细指标", ""]
    for row in summaries:
        lines += [f"### {row['dataset']}", "", "| Metric | Value |", "|---|---:|"]
        for key, value in row.items():
            if key == "dataset":
                continue
            lines.append(f"| {key} | {fmt(value) if isinstance(value, (float, int, np.floating, np.integer)) else value} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device != "cpu" else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    print(f"device={device}, imgsz={args.imgsz}, batch={args.batch}, split=test, gradients=disabled")
    for job in JOBS:
        print(f"[{job['name']}] weights={job['weights']}")
        rows, summary, job_class_rows = analyze_job(job, args, device)
        all_rows.extend(rows)
        summaries.append(summary)
        class_rows.extend(job_class_rows)
        print(
            f"[{job['name']}] images={summary['num_images']} gt={summary['num_gt']} "
            f"positives={summary['total_positive']} R_mis={fmt(summary['r_mis'])} "
            f"mean_delta_q={fmt(summary['mean_q_best_minus_q_topscore'])}"
        )
    write_csv(out / "tal_ranking_per_gt.csv", all_rows)
    write_csv(out / "tal_ranking_summary.csv", summaries)
    write_csv(out / "tal_ranking_class_summary.csv", class_rows)
    write_report(out / "tal_ranking_report.md", summaries)
    print(f"Wrote {out / 'tal_ranking_summary.csv'}")
    print(f"Wrote {out / 'tal_ranking_report.md'}")
    print("TRAINING_STARTED=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
