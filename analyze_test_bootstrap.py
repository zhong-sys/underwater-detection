#!/usr/bin/env python3
"""Paired bootstrap confidence intervals for detection metrics on a held-out split.

Runs the standard Ultralytics evaluator once per checkpoint to collect the per-image
true-positive / confidence / class records it builds, then resamples images with replacement.
Every model is scored on the same resampled image set, so the difference between two models is
paired and its interval reflects only which images the split happens to contain.

The evaluator discards those records as soon as it has computed its own summary
(DetectionValidator.get_stats calls DetMetrics.clear_stats), so they are copied out of
validator.metrics.stats after every batch through the on_val_batch_end callback; the last copy
holds the whole split.

This measures split sampling error. It says nothing about training-seed variance: wherever two
checkpoints are compared here, each is still a single training run.
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from ultralytics import YOLO
from ultralytics.utils.metrics import Metric, ap_per_class

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "urpc2021_nonempty_balanced_811.yaml"
CI_LOW, CI_HIGH = 2.5, 97.5
METRICS = ("map50", "map")
PROTOCOL_KEYS = ("split", "imgsz", "batch", "conf", "iou", "max_det", "rect", "half", "augment", "single_cls")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="repeatable; LABEL names the model in the report, PATH points at a checkpoint",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "urpc_test_bootstrap")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=1000, help="resampling draws")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def parse_model_spec(spec: str) -> tuple[str, Path]:
    label, separator, path = spec.partition("=")
    if not separator:
        raise ValueError(f"--model expects LABEL=PATH, got {spec!r}")
    return label, Path(path).resolve()


class ModelRecords:
    """The per-image records one evaluator run left behind, plus the numbers it reported."""

    def __init__(self, label: str, path: Path, args: argparse.Namespace):
        self.label = label
        self.path = path
        yolo = YOLO(str(path))
        snapshot: dict[str, list] = {}
        protocol: dict[str, object] = {}

        def capture(validator) -> None:
            # Fires after every batch, with the records accumulated so far; the last call has them all.
            snapshot.clear()
            snapshot.update({key: list(value) for key, value in validator.metrics.stats.items()})
            protocol.clear()
            protocol.update({key: getattr(validator.args, key) for key in PROTOCOL_KEYS})
            protocol["dataset"] = str(validator.data.get(validator.args.split, "<missing>"))

        yolo.add_callback("on_val_batch_end", capture)
        metrics = yolo.val(
            data=str(args.data),
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            half=False,
            augment=False,
            # Model.val's own method default is rect=True, and it outranks the checkpoint's train args
            # (engine/model.py: custom = {"rect": True} is merged last). test.py never passes rect, so the
            # reported tables are all rect=True; forcing rect=False here instead re-letterboxes every image
            # to a square 640x640 and costs ~0.2 pp mAP50 on URPC.
            rect=True,
            plots=False,
            save_json=False,
            verbose=False,
            seed=args.seed,
            device=args.device,
            workers=args.workers,
            project=str(args.output_dir / "raw_val"),
            name=label,
            exist_ok=True,
        )
        self.names = yolo.names
        self.args_used = dict(protocol)
        # DetMetrics keeps one entry per image for each of these keys.
        self.stats = snapshot
        self.reported = {"map50": float(metrics.box.map50), "map": float(metrics.box.map)}
        self.image_count = len(self.stats["tp"])

    def score(self, image_index: np.ndarray) -> dict[str, float]:
        """mAP50 and mAP50-95 over a chosen multiset of images, using the framework's own AP code."""
        tp = np.concatenate([self.stats["tp"][i] for i in image_index], 0)
        conf = np.concatenate([self.stats["conf"][i] for i in image_index], 0)
        pred_cls = np.concatenate([self.stats["pred_cls"][i] for i in image_index], 0)
        target_cls = np.concatenate([self.stats["target_cls"][i] for i in image_index], 0)
        metric = Metric()
        metric.update(ap_per_class(tp, conf, pred_cls, target_cls)[2:])
        return {"map50": float(metric.map50), "map": float(metric.map)}


def interval(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "lo": float(np.percentile(values, CI_LOW)),
        "hi": float(np.percentile(values, CI_HIGH)),
    }


def fmt(value: float, digits: int = 5) -> str:
    return "nan" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    specs = [parse_model_spec(spec) for spec in args.model]

    records = []
    for label, path in specs:
        print(f"[evaluate] {label} <- {path}")
        record = ModelRecords(label, path, args)
        print(f"  official mAP50={record.reported['map50']:.5f} mAP50-95={record.reported['map']:.5f}")
        print(f"  per-image records: {record.image_count}; 实际生效协议: {record.args_used}")
        records.append(record)

    image_count = records[0].image_count
    labels = [record.label for record in records]
    for record in records[1:]:
        if record.image_count != image_count:
            raise ValueError(f"{record.label} evaluated {record.image_count} images, {labels[0]} evaluated {image_count}")

    # The framework's own AP code must reproduce the numbers it reported on the full set,
    # otherwise the resampled values would not be on the same scale.
    self_check = 0.0
    for record in records:
        full = record.score(np.arange(image_count))
        self_check = max(self_check, abs(full["map"] - record.reported["map"]), abs(full["map50"] - record.reported["map50"]))
    print(f"[self-check] 全量重算与官方报告值最大偏差 = {self_check:.3e}")

    print(f"[bootstrap] {args.bootstrap} draws over {image_count} images, seed={args.seed}")
    generator = np.random.default_rng(args.seed)
    samples = {label: {metric: [] for metric in METRICS} for label in labels}
    for _ in range(args.bootstrap):
        index = generator.integers(0, image_count, image_count)
        for record in records:
            for metric, value in record.score(index).items():
                samples[record.label][metric].append(value)
    samples = {label: {metric: np.array(v) for metric, v in by_metric.items()} for label, by_metric in samples.items()}

    summary_rows = []
    for record in records:
        stats = interval(samples[record.label]["map"])
        summary_rows.append(
            {
                "model": record.label,
                "checkpoint": str(record.path),
                "official_map50": record.reported["map50"],
                "official_map": record.reported["map"],
                "bootstrap_mean": stats["mean"],
                "bootstrap_std": stats["std"],
                "ci_low": stats["lo"],
                "ci_high": stats["hi"],
            }
        )

    pair_rows = []
    for i, lower in enumerate(records):
        for upper in records[i + 1 :]:
            for metric in METRICS:
                difference = samples[upper.label][metric] - samples[lower.label][metric]
                stats = interval(difference)
                pair_rows.append(
                    {
                        "pair": f"{upper.label} - {lower.label}",
                        "metric": metric,
                        "point_estimate": upper.reported[metric] - lower.reported[metric],
                        "bootstrap_mean": stats["mean"],
                        "bootstrap_std": stats["std"],
                        "ci_low": stats["lo"],
                        "ci_high": stats["hi"],
                        "share_positive": float((difference > 0).mean()),
                    }
                )

    lines = [
        "# test 集配对 bootstrap 置信区间",
        "",
        f"- Dataset: `{args.data}`",
        f"- Split: `{args.split}`，图像数 {image_count}，类别数 {len(records[0].names)}",
        f"- Draws: {args.bootstrap}，seed = {args.seed}",
        f"- 评价器实际生效的参数（取自 validator.args）：`{records[0].args_used}`",
        "- 评价协议：imgsz="
        f"{args.imgsz}、batch={args.batch}、conf={args.conf}、NMS IoU={args.iou}、max_det={args.max_det}、"
        "rect=True、FP32、无 TTA。",
        "- `rect` 是刻意的：`Model.val` 的方法级默认 `custom = {\"rect\": True}`（`ultralytics/engine/model.py`）"
        "合并在 checkpoint 训练参数之后，会盖过训练参数。`test.py` 不传 `rect`，"
        "因此论文里所有 test 数值都是 rect=True；显式传 `rect=False` 会改成方形 letterbox，"
        "URPC 这类非正方形原图上的 mAP50 会低约 0.2 pp，两个协议的数不可混用。",
        "",
        "每个 checkpoint 用标准评价器跑一遍，保留其逐图的 tp / conf / pred_cls / target_cls 记录；"
        "bootstrap 对**图像**做有放回重采样，每次重采样后在**同一批图像**上重算所有模型，"
        f"因此模型间差值是配对的。区间为百分位法 {CI_LOW}–{CI_HIGH}%。",
        f"AP 由框架自身的 `ap_per_class` 计算。全量重算与官方报告值的最大偏差为 {self_check:.2e}。",
        "",
        "## 各模型",
        "",
        "| Model | 官方 mAP50 | 官方 mAP50–95 | bootstrap 均值 | bootstrap 标准差 | 95% 区间 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['model']} | {fmt(row['official_map50'])} | {fmt(row['official_map'])} | "
            f"{fmt(row['bootstrap_mean'])} | {fmt(row['bootstrap_std'])} | "
            f"[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}] |"
        )

    lines.extend(
        [
            "",
            "## 配对差值",
            "",
            "| 对比 | 指标 | 点估计 | bootstrap 均值 | 标准差 | 95% 区间 | 差值为正的比例 |",
            "|---|---|---:|---:|---:|---|---:|",
        ]
    )
    for row in pair_rows:
        lines.append(
            f"| {row['pair']} | {row['metric']} | {fmt(row['point_estimate'])} | "
            f"{fmt(row['bootstrap_mean'])} | {fmt(row['bootstrap_std'])} | "
            f"[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}] | {row['share_positive']:.3f} |"
        )

    lines.extend(["", "## 判读", ""])
    for row in pair_rows:
        if row["ci_low"] <= 0 <= row["ci_high"]:
            lines.append(
                f"- **{row['pair']} / {row['metric']}**：区间跨 0，"
                f"该 test 集分辨不出这个差异（{row['ci_low']:+.5f} ~ {row['ci_high']:+.5f}），不能声明为提升。"
            )
        else:
            lines.append(
                f"- **{row['pair']} / {row['metric']}**：区间不含 0"
                f"（{row['ci_low']:+.5f} ~ {row['ci_high']:+.5f}），该 test 集支持这个方向的差异。"
            )

    lines.extend(
        [
            "",
            "## 说明与边界",
            "",
            "- 本分析只量化 **test 集抽样误差**：换一批同样规模的测试图，结果会怎么变。",
            "- 它**不**包含训练随机性。每个 checkpoint 仍只是单次训练的结果，"
            "换 seed 重训带来的波动不在此区间内，通常比这里的区间更大。要覆盖这一项必须多种子重训。",
            "- bootstrap 以图像为重采样单位，不受同一张图内多实例相关性的影响，"
            "但同序列、同场景的图之间仍相关，区间会偏窄。",
            "- 全部数值来自已有 checkpoint 的推理，未训练、未改权重、未动数据划分。",
            "",
        ]
    )

    summary_path = args.output_dir / "test_bootstrap_summary.csv"
    pair_path = args.output_dir / "test_bootstrap_pairs.csv"
    report_path = args.output_dir / "test_bootstrap_report.md"
    for path, rows in ((summary_path, summary_rows), (pair_path, pair_rows)):
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print()
    for row in pair_rows:
        print(
            f"  {row['pair']:<34} {row['metric']:<6} point={fmt(row['point_estimate'])} "
            f"mean={fmt(row['bootstrap_mean'])} ci=[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}] "
            f"P(>0)={row['share_positive']:.3f}"
        )
    print(f"\nSaved: {summary_path}")
    print(f"Saved: {pair_path}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
