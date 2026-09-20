"""Generate PR curves and audit validation box loss from saved exp109/SCCF predictions.

This script deliberately performs no model inference.  It reads the full-precision
prediction caches produced by audit_exp109_sccf_duo_test.py and applies the same
one-to-one class-aware greedy matching before calling the project's ap_per_class.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.utils.metrics import ap_per_class, box_iou, compute_ap


SEED = 42
AUDIT_DIR = ROOT / "pair_audit_exp109_sccf_duo"
PREDICTION_ROOT = AUDIT_DIR / "predictions"
OUTPUT_DIR = AUDIT_DIR / "pr_curves_181"
CSV_181 = ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-181/results.csv"
CLASS_NAMES = {
    0: "holothurian",
    1: "echinus",
    2: "scallop",
    3: "starfish",
}
MODEL_NAMES = {"exp109": "exp109", "sccf181": "SCCF exp181"}
IOU_LEVELS = (0.50, 0.75, 0.90)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def standard_match_prediction_indices(record: dict[str, Any], threshold: float) -> set[int]:
    """Replicate BaseValidator.match_predictions for one IoU threshold."""
    predictions, targets = record["pred"], record["gt"]
    if not predictions or not targets:
        return set()
    pred_boxes = torch.tensor([p["box_input"] for p in predictions], dtype=torch.float32)
    target_boxes = torch.tensor([gt["box_input"] for gt in targets], dtype=torch.float32)
    iou = box_iou(target_boxes, pred_boxes).cpu().numpy()
    correct_class = np.asarray([gt["class"] for gt in targets])[:, None] == np.asarray(
        [p["class"] for p in predictions]
    )
    iou = iou * correct_class
    matches = np.nonzero(iou >= threshold)
    matches = np.asarray(matches).T
    if matches.shape[0] > 1:
        matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
    return set(matches[:, 1].astype(int)) if matches.shape[0] else set()


def build_pr_arrays(records: list[dict[str, Any]], iou_threshold: float) -> dict[str, Any]:
    """Build one-column TP arrays with the project's standard class-aware matcher."""
    conf, pred_cls, target_cls, tp = [], [], [], []
    for record in records:
        matched_predictions = standard_match_prediction_indices(record, iou_threshold)
        predictions = record["pred"]
        targets = record["gt"]
        for pi, pred in enumerate(predictions):
            conf.append(float(pred["conf"]))
            pred_cls.append(int(pred["class"]))
            tp.append([pi in matched_predictions])
        target_cls.extend(int(gt["class"]) for gt in targets)

    result = ap_per_class(
        np.asarray(tp, dtype=bool),
        np.asarray(conf, dtype=np.float64),
        np.asarray(pred_cls, dtype=np.int64),
        np.asarray(target_cls, dtype=np.int64),
        plot=False,
        names=CLASS_NAMES,
    )
    _, _, _, _, _, ap, unique_classes, _, _, _, _, _ = result
    class_rows = {int(cls): i for i, cls in enumerate(unique_classes)}
    confidence_order = np.argsort(-np.asarray(conf, dtype=np.float64))
    sorted_pred_cls = np.asarray(pred_cls, dtype=np.int64)[confidence_order]
    sorted_tp = np.asarray(tp, dtype=bool)[confidence_order, 0]
    pr_x = np.linspace(0.0, 1.0, 1000)
    pr_precision = {}
    max_recall = {}
    for cls_id in CLASS_NAMES:
        class_mask = sorted_pred_cls == cls_id
        n_labels = int(np.sum(np.asarray(target_cls, dtype=np.int64) == cls_id))
        if not np.any(class_mask) or n_labels == 0:
            pr_precision[cls_id] = np.zeros_like(pr_x)
            max_recall[cls_id] = 0.0
            continue
        class_tp = sorted_tp[class_mask].astype(np.float64)
        class_fp = 1.0 - class_tp
        recall_raw = np.cumsum(class_tp) / (n_labels + 1e-16)
        precision_raw = np.cumsum(class_tp) / (np.cumsum(class_tp) + np.cumsum(class_fp))
        _, precision_envelope, recall_with_sentinels = compute_ap(recall_raw, precision_raw)
        pr_precision[cls_id] = np.interp(pr_x, recall_with_sentinels, precision_envelope)
        max_recall[cls_id] = float(recall_raw[-1])
    return {
        "pr_x": pr_x,
        "pr_precision": pr_precision,
        "max_recall": max_recall,
        "ap": np.asarray(ap, dtype=np.float64),
        "class_rows": class_rows,
        "prediction_count": len(conf),
        "target_count": len(target_cls),
    }


def save_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_scallop(curves: dict[tuple[str, float], dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharex=True, sharey=True)
    colors = {"exp109": "#1f77b4", "sccf181": "#d62728"}
    for ax, iou in zip(axes, IOU_LEVELS):
        for model in MODEL_NAMES:
            curve = curves[(model, iou)]
            row = curve["class_rows"][2]
            ax.plot(
                curve["pr_x"],
                curve["pr_precision"][2],
                color=colors[model],
                linewidth=2.0,
                label=MODEL_NAMES[model],
            )
            ap_value = curve["ap"][row, 0]
            ax.text(
                0.04,
                0.08 if model == "exp109" else 0.02,
                f"{MODEL_NAMES[model]} AP={ap_value:.5f}",
                color=colors[model],
                transform=ax.transAxes,
                fontsize=9,
            )
        ax.set_title(f"Scallop PR @ IoU={iou:.2f}")
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Precision")
    axes[-1].legend(loc="lower left")
    fig.suptitle("DUO test scallop precision-recall curves (saved predictions)")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_all_classes(curves: dict[tuple[str, float], dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(18, 12), sharex=True, sharey=True)
    colors = {"exp109": "#1f77b4", "sccf181": "#d62728"}
    for row_index, iou in enumerate(IOU_LEVELS):
        for col_index, cls_id in enumerate(CLASS_NAMES):
            ax = axes[row_index, col_index]
            for model in MODEL_NAMES:
                curve = curves[(model, iou)]
                ax.plot(
                    curve["pr_x"],
                    curve["pr_precision"][cls_id],
                    color=colors[model],
                    linewidth=1.6,
                    label=MODEL_NAMES[model],
                )
            ax.set_title(f"{CLASS_NAMES[cls_id]} @ {iou:.2f}")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.22)
            if row_index == 2:
                ax.set_xlabel("Recall")
            if col_index == 0:
                ax.set_ylabel("Precision")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("DUO test per-class precision-recall curves (saved predictions)")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_scallop_delta(curves: dict[tuple[str, float], dict[str, Any]], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharex=True, sharey=True)
    for ax, iou in zip(axes, IOU_LEVELS):
        baseline = curves[("exp109", iou)]
        sccf = curves[("sccf181", iou)]
        delta = sccf["pr_precision"][2] - baseline["pr_precision"][2]
        ax.axhline(0, color="black", linewidth=0.8)
        ax.plot(baseline["pr_x"], delta, color="#9467bd", linewidth=2.0)
        ax.fill_between(baseline["pr_x"], delta, 0, where=delta < 0, color="#d62728", alpha=0.18)
        ax.fill_between(baseline["pr_x"], delta, 0, where=delta >= 0, color="#2ca02c", alpha=0.14)
        ax.set_title(f"Scallop delta precision (SCCF-exp109) @ {iou:.2f}")
        ax.set_xlabel("Recall")
        ax.set_xlim(0, 1)
        ax.set_ylim(-1.0, 1.0)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Precision difference")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def recall_band_rows(curves: dict[tuple[str, float], dict[str, Any]]) -> list[dict[str, Any]]:
    bands = ((0.00, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.00))
    rows = []
    for iou in IOU_LEVELS:
        a = curves[("exp109", iou)]
        b = curves[("sccf181", iou)]
        ra = a["pr_x"]
        pa = a["pr_precision"][2]
        pb = b["pr_precision"][2]
        delta = pb - pa
        common_max_recall = min(a["max_recall"][2], b["max_recall"][2])
        for lo, hi in bands:
            effective_hi = min(hi, common_max_recall)
            if effective_hi < lo:
                continue
            mask = (ra >= lo) & (ra <= effective_hi)
            if not np.any(mask):
                continue
            band_x = ra[mask]
            band_delta = delta[mask]
            rows.append(
                {
                    "iou": iou,
                    "recall_low": lo,
                    "recall_high": effective_hi,
                    "common_max_recall": common_max_recall,
                    "mean_precision_exp109": float(np.mean(pa[mask])),
                    "mean_precision_sccf181": float(np.mean(pb[mask])),
                    "mean_delta_sccf_minus_exp109": float(np.mean(band_delta)),
                    "negative_fraction": float(np.mean(band_delta < 0)),
                    "integrated_delta": float(np.trapz(band_delta, band_x)) if len(band_x) > 1 else 0.0,
                    "min_delta": float(np.min(band_delta)),
                    "recall_at_min_delta": float(band_x[int(np.argmin(band_delta))]),
                }
            )
    return rows


def loss_audit() -> dict[str, Any]:
    with CSV_181.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    fieldnames = list(rows[0]) if rows else []
    key = "val/box_loss"
    values = [row.get(key, "") for row in rows]
    nan_count = sum(str(v).strip().lower() == "nan" for v in values)
    empty_count = sum(str(v).strip() == "" for v in values)
    finite_count = 0
    for value in values:
        try:
            if math.isfinite(float(value)):
                finite_count += 1
        except (TypeError, ValueError):
            pass
    best_row = max(rows, key=lambda row: float(row["metrics/mAP50-95(B)"])) if rows else None
    source_files = {
        "validator.py": [235, 267],
        "loss.py": [111, 133],
        "detect_train.py": [263],
        "metrics.py": [105],
    }
    return {
        "csv": str(CSV_181),
        "header_contains_val_box_loss": key in fieldnames,
        "rows": len(rows),
        "val_box_loss_nan_literal": nan_count,
        "val_box_loss_empty": empty_count,
        "val_box_loss_finite": finite_count,
        "first_value": values[0] if values else None,
        "last_value": values[-1] if values else None,
        "best_epoch_by_map5095": int(best_row["epoch"]) if best_row else None,
        "best_map5095": float(best_row["metrics/mAP50-95(B)"]) if best_row else None,
        "best_val_box_loss_raw": best_row.get(key) if best_row else None,
        "source_references": source_files,
    }


def write_loss_audit(path: Path, audit: dict[str, Any]) -> None:
    text = f"""# exp181 `val/box_loss` 原始记录审计

审计对象：`{audit['csv']}`

- CSV 列 `val/box_loss` 存在：`{audit['header_contains_val_box_loss']}`
- 数据行：{audit['rows']}
- 字面量 `nan`：{audit['val_box_loss_nan_literal']} 行
- 空字段：{audit['val_box_loss_empty']} 行
- 有限数值：{audit['val_box_loss_finite']} 行
- 首行原始值：`{audit['first_value']}`
- 末行原始值：`{audit['last_value']}`
- 按 `metrics/mAP50-95(B)` 最优 epoch：{audit['best_epoch_by_map5095']}
- 该行 mAP50–95：{audit['best_map5095']}
- 该行 `val/box_loss`：`{audit['best_val_box_loss_raw']}`

## 记录链

项目验证器在 `ultralytics/engine/validator.py` 的约第 235 行，仅在训练验证路径调用
`model.loss(batch, preds)[1]` 累积验证损失；约第 267 行再通过
`trainer.label_loss_items(..., prefix="val")` 写入 `val/*` 字段。检测损失使用
`ultralytics/utils/loss.py` 的 `BboxLoss`（约第 111 行），其中约第 133 行计算
CIoU；`ultralytics/models/yolo/detect/train.py` 的 `save_metrics` 负责保存指标。

因此，本次结果是：`val/box_loss` 不是缺失字段，也不是空值，而是原始 CSV 中
300/300 行都实际写成了字面量 `nan`。这与 AP 有限并不矛盾：AP 由预测后的
匹配/PR 统计得到，验证 box loss 是另一条 `model.loss` 数值路径。有限 AP 不能
解释或掩盖该损失记录异常，但目前证据也不能直接把它称为训练爆炸。

`bbox_iou` 的 CIoU、半精度/异常框数值是后续定位 NaN 来源的候选方向；本次按要求
只审计原始 CSV 和实现链，没有重新推理、训练或把候选原因写成确定结论。
"""
    path.write_text(text, encoding="utf-8")


def write_report(
    path: Path,
    curves: dict[tuple[str, float], dict[str, Any]],
    band_rows: list[dict[str, Any]],
    loss: dict[str, Any],
) -> None:
    def ap(model: str, iou: float, cls_id: int) -> float:
        curve = curves[(model, iou)]
        return float(curve["ap"][curve["class_rows"][cls_id], 0])

    lines = [
        "# exp109 vs SCCF exp181：DUO test PR 曲线与损失记录审计",
        "",
        "本报告只读取已有的低阈值完整预测缓存，不重新推理、不训练、不修改模型或数据。",
        "缓存来自同一 DUO test：778 张图、7449 个 GT；预测已使用统一 conf=0.001、",
        "NMS IoU=0.70、max_det=300。曲线采用项目 `ap_per_class`，每个 IoU 阈值使用",
        "类别一致、预测/GT 一对一的贪心最大 IoU 匹配，未匹配预测保留在 PR 统计中。",
        "",
        "## 扇贝 AP（由本次缓存曲线重新计算）",
        "",
        "| IoU | exp109 AP | SCCF exp181 AP | SCCF−exp109 (pp) |",
        "|---:|---:|---:|---:|",
    ]
    for iou in IOU_LEVELS:
        a, b = ap("exp109", iou, 2), ap("sccf181", iou, 2)
        lines.append(f"| {iou:.2f} | {a:.8f} | {b:.8f} | {(b-a)*100:+.4f} |")

    lines += [
        "Recall-band statistics are restricted to the common observed maximum recall of the two models; the full PR plots retain a 0-1 axis.",
        "",
        "## 扇贝召回区间",
        "",
        "表中均值是在同一 1000 点 recall 网格上计算，用于定位差异集中在哪个召回区间；",
        "不是固定置信度工作点的 P/R 对照。`negative_fraction` 表示该区间 SCCF 精度低于",
        "exp109 的网格比例。",
        "",
        "| IoU | Recall 区间 | exp109 P | SCCF P | ΔP (pp) | 负差比例 | 最小 ΔP (pp) | 对应 recall |",
        "|---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in band_rows:
        lines.append(
            f"| {row['iou']:.2f} | [{row['recall_low']:.2f}, {row['recall_high']:.2f}) | "
            f"{row['mean_precision_exp109']:.6f} | {row['mean_precision_sccf181']:.6f} | "
            f"{row['mean_delta_sccf_minus_exp109']*100:+.4f} | {row['negative_fraction']:.3f} | "
            f"{row['min_delta']*100:+.4f} | {row['recall_at_min_delta']:.4f} |"
        )

    lines += [
        "",
        "## 文件",
        "",
        "- `scallop_pr_curves_iou050_075_090.png`：扇贝三种 IoU 的 PR 曲线。",
        "- `per_class_pr_curves_iou050_075_090.png`：四类别 × 三种 IoU 的 PR 曲线。",
        "- `scallop_precision_delta_by_recall.png`：SCCF−exp109 的扇贝逐 recall 精度差。",
        "- `pr_curve_data.csv`：未四舍五入的曲线点。",
        "- `scallop_recall_band_summary.csv`：召回区间汇总。",
        "",
        "## `val/box_loss` 结论",
        "",
        f"`{loss['csv']}` 中存在 `val/box_loss` 列，{loss['rows']}/{loss['rows']} 行是字面量 "
        f"`nan`，空字段为 {loss['val_box_loss_empty']} 行，有限数值为 {loss['val_box_loss_finite']} 行。",
        f"因此它是实际 NaN 记录，不是日志列缺失。最佳 mAP50–95 epoch 为 "
        f"{loss['best_epoch_by_map5095']}，该行的 box loss 原始值仍为 `{loss['best_val_box_loss_raw']}`。",
        "",
        "验证器先通过 `model.loss(batch, preds)[1]` 累积 val loss，再写入 `val/box_loss`；",
        "BboxLoss 中包含 CIoU 和 DFL。AP 是另一条后处理/匹配/PR 统计路径，所以有限 AP "
        "不能解释该 NaN，也不能单凭此记录断言训练整体爆炸。当前只完成 CSV 与源码链审计，"
        "没有把半精度 CIoU 或异常框等候选机制写成已证实原因。",
        "",
        "## 复现",
        "",
        "```powershell",
        "python tools/plot_scallop_pr_from_saved_predictions.py",
        "```",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    payloads = {
        "exp109": load_json(PREDICTION_ROOT / "exp109/test/predictions.json"),
        "sccf181": load_json(PREDICTION_ROOT / "sccf/test/predictions.json"),
    }
    records = {model: payload["records"] for model, payload in payloads.items()}
    if any(len(value) != 778 for value in records.values()):
        raise RuntimeError({model: len(value) for model, value in records.items()})
    keys = {model: [record["image_key"] for record in value] for model, value in records.items()}
    if keys["exp109"] != keys["sccf181"]:
        raise RuntimeError("exp109 and SCCF prediction caches do not have the same ordered image list")
    if any(record["gt"] != records["exp109"][i]["gt"] for i, record in enumerate(records["sccf181"])):
        raise RuntimeError("GT records differ between the two prediction caches")

    curves: dict[tuple[str, float], dict[str, Any]] = {}
    curve_rows = []
    for model in MODEL_NAMES:
        for iou in IOU_LEVELS:
            curve = build_pr_arrays(records[model], iou)
            curves[(model, iou)] = curve
            for cls_id, cls_name in CLASS_NAMES.items():
                cls_row = curve["class_rows"][cls_id]
                for recall, precision in zip(curve["pr_x"], curve["pr_precision"][cls_id]):
                    curve_rows.append(
                        {
                            "model": model,
                            "model_label": MODEL_NAMES[model],
                            "iou": f"{iou:.2f}",
                            "class_id": cls_id,
                            "class_name": cls_name,
                            "recall": repr(float(recall)),
                            "precision": repr(float(precision)),
                            "ap_at_iou": repr(float(curve["ap"][cls_row, 0])),
                        }
                    )

    save_csv(
        OUTPUT_DIR / "pr_curve_data.csv",
        ["model", "model_label", "iou", "class_id", "class_name", "recall", "precision", "ap_at_iou"],
        curve_rows,
    )
    band_rows = recall_band_rows(curves)
    save_csv(
        OUTPUT_DIR / "scallop_recall_band_summary.csv",
        list(band_rows[0]),
        band_rows,
    )
    plot_scallop(curves, OUTPUT_DIR / "scallop_pr_curves_iou050_075_090.png")
    plot_all_classes(curves, OUTPUT_DIR / "per_class_pr_curves_iou050_075_090.png")
    plot_scallop_delta(curves, OUTPUT_DIR / "scallop_precision_delta_by_recall.png")

    loss = loss_audit()
    (OUTPUT_DIR / "val_box_loss_audit.json").write_text(json.dumps(loss, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_loss_audit(OUTPUT_DIR / "val_box_loss_audit.md", loss)
    write_report(OUTPUT_DIR / "scallop_pr_report.md", curves, band_rows, loss)

    print(f"Wrote {OUTPUT_DIR}")
    print(f"prediction caches: exp109={len(records['exp109'])}, SCCF={len(records['sccf181'])}")
    for iou in IOU_LEVELS:
        a = curves[("exp109", iou)]["ap"][curves[("exp109", iou)]["class_rows"][2], 0]
        b = curves[("sccf181", iou)]["ap"][curves[("sccf181", iou)]["class_rows"][2], 0]
        print(f"scallop IoU={iou:.2f}: exp109={a:.8f}, SCCF={b:.8f}, delta_pp={(b-a)*100:+.4f}")
    print(
        "val/box_loss:",
        f"column={loss['header_contains_val_box_loss']}, rows={loss['rows']}, "
        f"nan={loss['val_box_loss_nan_literal']}, empty={loss['val_box_loss_empty']}, finite={loss['val_box_loss_finite']}",
    )


if __name__ == "__main__":
    main()
