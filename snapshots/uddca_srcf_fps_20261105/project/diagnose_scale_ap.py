#!/usr/bin/env python3
"""按目标尺度分桶的 AP 诊断：现有模型到底在哪一档目标上失效。

推理一次，把预测和 GT 都取到原图坐标系，按 GT 的**输入像素尺度**分桶算 AP。
输入像素尺度 = sqrt(w*h) * imgsz / max(W, H)，即 letterbox 之后网络实际看到的边长。

匹配逻辑与框架一致：box_iou -> 逐 IoU 阈值按 IoU 降序贪心，每个 GT 与每个预测各匹配一次，
类别不符的配对 IoU 置零（ultralytics/engine/validator.py:286 match_predictions）。
分桶口径同 COCO：只拿该桶内的 GT 做匹配目标，落在桶外的预测算 FP。

不改权重、不训练、不动数据划分；只读推理结果。
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
LOCAL_ULTRALYTICS = ROOT / "ultralytics"
if str(LOCAL_ULTRALYTICS) not in sys.path:
    sys.path.insert(0, str(LOCAL_ULTRALYTICS))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from ultralytics import YOLO  # noqa: E402
from ultralytics.utils import YAML  # noqa: E402
from ultralytics.utils.metrics import Metric, ap_per_class, box_iou  # noqa: E402

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
IOUV = np.arange(0.5, 1.0, 0.05)
RECALL_TAUS = [0.001, 0.05, 0.15, 0.25]
BUCKETS = [
    ("all", 0.0, float("inf")),
    ("<16", 0.0, 16.0),
    ("16-32", 16.0, 32.0),
    ("32-64", 32.0, 64.0),
    ("64-128", 64.0, 128.0),
    (">=128", 128.0, float("inf")),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, metavar="LABEL=PATH")
    parser.add_argument("--data", type=Path, required=True, help="数据集 YAML")
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument(
        "--ref-imgsz",
        type=int,
        default=640,
        help="分桶用的参考输入尺寸；固定为 640 才能在不同 --imgsz 之间比较同一批目标",
    )
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", default=0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "scale_ap_diagnostic")
    parser.add_argument("--tag", default="", help="报告标题里的数据集名")
    return parser.parse_args()


def resolve_dirs(data_yaml: Path, split: str) -> tuple[Path, Path]:
    data = YAML.load(str(data_yaml))
    img_dir = Path(data["path"]) / data[split]
    lab_dir = img_dir.parent.parent / "labels" / img_dir.name
    return img_dir, lab_dir


def list_images(img_dir: Path) -> list[Path]:
    paths = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    if not paths:
        raise FileNotFoundError(f"{img_dir} 下没有图片")
    return paths


def read_targets(label_path: Path, width: int, height: int, imgsz: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 (cls, xyxy 原图像素, 输入像素边长)。"""
    cls, boxes, sizes = [], [], []
    scale = imgsz / max(width, height)
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, w, h = (float(v) for v in parts[1:5])
            cls.append(int(parts[0]))
            boxes.append([(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height])
            sizes.append(((w * width * scale) * (h * height * scale)) ** 0.5)
    return (
        np.array(cls, dtype=np.int64),
        np.array(boxes, dtype=np.float64).reshape(-1, 4),
        np.array(sizes, dtype=np.float64),
    )


def match_tp(
    true_cls: np.ndarray, true_box: np.ndarray, pred_cls: np.ndarray, pred_box: np.ndarray
) -> np.ndarray:
    """(N_pred, len(IOUV)) 的布尔矩阵，口径同 engine/validator.py 的 match_predictions。"""
    correct = np.zeros((len(pred_cls), len(IOUV)), dtype=bool)
    if len(true_cls) == 0 or len(pred_cls) == 0:
        return correct
    iou = box_iou(torch.from_numpy(true_box), torch.from_numpy(pred_box)).numpy() * (
        true_cls[:, None] == pred_cls[None, :]
    )
    for i, threshold in enumerate(IOUV):
        matches = np.array(np.nonzero(iou >= threshold)).T
        if matches.shape[0]:
            if matches.shape[0] > 1:
                matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            correct[matches[:, 1].astype(int), i] = True
    return correct


def collect(model_path: Path, img_paths: list[Path], lab_dir: Path, args: argparse.Namespace):
    """逐图收 GT（按桶分组）与全部预测，返回 {bucket: [ (tp, conf, pred_cls, target_cls) ]} 与每图记录。"""
    model = YOLO(str(model_path))
    per_image = []
    stream = model.predict(
        source=[str(p) for p in img_paths],
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        rect=True,
        half=False,
        augment=False,
        device=args.device,
        verbose=False,
        stream=True,
    )
    for path, result in zip(img_paths, stream):
        with Image.open(path) as im:
            width, height = im.size
        true_cls, true_box, true_size = read_targets(lab_dir / f"{path.stem}.txt", width, height, args.ref_imgsz)
        pred_box = result.boxes.xyxy.cpu().numpy()
        pred_cls = result.boxes.cls.cpu().numpy().astype(np.int64)
        pred_conf = result.boxes.conf.cpu().numpy()
        per_image.append(
            {
                "stem": path.stem,
                "size": f"{width}x{height}",
                "long_side": max(width, height),
                "true_cls": true_cls,
                "true_box": true_box,
                "true_size": true_size,
                "pred_cls": pred_cls,
                "pred_box": pred_box,
                "pred_conf": pred_conf,
            }
        )
    return per_image


def bucket_ap(per_image: list[dict], low: float, high: float) -> Optional[dict]:
    """该尺度桶上的 mAP50 / mAP50-95，用框架自身的 ap_per_class 算。"""
    tp, conf, pred_cls, true_cls = [], [], [], []
    n_true = 0
    for rec in per_image:
        mask = (rec["true_size"] >= low) & (rec["true_size"] < high)
        sel_cls, sel_box = rec["true_cls"][mask], rec["true_box"][mask]
        n_true += int(mask.sum())
        if len(rec["pred_cls"]) == 0:
            continue
        tp.append(match_tp(sel_cls, sel_box, rec["pred_cls"], rec["pred_box"]))
        conf.append(rec["pred_conf"])
        pred_cls.append(rec["pred_cls"])
        true_cls.append(sel_cls)
    if n_true == 0 or not tp:
        return None
    tp = np.concatenate(tp, 0)
    conf = np.concatenate(conf, 0)
    pred_cls = np.concatenate(pred_cls, 0)
    true_cls = np.concatenate(true_cls, 0)
    metric = Metric()
    metric.update(ap_per_class(tp, conf, pred_cls, true_cls)[2:])
    return {"n_true": n_true, "map50": float(metric.map50), "map": float(metric.map)}


def match_pairs(
    true_cls: np.ndarray, true_box: np.ndarray, pred_cls: np.ndarray, pred_box: np.ndarray, threshold: float
) -> np.ndarray:
    """框架贪心匹配下的 (gt_idx, pred_idx) 配对；全部 GT 都是匹配目标，不受分桶口径影响。"""
    if len(true_cls) == 0 or len(pred_cls) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    iou = box_iou(torch.from_numpy(true_box), torch.from_numpy(pred_box)).numpy() * (
        true_cls[:, None] == pred_cls[None, :]
    )
    matches = np.array(np.nonzero(iou >= threshold)).T
    if matches.shape[0] > 1:
        matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
    return matches.astype(np.int64)


def bucket_recall(per_image: list[dict], thresholds: list[float]) -> dict:
    """每桶 TP 的置信度分布与 recall@τ，用原生匹配口径，避开分桶 FP 归属的 artifact。"""
    n_gt = {name: 0 for name, _, _ in BUCKETS}
    tp_conf = {name: [] for name, _, _ in BUCKETS}
    n_pred = 0
    for rec in per_image:
        n_pred += len(rec["pred_cls"])
        for name, low, high in BUCKETS:
            n_gt[name] += int(((rec["true_size"] >= low) & (rec["true_size"] < high)).sum())
        for gi, pi in match_pairs(rec["true_cls"], rec["true_box"], rec["pred_cls"], rec["pred_box"], 0.5):
            size = rec["true_size"][gi]
            tp_conf["all"].append(rec["pred_conf"][pi])
            for name, low, high in BUCKETS[1:]:  # 跳开 all，否则永远先命中它
                if low <= size < high:
                    tp_conf[name].append(rec["pred_conf"][pi])
                    break
    rows = {}
    for name, _, _ in BUCKETS:
        confs = np.array(tp_conf[name])
        rows[name] = {
            "n_gt": n_gt[name],
            "n_tp": len(confs),
            "median_conf": float(np.median(confs)) if len(confs) else None,
            "recall": {
                t: (float((confs >= t).sum() / n_gt[name]) if len(confs) and n_gt[name] else None)
                for t in thresholds
            },
        }
    return {"buckets": rows, "n_pred": n_pred}


def proposal_stats(per_image: list[dict], low: float, high: float) -> Optional[dict]:
    """该桶的 GT 上「有没有同类预测覆盖」+ 最佳匹配的框误差分解。"""
    best_ious: list[float] = []
    offs: list[float] = []  # 中心偏移 / GT 对角线
    wrats: list[float] = []  # w_pred / w_gt
    hrats: list[float] = []  # h_pred / h_gt
    for rec in per_image:
        mask = (rec["true_size"] >= low) & (rec["true_size"] < high)
        sel_cls, sel_box = rec["true_cls"][mask], rec["true_box"][mask]
        if len(sel_cls) == 0:
            continue
        if len(rec["pred_cls"]) == 0:
            best_ious.extend([0.0] * len(sel_cls))
            continue
        iou = box_iou(torch.from_numpy(sel_box), torch.from_numpy(rec["pred_box"])).numpy() * (
            sel_cls[:, None] == rec["pred_cls"][None, :]
        )
        best = iou.max(axis=1)
        best_ious.extend(best.tolist())
        # 误差分解只在 IoU>=0.5 上做：低于此，"最佳预测"未必真指向同一个目标，比值没意义
        for row, col in enumerate(iou.argmax(axis=1)):
            if best[row] < 0.5:
                continue
            g, p = sel_box[row], rec["pred_box"][col]
            gw, gh = g[2] - g[0], g[3] - g[1]
            offs.append(
                float(np.hypot((p[0] + p[2]) / 2 - (g[0] + g[2]) / 2, (p[1] + p[3]) / 2 - (g[1] + g[3]) / 2))
                / float(np.hypot(gw, gh))
            )
            wrats.append((p[2] - p[0]) / gw)
            hrats.append((p[3] - p[1]) / gh)
    if not best_ious:
        return None
    best = np.array(best_ious)
    matched = best[best >= 0.5]
    return {
        "n": len(best),
        "share_50": float((best >= 0.5).mean()),
        "share_10": float((best >= 0.1).mean()),
        "share_none": float((best < 0.1).mean()),
        "median_iou": float(np.median(best)),
        "n_matched": len(matched),
        "median_off": float(np.median(offs)) if offs else None,
        "p75_off": float(np.percentile(offs, 75)) if offs else None,
        "p90_off": float(np.percentile(offs, 90)) if offs else None,
        "median_wrat": float(np.median(wrats)) if wrats else None,
        "median_hrat": float(np.median(hrats)) if hrats else None,
        "share_tight": float((matched < 0.75).mean()) if len(matched) else None,
        "share_loose": float((matched >= 0.9).mean()) if len(matched) else None,
    }


def group_key(rec: dict) -> str:
    return "4K(>=3840)" if rec["long_side"] >= 3840 else ("1080p(1920)" if rec["long_side"] >= 1920 else "<=720p")


def fmt(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:.5f}"


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    img_dir, lab_dir = resolve_dirs(args.data, args.split)
    img_paths = list_images(img_dir)
    print(f"[data] {img_dir}  ({len(img_paths)} 张)  labels={lab_dir}")

    lines = [
        "# 按目标尺度分桶的 AP 诊断",
        "",
        f"- 数据集：`{args.data}`，split=`{args.split}`，{len(img_paths)} 张图",
        f"- 评价协议：imgsz={args.imgsz}、conf={args.conf}、NMS IoU={args.iou}、max_det={args.max_det}、rect=True、FP32、无 TTA",
        f"- 尺度口径：GT 的 sqrt(w*h) × ref_imgsz/max(W,H)，参考尺寸 ref_imgsz={args.ref_imgsz}"
        f"（实际推理 imgsz={args.imgsz}）；固定 ref_imgsz 才能跨 imgsz 比较同一批目标",
        "- 匹配与 AP 均沿用框架自身实现（`match_predictions` 的贪心 + `ap_per_class`）；"
        "分桶口径同 COCO：只用桶内 GT 作匹配目标，桶外预测计 FP",
        "",
    ]

    for spec in args.model:
        label, _, raw = spec.partition("=")
        print(f"[predict] {label} <- {raw}")
        per_image = collect(Path(raw).resolve(), img_paths, lab_dir, args)

        lines.append(f"## {label}")
        lines.append("")
        lines.append("| 尺度桶(输入px) | GT 数 | 占比 | AP50 | AP50-95 |")
        lines.append("|---|---:|---:|---:|---:|")
        total = sum(int(((r["true_size"] >= 0) & (r["true_size"] < float("inf"))).sum()) for r in per_image)
        for name, low, high in BUCKETS:
            row = bucket_ap(per_image, low, high)
            if row is None:
                continue
            share = 100 * row["n_true"] / total
            print(f"  {name:>7}: n={row['n_true']:6d} ({share:5.1f}%)  AP50={fmt(row['map50'])}  AP50-95={fmt(row['map'])}")
            lines.append(f"| {name} | {row['n_true']} | {share:.1f}% | {fmt(row['map50'])} | {fmt(row['map'])} |")
        lines.append("")

        lines.append("### 按原图分辨率分组（整体，不分尺度）")
        lines.append("")
        lines.append("| 原图长边 | 图片数 | GT 数 | AP50 | AP50-95 |")
        lines.append("|---|---:|---:|---:|---:|")
        for key in ("4K(>=3840)", "1080p(1920)", "<=720p"):
            subset = [r for r in per_image if group_key(r) == key]
            if not subset:
                continue
            row = bucket_ap(subset, 0.0, float("inf"))
            n_gt = sum(len(r["true_cls"]) for r in subset)
            print(f"  {key:>12}: imgs={len(subset):4d} gt={n_gt:6d} AP50-95={fmt(row['map'])}")
            lines.append(f"| {key} | {len(subset)} | {n_gt} | {fmt(row['map50'])} | {fmt(row['map'])} |")
        lines.append("")
        print(f"  自检：全量 AP50={fmt(bucket_ap(per_image, 0.0, float('inf'))['map50'])} "
              f"AP50-95={fmt(bucket_ap(per_image, 0.0, float('inf'))['map'])}  （应与官方报告值一致）")

        lines.append("### 该桶 GT 上有没有同类预测覆盖")
        lines.append("")
        lines.append("每行取桶内每个 GT 与**同类**预测的最大 IoU（conf 门槛 {:.3f}，即模型吐出的全部候选）。".format(args.conf))
        lines.append("「无覆盖」= 最大 IoU < 0.1，模型在该目标处基本没吐东西。")
        lines.append("")
        lines.append("| 尺度桶(输入px) | GT 数 | IoU≥0.5 | IoU≥0.1 | 无覆盖(<0.1) | 最大IoU中位数 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for name, low, high in BUCKETS:
            row = proposal_stats(per_image, low, high)
            if row is None:
                continue
            print(f"  {name:>7}: n={row['n']:6d}  IoU>=.5={row['share_50']:.3f}  "
                  f"IoU>=.1={row['share_10']:.3f}  none={row['share_none']:.3f}  medIoU={row['median_iou']:.3f}")
            lines.append(
                f"| {name} | {row['n']} | {row['share_50']:.1%} | {row['share_10']:.1%} | "
                f"{row['share_none']:.1%} | {row['median_iou']:.3f} |"
            )
        lines.append("")

        lines.append("### 框误差分解（仅 IoU≥0.5 的最佳匹配）")
        lines.append("")
        lines.append("中心偏移按 GT 对角线归一化；w/h 比值 = 预测边长 / GT 边长，1.0 为无系统偏差。")
        lines.append("「紧匹配」= IoU ∈ [0.5, 0.75)，这批框虽然命中但精度差，是 mAP50-95 的主要流失处。")
        lines.append("")
        lines.append(
            "| 尺度桶(输入px) | 匹配数 | 中心偏移/对角 p50 | p75 | p90 | w比(中位) | h比(中位) | 紧匹配[.5,.75) | 松匹配≥0.9 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, low, high in BUCKETS:
            row = proposal_stats(per_image, low, high)
            if row is None or row["median_off"] is None:
                continue
            print(f"  {name:>7}: nm={row['n_matched']:5d}  off p50/p90={row['median_off']:.3f}/{row['p90_off']:.3f}  "
                  f"w={row['median_wrat']:.3f}  h={row['median_hrat']:.3f}  "
                  f"tight={row['share_tight']:.1%}  loose={row['share_loose']:.1%}")
            lines.append(
                f"| {name} | {row['n_matched']} | {row['median_off']:.3f} | {row['p75_off']:.3f} | "
                f"{row['p90_off']:.3f} | {row['median_wrat']:.3f} | {row['median_hrat']:.3f} | "
                f"{row['share_tight']:.1%} | {row['share_loose']:.1%} |"
            )
        lines.append("")

        rc = bucket_recall(per_image, RECALL_TAUS)
        lines.append("### 每桶 TP 的置信度分布（原生匹配口径，与分桶 AP 的 FP 归属无关）")
        lines.append("")
        lines.append(
            f"全测试集共 {rc['n_pred']} 个预测（conf≥{args.conf}，即模型吐出的全部候选），"
            f"GT 共 {sum(v['n_gt'] for v in rc['buckets'].values())} 个。"
            "recall@τ = 该桶中被 IoU≥0.5 匹配到、且预测置信度 ≥τ 的 GT 占比。"
        )
        lines.append("若小目标的 TP 置信度系统性低于大目标，说明它们是**被排到后面**（排序问题）；"
                     "若各桶 TP 置信度分布接近，则分桶 AP 的差距主要来自 FP 归属口径。")
        lines.append("")
        header = "| 尺度桶(输入px) | GT 数 | TP 数 | TP 置信度中位数 | " + " | ".join(f"recall@{t}" for t in RECALL_TAUS) + " |"
        lines.append(header)
        lines.append("|---|---:|---:|---:|" + "---:|" * len(RECALL_TAUS))
        for name, _, _ in BUCKETS:
            row = rc["buckets"][name]
            recalls = " | ".join(
                "—" if row["recall"][t] is None else f"{row['recall'][t]:.1%}" for t in RECALL_TAUS
            )
            med = "—" if row["median_conf"] is None else f"{row['median_conf']:.3f}"
            print(f"  {name:>7}: gt={row['n_gt']:5d} tp={row['n_tp']:5d} medconf={med}  "
                  + "  ".join(f"R@{t}={row['recall'][t]}" for t in RECALL_TAUS if row["recall"][t] is not None))
            lines.append(f"| {name} | {row['n_gt']} | {row['n_tp']} | {med} | {recalls} |")
        lines.append("")

    report = args.output_dir / f"scale_ap_{args.tag or args.split}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved: {report}")


if __name__ == "__main__":
    main()
