#!/usr/bin/env python3
"""Measure DFL entropy, IoU and class confidence on actual val TAL positives."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.audit_tal_candidate_coverage_v2 import AssignerCapture, bootstrap_local_ultralytics, make_loader, prediction_dict


def aligned_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    left_top = torch.maximum(a[:, :2], b[:, :2])
    right_bottom = torch.minimum(a[:, 2:], b[:, 2:])
    intersection = (right_bottom - left_top).clamp_min(0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    return intersection / (area_a + area_b - intersection + 1e-9)


def summarize(rows: list[dict], name: str) -> dict:
    values = {key: np.asarray([r[key] for r in rows], dtype=np.float64) for key in ("iou", "entropy", "confidence", "max_confidence")}
    def corr(x: str) -> float | None:
        result = float(spearmanr(values[x], values["iou"]).statistic) if len(rows) > 2 else float("nan")
        return result if np.isfinite(result) else None
    groups = {}
    for label, mask in (("iou_ge_075", values["iou"] >= .75), ("iou_050_075", (values["iou"] >= .5) & (values["iou"] < .75)), ("iou_lt_050", values["iou"] < .5)):
        subset = values["entropy"][mask]
        scores = values["confidence"][mask]
        groups[label] = {"n": int(mask.sum()), "entropy_mean": float(subset.mean()) if len(subset) else None,
                         "entropy_median": float(np.median(subset)) if len(subset) else None,
                         "confidence_mean": float(scores.mean()) if len(scores) else None,
                         "confidence_median": float(np.median(scores)) if len(scores) else None}
    groups["iou_lt_050"]["entropy_gt_mid_gt_high"] = (groups["iou_lt_050"]["entropy_mean"] > groups["iou_050_075"]["entropy_mean"] > groups["iou_ge_075"]["entropy_mean"]) if all(groups[g]["n"] for g in ("iou_lt_050", "iou_050_075", "iou_ge_075")) else None
    return {"name": name, "positive_count": len(rows), "image_count": len(set(r["image"] for r in rows)),
            "spearman_entropy_iou": corr("entropy"), "spearman_gt_class_confidence_iou": corr("confidence"),
            "spearman_max_class_confidence_iou": corr("max_confidence"), "groups": groups}


def analyze(name: str, weights: Path, data: Path, device: str, batch_size: int, out: Path) -> dict:
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG

    if not weights.is_file() or not data.is_file():
        raise FileNotFoundError(f"Missing weights or data: {weights}, {data}")
    dev = torch.device(f"cuda:{device}" if device != "cpu" and torch.cuda.is_available() else "cpu")
    model = YOLO(str(weights)).model.to(dev).float().eval()
    criterion = model.init_criterion()
    criterion.hyp = get_cfg(DEFAULT_CFG, overrides=model.args)
    args = argparse.Namespace(imgsz=640, batch=batch_size, device=device, workers=0)
    loader, _, _ = make_loader(model, data, args)
    capture = AssignerCapture(criterion.assigner)
    capture.install()
    rows: list[dict] = []
    image_count = 0
    zero_positive_images = 0
    try:
        with torch.inference_mode():
            for raw_batch in tqdm(loader, desc=f"{name} val TAL", disable=not sys.stderr.isatty()):
                batch = {k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in raw_batch.items()}
                batch["img"] = batch["img"].float().div_(255)
                output = model(batch["img"])
                pred = prediction_dict(output)
                capture.latest = None
                criterion(output, batch)
                c = capture.latest
                if c is None:
                    raise RuntimeError("Real criterion did not invoke TAL")
                fg = c["fg_mask"].bool()
                image_count += len(batch["im_file"])
                zero_positive_images += int((~fg.any(1)).sum().item())
                if not bool(fg.any()):
                    continue
                logits = pred["boxes"].permute(0, 2, 1).contiguous().view(fg.shape[0], fg.shape[1], 4, criterion.reg_max)
                probs = logits.float().softmax(-1)
                entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean(-1) / np.log(criterion.reg_max)
                batch_ids, anchors = torch.where(fg)
                classes = c["target_labels"][batch_ids, anchors].long()
                if not bool(((classes >= 0) & (classes < criterion.nc)).all()):
                    raise RuntimeError("Invalid positive class index")
                ious = aligned_iou(c["pred_bboxes"][fg].float(), c["target_bboxes"][fg].float())
                conf = c["pred_scores"][batch_ids, anchors, classes].float()
                max_conf = c["pred_scores"][fg].float().amax(-1)
                levels = [int(f.shape[-2] * f.shape[-1]) for f in pred["feats"]]
                boundaries = torch.as_tensor(np.cumsum(levels[:-1]), device=dev)
                scale = torch.bucketize(anchors, boundaries, right=True) + 3
                columns = [x.detach().cpu().numpy() for x in (batch_ids, anchors, classes, scale, ious, entropy[fg], conf, max_conf)]
                for bi, anchor, cls, level, iou, ent, score, max_score in zip(*columns):
                    rows.append({"image": Path(batch["im_file"][int(bi)]).name, "anchor": int(anchor), "class": int(cls), "scale": f"P{int(level)}",
                                 "iou": float(iou), "entropy": float(ent), "confidence": float(score), "max_confidence": float(max_score)})
    finally:
        capture.restore()
    if not rows:
        raise RuntimeError(f"No TAL positives for {name}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}_positives.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, name)
    summary.update({"weights": str(weights.resolve()), "data": str(data.resolve()), "split": "val", "imgsz": 640,
                    "batch": batch_size, "device": str(dev), "reg_max": criterion.reg_max, "tal_topk": criterion.assigner.topk,
                    "total_images": image_count, "zero_positive_images": zero_positive_images,
                    "entropy_definition": "mean over l/t/r/b of categorical entropy / ln(reg_max)",
                    "confidence_definition": "sigmoid score of assigned GT class before NMS", "iou_definition": "aligned decoded xyxy prediction vs assigned TAL GT xyxy"})
    summary["by_class"] = {str(k): summarize([r for r in rows if r["class"] == k], f"class_{k}") for k in sorted(set(r["class"] for r in rows))}
    summary["by_scale"] = {k: summarize([r for r in rows if r["scale"] == k], k) for k in sorted(set(r["scale"] for r in rows))}
    (out / f"{name}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("duo", "urpc", "both"), default="both")
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/diagnostics/work3_tal_entropy_iou")
    args = parser.parse_args()
    bootstrap_local_ultralytics()
    configs = {
        "duo": (ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-109/weights/best.pt", ROOT / "duo.yaml"),
        "urpc": (ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-150/weights/best.pt", ROOT / "urpc2021_nonempty_balanced_811.yaml"),
    }
    for name in (configs if args.dataset == "both" else (args.dataset,)):
        result = analyze(name, *configs[name], args.device, args.batch, args.out)
        print(json.dumps({k: v for k, v in result.items() if k in ("name", "positive_count", "spearman_entropy_iou", "spearman_gt_class_confidence_iou", "groups")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
