"""Visualize UDDCA gates and SRCF cosine/weight for successful and failed DUO detections."""

from __future__ import annotations

import csv
import math
import pickle
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402
from ultralytics.nn.modules import SRCF, UDDCAConv  # noqa: E402


WEIGHTS = ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-109/weights/best.pt"
RECORDS = ROOT / "runs/model_progression_diagnostic/records.pkl"
OUTPUT_DIR = ROOT / "runs/model_progression_diagnostic/mechanism_cases"
NAMES = {0: "holothurian", 1: "echinus", 2: "scallop", 3: "starfish"}
WEAK = {0, 2}
CONF = 0.25


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(rb - lt, 0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.maximum(a[:, 2] - a[:, 0], 0) * np.maximum(a[:, 3] - a[:, 1], 0)
    area_b = np.maximum(b[:, 2] - b[:, 0], 0) * np.maximum(b[:, 3] - b[:, 1], 0)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def classify_record(record: dict) -> dict:
    keep = record["conf"] >= CONF
    pred_boxes = record["pred_boxes"][keep]
    pred_cls = record["pred_cls"][keep]
    pred_conf = record["conf"][keep]
    gt_boxes = record["gt_boxes"]
    gt_cls = record["target_cls"]
    ious = box_iou(pred_boxes, gt_boxes)
    matched_gt = set()
    tp_pred = set()
    order = np.argsort(-pred_conf)
    for pred_idx in order:
        valid = np.where(gt_cls == pred_cls[pred_idx])[0]
        if not len(valid):
            continue
        valid = [g for g in valid if g not in matched_gt]
        if not valid:
            continue
        best_gt = max(valid, key=lambda g: ious[pred_idx, g])
        if ious[pred_idx, best_gt] >= 0.5:
            matched_gt.add(best_gt)
            tp_pred.add(int(pred_idx))
    weak_gt = [idx for idx, cls in enumerate(gt_cls) if int(cls) in WEAK]
    weak_missed = [idx for idx in weak_gt if idx not in matched_gt]
    max_iou = ious.max(axis=1) if ious.shape[1] else np.zeros(len(pred_boxes))
    strong_bg = np.where(max_iou < 0.1)[0]
    recall = len(matched_gt) / max(len(gt_boxes), 1)
    return {
        "pred_boxes": pred_boxes,
        "pred_cls": pred_cls,
        "pred_conf": pred_conf,
        "tp_pred": tp_pred,
        "weak_gt": weak_gt,
        "weak_missed": weak_missed,
        "strong_bg": strong_bg,
        "recall": recall,
        "matched_gt": matched_gt,
    }


def select_cases(records: list[dict]) -> list[dict]:
    annotated = []
    for record in records:
        stats = classify_record(record)
        if not stats["weak_gt"]:
            continue
        weak_classes = {int(record["target_cls"][idx]) for idx in stats["weak_gt"]}
        annotated.append({"record": record, "stats": stats, "weak_classes": weak_classes})

    successes = [
        item
        for item in annotated
        if not item["stats"]["weak_missed"] and not len(item["stats"]["strong_bg"]) and item["stats"]["recall"] >= 0.9
    ]
    successes.sort(key=lambda x: (len(x["stats"]["weak_gt"]), x["stats"]["recall"]), reverse=True)
    failures = [item for item in annotated if item["stats"]["weak_missed"] or len(item["stats"]["strong_bg"])]
    failures.sort(
        key=lambda x: (len(x["stats"]["weak_missed"]), len(x["stats"]["strong_bg"]), 1 - x["stats"]["recall"]),
        reverse=True,
    )

    chosen, used = [], set()
    for group, pool in (("success", successes), ("failure", failures)):
        for required_class in (2, 0):
            candidate = next(
                (item for item in pool if required_class in item["weak_classes"] and item["record"]["image"] not in used),
                None,
            )
            if candidate:
                chosen.append({**candidate, "group": group})
                used.add(candidate["record"]["image"])
        for item in pool:
            if sum(x["group"] == group for x in chosen) >= 4:
                break
            if item["record"]["image"] not in used:
                chosen.append({**item, "group": group})
                used.add(item["record"]["image"])
    return chosen


class MechanismCapture:
    def __init__(self, network):
        self.data = {}
        self.handles = []
        uddca = [(name, module) for name, module in network.named_modules() if isinstance(module, UDDCAConv)]
        srcf = [(name, module) for name, module in network.named_modules() if isinstance(module, SRCF)]
        if len(uddca) != 2 or len(srcf) != 1:
            raise RuntimeError(f"Expected 2 UDDCAConv and 1 SRCF, found {len(uddca)} and {len(srcf)}")
        for stage, (name, module) in zip(("P2", "P3"), uddca):
            self.handles.append(
                module.gate.register_forward_hook(
                    lambda mod, inp, out, s=stage, n=name: self.data.update(
                        {
                            f"{s}_gate": out.detach().mean(1, keepdim=True).cpu(),
                            f"{s}_gamma": float(next(x for x in network.named_modules() if x[0] == n)[1].gamma.detach()),
                        }
                    )
                )
            )
        self.srcf_name, self.srcf = srcf[0]
        self._srcf_proj = {}
        self.handles.append(
            self.srcf.high_proj.register_forward_hook(
                lambda mod, inp, out: self._srcf_proj.update({"high": out.detach()})
            )
        )
        self.handles.append(
            self.srcf.low_proj.register_forward_hook(
                lambda mod, inp, out: self._srcf_proj.update({"low": out.detach()})
            )
        )
        self.handles.append(self.srcf.register_forward_hook(self._capture_srcf))

    def _capture_srcf(self, module, inputs, output):
        qh = F.normalize(self._srcf_proj["high"], p=2, dim=1, eps=1e-6)
        ql = F.normalize(self._srcf_proj["low"], p=2, dim=1, eps=1e-6)
        cosine = (qh * ql).sum(1, keepdim=True)
        alpha = 0.5 * torch.sigmoid(module.alpha_logit)
        self.data["srcf_cosine"] = cosine.detach().cpu()
        self.data["srcf_weight"] = (1.0 + alpha * cosine).detach().cpu()
        self.data["srcf_alpha"] = float(alpha.detach())

    def clear(self):
        self.data.clear()
        self._srcf_proj.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()


def unletterbox_map(feature: np.ndarray, original_shape: tuple[int, int], input_shape: tuple[int, int]) -> np.ndarray:
    original_h, original_w = original_shape
    input_h, input_w = input_shape
    resized = cv2.resize(feature, (input_w, input_h), interpolation=cv2.INTER_LINEAR)
    ratio = min(input_h / original_h, input_w / original_w)
    new_w, new_h = round(original_w * ratio), round(original_h * ratio)
    left = round((input_w - new_w) / 2 - 0.1)
    top = round((input_h - new_h) / 2 - 0.1)
    cropped = resized[top : top + new_h, left : left + new_w]
    return cv2.resize(cropped, (original_w, original_h), interpolation=cv2.INTER_LINEAR)


def mask_from_gt(gt_boxes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    mask = np.zeros((height, width), dtype=bool)
    for box in gt_boxes:
        x1, y1, x2, y2 = np.rint(box).astype(int)
        x1, x2 = np.clip((x1, x2), 0, width)
        y1, y2 = np.clip((y1, y2), 0, height)
        mask[y1:y2, x1:x2] = True
    return mask


def draw_detections(ax, image, record, stats):
    ax.imshow(image)
    for box, cls in zip(record["gt_boxes"], record["target_cls"]):
        x1, y1, x2, y2 = box
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=1.6))
        ax.text(x1, max(y1 - 3, 2), f"GT {NAMES[int(cls)]}", color="lime", fontsize=6, backgroundcolor="black")
    for idx, (box, cls, conf) in enumerate(zip(stats["pred_boxes"], stats["pred_cls"], stats["pred_conf"])):
        x1, y1, x2, y2 = box
        color = "cyan" if idx in stats["tp_pred"] else "red"
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=1.3))
        ax.text(x1, min(y2 + 9, image.shape[0] - 2), f"{NAMES[int(cls)]} {conf:.2f}", color=color, fontsize=6, backgroundcolor="black")
    ax.set_title("GT green | TP cyan | FP red")
    ax.axis("off")


def mechanism_stats(case, maps):
    record = case["record"]
    mask = mask_from_gt(record["gt_boxes"], (record["height"], record["width"]))
    row = {"image": record["image"], "group": case["group"]}
    for key, value in maps.items():
        if not isinstance(value, np.ndarray):
            continue
        inside = value[mask]
        outside = value[~mask]
        row[f"{key}_inside"] = float(inside.mean()) if inside.size else float("nan")
        row[f"{key}_outside"] = float(outside.mean()) if outside.size else float("nan")
        row[f"{key}_diff"] = row[f"{key}_inside"] - row[f"{key}_outside"]
    row.update(
        {
            "weak_gt": len(case["stats"]["weak_gt"]),
            "weak_missed": len(case["stats"]["weak_missed"]),
            "strong_bg_fp": len(case["stats"]["strong_bg"]),
            "image_recall": case["stats"]["recall"],
        }
    )
    return row


def main():
    if not WEIGHTS.is_file() or not RECORDS.is_file():
        raise FileNotFoundError("Run diagnose_model_progression.py first")
    with RECORDS.open("rb") as handle:
        records = pickle.load(handle)["UDDCA+SRCF"]
    cases = select_cases(records)
    if len(cases) < 4:
        raise RuntimeError(f"Not enough representative cases: {len(cases)}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    yolo = YOLO(str(WEIGHTS))
    capture = MechanismCapture(yolo.model)
    rows = []
    index_lines = ["# UDDCA/SRCF success-failure mechanism cases", ""]
    try:
        for case in cases:
            capture.clear()
            record = case["record"]
            bgr = cv2.imread(record["path"], cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(record["path"])
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            yolo.predict(record["path"], imgsz=640, conf=CONF, iou=0.7, device=0, verbose=False, rect=False)
            required = {"P2_gate", "P3_gate", "srcf_cosine", "srcf_weight", "P2_gamma", "P3_gamma", "srcf_alpha"}
            if not required.issubset(capture.data):
                raise RuntimeError(f"Incomplete mechanism capture for {record['image']}: {capture.data.keys()}")
            p2 = capture.data["P2_gate"][0, 0].numpy()
            p3 = capture.data["P3_gate"][0, 0].numpy()
            cosine = capture.data["srcf_cosine"][0, 0].numpy()
            weight = capture.data["srcf_weight"][0, 0].numpy()
            input_shape = (p2.shape[0] * 4, p2.shape[1] * 4)
            maps = {
                "P2_gate": unletterbox_map(p2, rgb.shape[:2], input_shape),
                "P3_gate": unletterbox_map(p3, rgb.shape[:2], input_shape),
                "srcf_cosine": unletterbox_map(cosine, rgb.shape[:2], input_shape),
                "srcf_weight": unletterbox_map(weight, rgb.shape[:2], input_shape),
            }
            rows.append(mechanism_stats(case, maps))

            fig, axes = plt.subplots(1, 5, figsize=(24, 5), constrained_layout=True)
            draw_detections(axes[0], rgb, record, case["stats"])
            settings = (
                ("P2 gate", maps["P2_gate"], 0.0, 1.0, "magma"),
                ("P3 gate", maps["P3_gate"], 0.0, 1.0, "magma"),
                ("SRCF cosine", maps["srcf_cosine"], -1.0, 1.0, "coolwarm"),
                (
                    "SRCF weight",
                    maps["srcf_weight"],
                    1.0 - capture.data["srcf_alpha"],
                    1.0 + capture.data["srcf_alpha"],
                    "coolwarm",
                ),
            )
            for ax, (title, heatmap, vmin, vmax, cmap) in zip(axes[1:], settings):
                ax.imshow(rgb)
                im = ax.imshow(heatmap, alpha=0.52, cmap=cmap, vmin=vmin, vmax=vmax)
                ax.set_title(f"{title}\nmean={heatmap.mean():.4f}, std={heatmap.std():.4f}")
                ax.axis("off")
                fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
            reason = (
                f"weak_missed={len(case['stats']['weak_missed'])}, "
                f"strong_BG_FP={len(case['stats']['strong_bg'])}, recall={case['stats']['recall']:.3f}"
            )
            fig.suptitle(
                f"{case['group'].upper()} | {record['image']} | {reason} | "
                f"gamma P2/P3={capture.data['P2_gamma']:.3f}/{capture.data['P3_gamma']:.3f}, "
                f"SRCF alpha={capture.data['srcf_alpha']:.3f}",
                fontsize=12,
            )
            out_name = f"{case['group']}_{record['image'].rsplit('.', 1)[0]}.png"
            fig.savefig(OUTPUT_DIR / out_name, dpi=160)
            plt.close(fig)
            index_lines.append(f"- [{out_name}]({out_name}): {reason}")
    finally:
        capture.close()

    with (OUTPUT_DIR / "mechanism_case_stats.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    index_lines += [
        "",
        "Green boxes are GT, cyan predictions are same-class IoU>=0.5 matches, and red predictions are unmatched at conf>=0.25.",
        "Heatmaps use fixed physical ranges: gate [0,1], cosine [-1,1], weight [1-alpha,1+alpha].",
    ]
    (OUTPUT_DIR / "visualization_index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} mechanism cases to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
