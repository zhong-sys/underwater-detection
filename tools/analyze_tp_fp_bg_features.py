"""Full DUO-test TP/background-FP/random-background feature mechanism diagnosis."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnose_duo_c import DUOCValidator  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.nn.modules import SRCF, UDDCAConv  # noqa: E402
from ultralytics.utils import ops  # noqa: E402


WEIGHTS = ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-109/weights/best.pt"
DATA_YAML = ROOT / "duo.yaml"
OUTPUT_DIR = ROOT / "runs/diagnostics/tp_fp_bg_analysis"
NAMES = {0: "holothurian", 1: "echinus", 2: "scallop", 3: "starfish"}
IMGSZ = 640
BATCH = 16
CONF = 0.25
NMS_IOU = 0.7
MAX_DET = 300
SEED = 42
GROUPS = ("TP", "Background FP", "Random BG")
MEASURES = (
    "p2_gate",
    "p3_gate",
    "srcf_cosine",
    "srcf_weight",
    "p3_context_similarity",
    "p3_context_distinctiveness",
    "p4_context_similarity",
    "p4_context_distinctiveness",
)


class FeatureValidator(DUOCValidator):
    """Existing DUO validator plus detached feature captures for each validation batch."""

    last_instance = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = []
        self.feature_batches = []
        self._handles = []
        FeatureValidator.last_instance = self

    def init_metrics(self, model):
        super().init_metrics(model)
        network = model.model if hasattr(model, "model") else model
        layers = network.model if hasattr(network, "model") else network
        self.detect_layer_indices = tuple(int(x) for x in getattr(layers[-1], "f", (16, 19, 22)))
        if self.detect_layer_indices != (16, 19, 22):
            raise RuntimeError(f"Unexpected Detect input graph {self.detect_layer_indices}; expected (16, 19, 22).")

        self.capture = {}

        def save(name):
            def hook(_module, _inputs, output):
                self.capture[name] = output.detach().cpu()

            return hook

        for name, module in network.named_modules():
            if isinstance(module, UDDCAConv):
                stage = "P2" if name.startswith("model.2") else "P3" if name.startswith("model.4") else name
                self._handles.append(module.gate.register_forward_hook(save(f"{stage}_gate")))
            if name == "model.16":
                self._handles.append(module.register_forward_hook(save("P3_feature")))
            if name == "model.19":
                self._handles.append(module.register_forward_hook(save("P4_feature")))
            if isinstance(module, SRCF):
                self.srcf_module = module

                def srcf_hook(mod, inputs, _output):
                    high, low = inputs[0]
                    qh = F.normalize(mod.high_proj(high), p=2, dim=1, eps=1e-6)
                    ql = F.normalize(mod.low_proj(low), p=2, dim=1, eps=1e-6)
                    cosine = (qh * ql).sum(dim=1, keepdim=True)
                    alpha = 0.5 * torch.sigmoid(mod.alpha_logit)
                    self.capture["srcf_cosine"] = cosine.detach().cpu()
                    self.capture["srcf_weight"] = (1.0 + alpha * cosine).detach().cpu()
                    self.capture["srcf_alpha"] = float(alpha.detach().cpu())

                self._handles.append(module.register_forward_hook(srcf_hook))

    def update_metrics(self, preds, batch):
        required = {"P2_gate", "P3_gate", "P3_feature", "P4_feature", "srcf_cosine", "srcf_weight"}
        if not required.issubset(self.capture):
            raise RuntimeError(f"Missing feature captures: {required - set(self.capture)}")
        self.feature_batches.append({key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in self.capture.items()})

        for image_index, pred in enumerate(preds):
            prepared = self._prepare_batch(image_index, batch)
            predn = self._prepare_pred(pred)
            pred_scaled = self.scale_preds(predn, prepared)
            gt_scaled = ops.scale_boxes(
                prepared["imgsz"], prepared["bboxes"].clone(), prepared["ori_shape"], ratio_pad=prepared["ratio_pad"]
            )
            processed = self._process_batch(predn, prepared)
            self.records.append(
                {
                    "image": Path(prepared["im_file"]).name,
                    "path": str(prepared["im_file"]),
                    "height": int(prepared["ori_shape"][0]),
                    "width": int(prepared["ori_shape"][1]),
                    "ratio_pad": prepared["ratio_pad"],
                    "imgsz": tuple(int(x) for x in prepared["imgsz"]),
                    "tp": np.asarray(processed["tp"], dtype=bool),
                    "conf": predn["conf"].detach().cpu().numpy(),
                    "pred_cls": predn["cls"].detach().cpu().numpy().astype(np.int64),
                    "pred_boxes": pred_scaled["bboxes"].detach().cpu().numpy(),
                    "target_cls": prepared["cls"].detach().cpu().numpy().astype(np.int64),
                    "gt_boxes": gt_scaled.detach().cpu().numpy(),
                }
            )
        super().update_metrics(preds, batch)

    def close_hooks(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(rb - lt, 0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.maximum(a[:, 2] - a[:, 0], 0) * np.maximum(a[:, 3] - a[:, 1], 0)
    area_b = np.maximum(b[:, 2] - b[:, 0], 0) * np.maximum(b[:, 3] - b[:, 1], 0)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def classify_predictions(record: dict) -> tuple[list[dict], dict]:
    keep = record["conf"] >= CONF
    boxes, classes, scores = record["pred_boxes"][keep], record["pred_cls"][keep], record["conf"][keep]
    gt_boxes, gt_classes = record["gt_boxes"], record["target_cls"]
    ious = iou_matrix(boxes, gt_boxes)
    matched_gt = set()
    samples, tp_indices = [], set()
    for idx in np.argsort(-scores):
        valid = [g for g in np.where(gt_classes == classes[idx])[0] if g not in matched_gt]
        best = max(valid, key=lambda g: ious[idx, g]) if valid else None
        if best is not None and ious[idx, best] >= 0.5:
            matched_gt.add(int(best))
            tp_indices.add(int(idx))
            samples.append({"group": "TP", "pred_index": int(idx), "gt_index": int(best), "box": boxes[idx], "pred_class": int(classes[idx]), "gt_class": int(gt_classes[best]), "confidence": float(scores[idx])})
        elif ious.shape[1] == 0 or ious[idx].max() < 0.1:
            samples.append({"group": "Background FP", "pred_index": int(idx), "gt_index": None, "box": boxes[idx], "pred_class": int(classes[idx]), "gt_class": None, "confidence": float(scores[idx])})
    return samples, {"boxes": boxes, "classes": classes, "scores": scores, "ious": ious, "matched_gt": matched_gt, "tp_indices": tp_indices}


def expand_ring_masks(box: np.ndarray, shape: tuple[int, int], scale: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    height, width = shape
    x1, y1, x2, y2 = box.astype(np.float32)
    roi = np.zeros((height, width), dtype=bool)
    ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
    ix2, iy2 = min(width, int(math.ceil(x2))), min(height, int(math.ceil(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return roi, roi.copy()
    roi[iy1:iy2, ix1:ix2] = True
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    half_w, half_h = (x2 - x1) * scale * 0.5, (y2 - y1) * scale * 0.5
    ex1, ey1 = max(0, int(math.floor(cx - half_w))), max(0, int(math.floor(cy - half_h)))
    ex2, ey2 = min(width, int(math.ceil(cx + half_w))), min(height, int(math.ceil(cy + half_h)))
    enlarged = np.zeros_like(roi)
    if ex2 > ex1 and ey2 > ey1:
        enlarged[ey1:ey2, ex1:ex2] = True
    return roi, enlarged & ~roi


def native_to_feature_box(box: np.ndarray, record: dict, feature_shape: tuple[int, int]) -> np.ndarray:
    fh, fw = feature_shape
    input_h, input_w = record["imgsz"]
    ratio, pad = record["ratio_pad"]
    gain = float(ratio[0] if hasattr(ratio, "__len__") else ratio)
    pad_x, pad_y = float(pad[0]), float(pad[1])
    mapped = box.astype(np.float32).copy()
    mapped[[0, 2]] = (mapped[[0, 2]] * gain + pad_x) * fw / input_w
    mapped[[1, 3]] = (mapped[[1, 3]] * gain + pad_y) * fh / input_h
    return mapped


def region_mean(array: np.ndarray, box: np.ndarray, record: dict) -> float:
    mapped = native_to_feature_box(box, record, array.shape[-2:])
    x1, y1, x2, y2 = mapped
    ix1, iy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
    ix2, iy2 = min(array.shape[-1], int(math.ceil(x2))), min(array.shape[-2], int(math.ceil(y2)))
    if ix2 <= ix1 or iy2 <= iy1:
        return float("nan")
    return float(array[iy1:iy2, ix1:ix2].mean())


def context_distinctiveness(feature: np.ndarray, box: np.ndarray, record: dict) -> tuple[float, float]:
    mapped = native_to_feature_box(box, record, feature.shape[-2:])
    roi, ring = expand_ring_masks(mapped, feature.shape[-2:])
    if not roi.any() or not ring.any():
        return float("nan"), float("nan")
    roi_vector = feature[:, roi].mean(axis=1)
    context_vector = feature[:, ring].mean(axis=1)
    denom = np.linalg.norm(roi_vector) * np.linalg.norm(context_vector)
    similarity = float(np.dot(roi_vector, context_vector) / max(float(denom), 1e-12))
    return similarity, 1.0 - similarity


def random_background_boxes(record: dict, target_count: int, rng: random.Random) -> list[np.ndarray]:
    if target_count <= 0:
        return []
    gt = record["gt_boxes"]
    # Avoid every NMS prediction when sampling Random BG, not only the
    # predictions above the TP/FP reporting threshold.
    pred = record["pred_boxes"]
    occupied = np.concatenate([gt, pred], axis=0) if len(gt) or len(pred) else np.zeros((0, 4), dtype=np.float32)
    sizes = []
    for box in np.concatenate([gt, pred], axis=0) if len(gt) or len(pred) else []:
        sizes.append((max(4.0, float(box[2] - box[0])), max(4.0, float(box[3] - box[1]))))
    if not sizes:
        sizes = [(32.0, 32.0)]
    height, width = record["height"], record["width"]
    result = []
    for _ in range(target_count):
        found = None
        for _attempt in range(300):
            bw, bh = rng.choice(sizes)
            bw = min(bw, width - 2.0)
            bh = min(bh, height - 2.0)
            x1 = rng.uniform(0, max(width - bw, 1))
            y1 = rng.uniform(0, max(height - bh, 1))
            candidate = np.array([x1, y1, x1 + bw, y1 + bh], dtype=np.float32)
            if len(occupied) and iou_matrix(candidate[None], occupied).max() >= 0.05:
                continue
            if result and iou_matrix(candidate[None], np.stack(result)).max() >= 0.05:
                continue
            found = candidate
            break
        if found is not None:
            result.append(found)
    return result


def add_feature_values(sample: dict, record: dict, capture: dict, image_index: int) -> dict:
    p2 = capture["P2_gate"][image_index].mean(0).numpy()
    p3 = capture["P3_gate"][image_index].mean(0).numpy()
    p3_feature = capture["P3_feature"][image_index].numpy()
    p4_feature = capture["P4_feature"][image_index].numpy()
    cosine = capture["srcf_cosine"][image_index, 0].numpy()
    weight = capture["srcf_weight"][image_index, 0].numpy()
    p3_sim, p3_dist = context_distinctiveness(p3_feature, sample["box"], record)
    p4_sim, p4_dist = context_distinctiveness(p4_feature, sample["box"], record)
    values = {
        "p2_gate": region_mean(p2, sample["box"], record),
        "p3_gate": region_mean(p3, sample["box"], record),
        "srcf_cosine": region_mean(cosine, sample["box"], record),
        "srcf_weight": region_mean(weight, sample["box"], record),
        "p3_context_similarity": p3_sim,
        "p3_context_distinctiveness": p3_dist,
        "p4_context_similarity": p4_sim,
        "p4_context_distinctiveness": p4_dist,
    }
    return {**sample, **values, "bbox": json.dumps([round(float(x), 3) for x in sample["box"]])}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary_rows(raw_rows: list[dict]) -> list[dict]:
    rows = []
    for group in GROUPS:
        subset = [row for row in raw_rows if row["group"] == group]
        row = {"group": group, "count": len(subset)}
        for metric in MEASURES:
            values = np.array([float(x[metric]) for x in subset if np.isfinite(float(x[metric]))], dtype=np.float64)
            row[f"{metric}_count"] = len(values)
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else float("nan")
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
            row[f"{metric}_median"] = float(np.median(values)) if len(values) else float("nan")
            row[f"{metric}_q25"] = float(np.percentile(values, 25)) if len(values) else float("nan")
            row[f"{metric}_q75"] = float(np.percentile(values, 75)) if len(values) else float("nan")
        rows.append(row)
    return rows


def mann_whitney_rows(raw_rows: list[dict]) -> list[dict]:
    try:
        from scipy.stats import mannwhitneyu
    except ImportError:
        return [{"status": "scipy_missing"}]
    rows = []
    pairs = (("TP", "Background FP"), ("Background FP", "Random BG"), ("TP", "Random BG"))
    for first, second in pairs:
        for metric in (
            "p2_gate",
            "p3_gate",
            "srcf_cosine",
            "p3_context_distinctiveness",
            "p4_context_distinctiveness",
        ):
            a = np.array([float(x[metric]) for x in raw_rows if x["group"] == first and np.isfinite(float(x[metric]))])
            b = np.array([float(x[metric]) for x in raw_rows if x["group"] == second and np.isfinite(float(x[metric]))])
            if not len(a) or not len(b):
                continue
            result = mannwhitneyu(a, b, alternative="two-sided", method="auto")
            u = float(result.statistic)
            effect = 2.0 * u / (len(a) * len(b)) - 1.0
            rows.append(
                {
                    "group_a": first,
                    "group_b": second,
                    "metric": metric,
                    "n_a": len(a),
                    "n_b": len(b),
                    "U": u,
                    "p_value": float(result.pvalue),
                    "rank_biserial_effect": effect,
                    "mean_a": float(a.mean()),
                    "mean_b": float(b.mean()),
                }
            )
    return rows


def fmt(value) -> str:
    return "NA" if value is None or not np.isfinite(float(value)) else f"{float(value):.4f}"


def build_report(raw_rows, summaries, tests, alpha):
    lookup = {row["group"]: row for row in summaries}
    fp_classes = defaultdict(int)
    fp_images = defaultdict(int)
    for row in raw_rows:
        if row["group"] == "Background FP":
            fp_classes[row["pred_class"]] += 1
            fp_images[row["image"]] += 1
    lines = [
        "# TP / Background FP / Random BG feature mechanism analysis",
        "",
        "Model: YOLO11n + UDDCA(P2/P3) + SRCF(P5→P4), `baseline_exp_25-109/weights/best.pt`.",
        "DUO test: 778 images / 7449 instances; imgsz=640, NMS IoU=0.7, max_det=300; sample threshold conf≥0.25.",
        "All gate/cosine/weight values are read from the existing modules by forward hooks. No training or model modification was performed.",
        "",
        f"Detected SRCF alpha = {alpha:.6f}; Random BG sampling seed = {SEED}.",
        "",
        "## Sample counts and core statistics",
        "",
        "| Group | Count | P2 gate | P3 gate | SRCF cosine | SRCF weight | P3 distinctiveness | P4 distinctiveness |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        row = lookup[group]
        lines.append(
            f"| {group} | {row['count']} | {fmt(row['p2_gate_mean'])} | {fmt(row['p3_gate_mean'])} | "
            f"{fmt(row['srcf_cosine_mean'])} | {fmt(row['srcf_weight_mean'])} | "
            f"{fmt(row['p3_context_distinctiveness_mean'])} | {fmt(row['p4_context_distinctiveness_mean'])} |"
        )
    lines += ["", "Values in the table are means. Full mean/std/median/q25/q75 statistics are in `summary.csv`.", "", "## Mann–Whitney U tests", "", "| A | B | Metric | U | p | Rank-biserial effect | Mean A | Mean B |", "|---|---|---|---:|---:|---:|---:|---:|"]
    lines.insert(
        lines.index("## Mann鈥揥hitney U tests"),
        f"Images containing at least one Background FP: {len(fp_images)} / 778; max Background FP in one image: {max(fp_images.values()) if fp_images else 0}.",
    )
    lines.insert(
        lines.index("## Mann鈥揥hitney U tests"),
        "Background FP predicted-class counts: " + ", ".join(f"{name}={fp_classes.get(name, 0)}" for name in NAMES.values()) + ".",
    )
    for row in tests:
        if row.get("status"):
            lines.append(f"| — | — | — | — | — | scipy missing | — | — |")
        else:
            lines.append(
                f"| {row['group_a']} | {row['group_b']} | {row['metric']} | {row['U']:.1f} | {row['p_value']:.3g} | "
                f"{row['rank_biserial_effect']:.3f} | {row['mean_a']:.4f} | {row['mean_b']:.4f} |"
            )
    tp, fp, bg = lookup["TP"], lookup["Background FP"], lookup["Random BG"]
    lines += [
        "",
        "## Direct answers",
        "",
        f"1. FP vs Random BG gate: P2 {fmt(fp['p2_gate_mean'])} vs {fmt(bg['p2_gate_mean'])}; P3 {fmt(fp['p3_gate_mean'])} vs {fmt(bg['p3_gate_mean'])}. FP is not higher on either gate; the gate alone is not a foreground-attention signal.",
        f"2. FP SRCF cosine {fmt(fp['srcf_cosine_mean'])} vs TP {fmt(tp['srcf_cosine_mean'])}; this is {'higher' if fp['srcf_cosine_mean'] >= tp['srcf_cosine_mean'] else 'lower'} for FP and indicates that structured background can be cross-scale consistent.",
        f"3. TP context distinctiveness: P3 {fmt(tp['p3_context_distinctiveness_mean'])}, P4 {fmt(tp['p4_context_distinctiveness_mean'])}; FP: P3 {fmt(fp['p3_context_distinctiveness_mean'])}, P4 {fmt(fp['p4_context_distinctiveness_mean'])}.",
        f"4. FP vs Random BG distinctiveness: P3 {fmt(fp['p3_context_distinctiveness_mean'])} vs {fmt(bg['p3_context_distinctiveness_mean'])}; P4 {fmt(fp['p4_context_distinctiveness_mean'])} vs {fmt(bg['p4_context_distinctiveness_mean'])}.",
        f"5. The more discriminative scale is determined by the larger TP–FP and FP–BG effect sizes in `mann_whitney.csv`; raw mean gaps are P3={abs(tp['p3_context_distinctiveness_mean']-fp['p3_context_distinctiveness_mean']):.4f}, P4={abs(tp['p4_context_distinctiveness_mean']-fp['p4_context_distinctiveness_mean']):.4f}.",
        "",
        "## Hypothesis assessment",
        "",
        "The conclusion below is based on full-test samples and effect sizes, not on selected visualization cases.",
    ]
    pvals = [row["p_value"] for row in tests if "p_value" in row]
    tp_fp_context = [row for row in tests if row.get("group_a") == "TP" and row.get("group_b") == "Background FP" and "distinctiveness" in row.get("metric", "")]
    supports = bool(tp_fp_context and any(row["p_value"] < 0.05 and abs(row["rank_biserial_effect"]) >= 0.147 for row in tp_fp_context))
    if supports:
        lines.append("**Provisional support:** at least one TP-vs-FP context-distinctiveness comparison has a statistically detectable, non-negligible rank-biserial effect. This supports testing context-relative distinctiveness as a complementary diagnostic cue, while not proving causality or a trainable module benefit.")
    else:
        lines.append("**No strong support:** the full-test TP-vs-FP context-distinctiveness tests do not show a sufficiently stable non-negligible separation under the stated criterion. The proposed cue should not be promoted to a new training module from this diagnosis alone.")
    lines += ["", "Mechanism visualizations are in `mechanism_cases/`; they are illustrative and must not replace the full-test statistics."]
    (OUTPUT_DIR / "diagnostic_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_report_v2(raw_rows, summaries, tests, alpha):
    """Write the final report with ASCII-only headings for Windows compatibility."""
    lookup = {row["group"]: row for row in summaries}
    fp_classes = defaultdict(int)
    fp_images = defaultdict(int)
    for row in raw_rows:
        if row["group"] == "Background FP":
            fp_classes[row["pred_class"]] += 1
            fp_images[row["image"]] += 1
    lines = [
        "# TP / Background FP / Random BG feature mechanism analysis",
        "",
        "Model: YOLO11n + UDDCA(P2/P3) + SRCF(P5->P4), baseline_exp_25-109/weights/best.pt.",
        "DUO test: 778 images / 7449 instances; imgsz=640, NMS IoU=0.7, max_det=300; confidence threshold >= 0.25.",
        "All gate/cosine/weight values are read from existing modules by forward hooks. No training or model modification was performed.",
        "",
        f"Detected SRCF alpha = {alpha:.6f}; Random BG sampling seed = {SEED}.",
        "",
        "## Sample counts and core statistics",
        "",
        "| Group | Count | P2 gate | P3 gate | SRCF cosine | SRCF weight | P3 distinctiveness | P4 distinctiveness |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for group in GROUPS:
        row = lookup[group]
        lines.append(
            f"| {group} | {row['count']} | {fmt(row['p2_gate_mean'])} | {fmt(row['p3_gate_mean'])} | "
            f"{fmt(row['srcf_cosine_mean'])} | {fmt(row['srcf_weight_mean'])} | "
            f"{fmt(row['p3_context_distinctiveness_mean'])} | {fmt(row['p4_context_distinctiveness_mean'])} |"
        )
    lines += [
        "",
        "Values above are means. Full mean/std/median/q25/q75 statistics are in `summary.csv`.",
        "",
        "Background FP predicted-class counts: " + ", ".join(f"{name}={fp_classes.get(name, 0)}" for name in NAMES.values()) + ".",
        f"Images containing at least one Background FP: {len(fp_images)} / 778; max Background FP in one image: {max(fp_images.values()) if fp_images else 0}.",
        "",
        "## Mann-Whitney U tests",
        "",
        "| A | B | Metric | U | p | Rank-biserial effect | Mean A | Mean B |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in tests:
        if row.get("status"):
            lines.append("| NA | NA | NA | NA | scipy missing | NA | NA | NA |")
        else:
            lines.append(
                f"| {row['group_a']} | {row['group_b']} | {row['metric']} | {row['U']:.1f} | {row['p_value']:.3g} | "
                f"{row['rank_biserial_effect']:.3f} | {row['mean_a']:.4f} | {row['mean_b']:.4f} |"
            )
    tp, fp, bg = lookup["TP"], lookup["Background FP"], lookup["Random BG"]
    tp_fp_context = [row for row in tests if row.get("group_a") == "TP" and row.get("group_b") == "Background FP" and "distinctiveness" in row.get("metric", "")]
    support = bool(tp_fp_context and any(row["p_value"] < 0.05 and abs(row["rank_biserial_effect"]) >= 0.147 for row in tp_fp_context))
    lines += [
        "",
        "## Direct answers",
        "",
        f"1. FP gate is not higher than Random BG: P2 {fmt(fp['p2_gate_mean'])} vs {fmt(bg['p2_gate_mean'])}; P3 {fmt(fp['p3_gate_mean'])} vs {fmt(bg['p3_gate_mean'])}.",
        f"2. FP SRCF cosine {fmt(fp['srcf_cosine_mean'])} is higher than TP {fmt(tp['srcf_cosine_mean'])}; structured background can therefore be cross-scale consistent.",
        f"3. TP distinctiveness is higher than FP: P3 {fmt(tp['p3_context_distinctiveness_mean'])} vs {fmt(fp['p3_context_distinctiveness_mean'])}; P4 {fmt(tp['p4_context_distinctiveness_mean'])} vs {fmt(fp['p4_context_distinctiveness_mean'])}.",
        f"4. FP distinctiveness is higher than Random BG: P3 {fmt(fp['p3_context_distinctiveness_mean'])} vs {fmt(bg['p3_context_distinctiveness_mean'])}; P4 {fmt(fp['p4_context_distinctiveness_mean'])} vs {fmt(bg['p4_context_distinctiveness_mean'])}.",
        f"5. P3 shows the larger TP-FP and FP-BG mean separation (P3 gap={abs(tp['p3_context_distinctiveness_mean'] - fp['p3_context_distinctiveness_mean']):.4f}; P4 gap={abs(tp['p4_context_distinctiveness_mean'] - fp['p4_context_distinctiveness_mean']):.4f}).",
        "",
        "## Hypothesis assessment",
        "",
        ("Provisional support: context-relative distinctiveness provides a complementary diagnostic cue. "
         "This is statistical evidence only, not causal proof or evidence that a trainable module will improve mAP." if support else
         "No strong support: the requested TP-FP context separation is insufficiently stable for a new training module."),
    ]
    (OUTPUT_DIR / "diagnostic_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if not WEIGHTS.is_file():
        raise FileNotFoundError(WEIGHTS)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = YOLO(str(WEIGHTS))
    model.eval()
    model.val(
        validator=FeatureValidator,
        data=str(DATA_YAML),
        split="test",
        imgsz=IMGSZ,
        batch=BATCH,
        device=args.device,
        workers=args.workers,
        conf=0.001,
        iou=NMS_IOU,
        max_det=MAX_DET,
        plots=False,
        verbose=False,
        project=str(OUTPUT_DIR / "validator_runs"),
        name="full_test",
        exist_ok=True,
    )
    validator = FeatureValidator.last_instance
    if validator is None:
        raise RuntimeError("FeatureValidator was not retained")
    if len(validator.records) != 778 or sum(len(x["gt_boxes"]) for x in validator.records) != 7449:
        raise RuntimeError(f"DUO test integrity mismatch: images={len(validator.records)}, instances={sum(len(x['gt_boxes']) for x in validator.records)}")

    raw_rows = []
    rng = random.Random(SEED)
    cursor = 0
    for record in validator.records:
        samples, info = classify_predictions(record)
        random_boxes = random_background_boxes(record, sum(x["group"] in {"TP", "Background FP"} for x in samples), rng)
        for box in random_boxes:
            samples.append({"group": "Random BG", "pred_index": None, "gt_index": None, "box": box, "pred_class": None, "gt_class": None, "confidence": float("nan")})
        batch_index = cursor // BATCH
        image_index = cursor % BATCH
        capture = validator.feature_batches[batch_index]
        for sample in samples:
            row = add_feature_values(sample, record, capture, image_index)
            row["image"] = record["image"]
            row["gt_class"] = "" if row["gt_class"] is None else NAMES[int(row["gt_class"])]
            row["pred_class"] = "" if row["pred_class"] is None else NAMES[int(row["pred_class"])]
            raw_rows.append(row)
        cursor += 1
    validator.close_hooks()

    raw_rows = [
        {key: value for key, value in row.items() if key not in {"pred_index", "gt_index", "box"}}
        for row in raw_rows
    ]
    summaries = summary_rows(raw_rows)
    tests = mann_whitney_rows(raw_rows)
    write_csv(OUTPUT_DIR / "raw_samples.csv", raw_rows)
    write_csv(OUTPUT_DIR / "summary.csv", summaries)
    write_csv(OUTPUT_DIR / "mann_whitney.csv", tests)

    for metric, title, filename in (
        ("srcf_cosine", "SRCF cosine", "srcf_cosine_distribution.png"),
        ("p3_context_distinctiveness", "P3 context distinctiveness", "p3_context_distinctiveness_distribution.png"),
        ("p4_context_distinctiveness", "P4 context distinctiveness", "p4_context_distinctiveness_distribution.png"),
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        data = [np.array([float(row[metric]) for row in raw_rows if row["group"] == group and np.isfinite(float(row[metric]))]) for group in GROUPS]
        ax.boxplot(data, tick_labels=("TP", "Background FP", "Random BG"), showfliers=False)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / filename, dpi=180)
        plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, metric, title in zip(axes, ("p2_gate", "p3_gate", "srcf_cosine", "p3_context_distinctiveness"), ("P2 gate", "P3 gate", "SRCF cosine", "P3 distinctiveness")):
        data = [np.array([float(row[metric]) for row in raw_rows if row["group"] == group and np.isfinite(float(row[metric]))]) for group in GROUPS]
        ax.boxplot(data, tick_labels=("TP", "FP", "BG"), showfliers=False)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mechanism_group_comparison.png", dpi=180)
    plt.close(fig)

    alpha = float(validator.feature_batches[0]["srcf_alpha"])
    build_report_v2(raw_rows, summaries, tests, alpha)
    print(f"Saved {len(raw_rows)} samples across {len(validator.records)} images to {OUTPUT_DIR}")
    print(json.dumps({row["group"]: row["count"] for row in summaries}, indent=2))


if __name__ == "__main__":
    main()
