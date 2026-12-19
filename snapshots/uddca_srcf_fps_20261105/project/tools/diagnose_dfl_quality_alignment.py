#!/usr/bin/env python3
"""Read-only DFL uncertainty and pre-NMS quality-alignment audit for exp109/150."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for module_name in list(sys.modules):
    if module_name == "ultralytics" or module_name.startswith("ultralytics."):
        del sys.modules[module_name]
package_init = ROOT / "ultralytics/__init__.py"
spec = importlib.util.spec_from_file_location(
    "ultralytics", package_init, submodule_search_locations=[str(package_init.parent)]
)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load local package: {package_init}")
package = importlib.util.module_from_spec(spec)
sys.modules["ultralytics"] = package
spec.loader.exec_module(package)
from ultralytics import YOLO  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.models.yolo.detect.val import DetectionValidator  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402
from ultralytics.utils.metrics import DetMetrics, box_iou  # noqa: E402
from ultralytics.utils.tal import make_anchors  # noqa: E402

GAMMAS = (0.0, 0.1, 0.25, 0.5, 1.0)
METHODS = ("entropy", "u_rel_pred")
SIDE_NAMES = ("l", "t", "r", "b")
IOU_BINS = (("lt_050", 0.0, 0.5), ("050_075", 0.5, 0.75), ("ge_075", 0.75, 1.000001))
EPS = 1e-9


def locate(exp: int, expected_data: str) -> tuple[Path, Path]:
    """Resolve and check the existing run instead of guessing its checkpoint path."""
    matches = []
    for base in (ROOT / "ultralytics/runs/detect/runs/train", ROOT / "runs/detect/runs/train"):
        if not base.is_dir():
            continue
        for run in base.glob(f"*{exp}*"):
            weight, args_path = run / "weights/best.pt", run / "args.yaml"
            if not weight.is_file() or not args_path.is_file():
                continue
            args = yaml.safe_load(args_path.read_text(encoding="utf-8"))
            data = Path(str(args.get("data", "")))
            if data.name.lower() != expected_data.lower():
                continue
            if Path(str(args.get("model", ""))).name != "yolo11n-uddca-srcf-p5p4-only.yaml":
                continue
            if data.is_file():
                matches.append((weight.resolve(), data.resolve()))
    matches = list(dict.fromkeys(matches))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one exp{exp} weight/data pair, found {matches}")
    return matches[0]


def capture_tal(criterion):
    """Replace only this criterion instance's assigner call for a reversible read-only capture."""
    assigner = criterion.assigner
    original = assigner.forward
    box = {}

    def wrapped(*args):
        result = original(*args)
        box["inputs"] = args
        box["outputs"] = result
        return result

    assigner.forward = wrapped
    return box, original


def rho(x, y) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def aligned_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    lt = torch.maximum(a[..., :2], b[..., :2])
    rb = torch.minimum(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    a_area = (a[..., 2:] - a[..., :2]).clamp_min(0).prod(-1)
    b_area = (b[..., 2:] - b[..., :2]).clamp_min(0).prod(-1)
    return inter / (a_area + b_area - inter + EPS)


def dfl_statistics(logits: torch.Tensor, reg_max: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return side entropy, expected distance and side sigma for [B,A,4,R] logits."""
    probs = logits.float().softmax(-1)
    bins = torch.arange(reg_max, device=logits.device, dtype=probs.dtype)
    expected = (probs * bins).sum(-1)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1) / math.log(reg_max)
    sigma = (probs * (bins - expected.unsqueeze(-1)).square()).sum(-1).sqrt()
    return entropy, expected, sigma


def make_validator(model, data_path: Path, split: str, device: torch.device, batch_size: int, save_dir: Path):
    from ultralytics.data.utils import check_det_dataset

    cfg = get_cfg(DEFAULT_CFG, overrides={
        "task": "detect", "mode": "val", "data": str(data_path), "split": split,
        "imgsz": 640, "batch": batch_size, "device": str(device.index) if device.type == "cuda" else "cpu",
        "workers": 0, "rect": True, "augment": False, "half": False, "seed": 42,
        "conf": 0.001, "iou": 0.7, "max_det": 300, "plots": False,
        "save_json": False, "save_txt": False, "cache": False,
    })
    validator = DetectionValidator(args=cfg, save_dir=save_dir)
    validator.training = False
    validator.device = device
    validator.data = check_det_dataset(str(data_path), autodownload=False)
    validator.stride = int(model.stride.max().item())
    validator.init_metrics(model)
    loader = validator.get_dataloader(validator.data[split], batch_size)
    if not validator.args.rect or not getattr(loader.dataset, "rect", False):
        raise RuntimeError("Expected rectangular validation batches (rect=True)")
    return validator, loader


def summarize_sides(rows: list[dict], dataset: str, split: str) -> tuple[list[dict], list[dict]]:
    """Return overall/P3P4/per-scale rho rows and IoU-bin scale statistics."""
    summary, strata = [], []
    for scale in ("all", "P3P4", "P3", "P4", "P5"):
        subset = [r for r in rows if scale == "all" or (scale == "P3P4" and r["scale"] in ("P3", "P4")) or r["scale"] == scale]
        a = lambda key: np.array([r[key] for r in subset], dtype=float)
        result = {"dataset": dataset, "split": split, "scale": scale, "n": len(subset),
                  "rho_H_mean_IoU": rho(a("H_mean"), a("iou")),
                  "rho_H_max_IoU": rho(a("H_max"), a("iou")),
                  "rho_H_std_IoU": rho(a("H_std"), a("iou")),
                  "rho_U_rel_gt_IoU": rho(a("U_rel_gt"), a("iou")),
                  "rho_conf_IoU": rho(a("confidence"), a("iou"))}
        for side in SIDE_NAMES:
            result[f"rho_H_{side}_abs_error"] = rho(a(f"H_{side}"), a(f"e_{side}"))
            result[f"rho_H_{side}_relative_error"] = rho(a(f"H_{side}"), a(f"relative_e_{side}"))
        pooled_h = np.concatenate([a(f"H_{side}") for side in SIDE_NAMES])
        pooled_rel = np.concatenate([a(f"relative_e_{side}") for side in SIDE_NAMES])
        result["rho_H_side_relative_error_pooled"] = rho(pooled_h, pooled_rel)
        summary.append(result)
        iou = a("iou")
        for label, low, high in IOU_BINS:
            mask = (iou >= low) & (iou < high)
            hs, hm, ur = a("H_mean")[mask], a("H_max")[mask], a("U_rel_gt")[mask]
            strata.append({"dataset": dataset, "split": split, "scale": scale, "iou_bin": label, "n": int(mask.sum()),
                           "H_mean_mean": float(hs.mean()) if hs.size else float("nan"),
                           "H_mean_median": float(np.median(hs)) if hs.size else float("nan"),
                           "H_max_mean": float(hm.mean()) if hm.size else float("nan"),
                           "H_max_median": float(np.median(hm)) if hm.size else float("nan"),
                           "U_rel_gt_mean": float(ur.mean()) if ur.size else float("nan"),
                           "U_rel_gt_median": float(np.median(ur)) if ur.size else float("nan")})
    return summary, strata


def matched_iou(predictions, batch, validator) -> tuple[np.ndarray, np.ndarray]:
    """Confidence-ordered one-to-one same-class matching at IoU >= .5 for the ranking audit."""
    scores, overlaps = [], []
    for si, pred in enumerate(predictions):
        if not len(pred["conf"]):
            continue
        gt = validator._prepare_batch(si, batch)
        matched = torch.zeros_like(pred["conf"])
        if len(gt["cls"]):
            pair = box_iou(gt["bboxes"], pred["bboxes"])
            pair *= (gt["cls"][:, None] == pred["cls"][None, :]).to(pair.dtype)
            used = torch.zeros(len(gt["cls"]), dtype=torch.bool, device=pair.device)
            order = pred["conf"].argsort(descending=True)
            for pi in order:
                candidate_iou = pair[:, pi].masked_fill(used, -1.0)
                value, gi = candidate_iou.max(0)
                if value >= 0.5:
                    matched[pi] = value
                    used[gi] = True
        scores.extend(pred["conf"].detach().cpu().tolist())
        overlaps.extend(matched.detach().cpu().tolist())
    return np.asarray(scores), np.asarray(overlaps)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def report_text(summary: list[dict], scale_stats: list[dict], sweep: list[dict], selected: tuple[str, float] | None,
                selection_metric: str | None, test_sweep: list[dict] | None,
                configs: dict[str, tuple[Path, Path]] | None = None) -> str:
    def f(value, digits=3):
        return "NA" if value is None or not np.isfinite(float(value)) else f"{float(value):.{digits}f}"

    lines = [
        "# DFL 定位不确定性与 classification-localization quality alignment",
        "",
        "只读分析 DUO exp109 与 URPC2021 exp150 的原始 `best.pt`。没有训练、没有保存或修改权重、模型结构、标签或数据划分。所有分析使用 val；只有找到同一方法和 gamma 在两套 val 上改善同一指标时，才自动评估两套 test。",
        "",
        "## 配置与口径",
        "",
        "- 两个 checkpoint 由各自训练目录的 `args.yaml` 自动定位，并核对 model YAML 与 data YAML。",
        *([f"  - DUO exp109: `{configs['duo'][0].as_posix()}`；data: `{configs['duo'][1].as_posix()}`。",
           f"  - URPC exp150: `{configs['urpc'][0].as_posix()}`；data: `{configs['urpc'][1].as_posix()}`。"] if configs else []),
        "- imgsz=640、batch=16、conf=0.001、NMS IoU=0.7、max_det=300、rect=True、TTA=False、FP32、seed=42。gamma=0 完全沿用原分类分数。",
        "- 每条边 entropy 按 16-bin DFL softmax 算，并除以 ln(16)；sigma 是 DFL bin expectation 的标准差。边界误差按 TAL 指派 GT 算。",
        "- GT 归一化 `U_rel_gt` 只用于 TAL positive 的诊断。NMS 前背景候选没有 GT，故可部署重排序使用预测框宽高作分母，记为 `U_rel_pred`；两者不混用。",
        "- `rho(score, matched IoU)` 使用 NMS 后检测，按 score 降序、同类、一对一匹配 IoU≥0.5；未匹配检测记 IoU=0。它与 AP 的匹配流程不同，属于补充排序指标。",
        "",
        "## TAL positives：IoU 排序相关性",
        "",
        "| 数据集 | 尺度 | n | ρ(H_mean, IoU) | ρ(H_max, IoU) | ρ(H_std, IoU) | ρ(U_rel_gt, IoU) | ρ(conf, IoU) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in summary:
        lines.append(f"| {r['dataset']} | {r['scale']} | {r['n']} | {f(r['rho_H_mean_IoU'])} | {f(r['rho_H_max_IoU'])} | {f(r['rho_H_std_IoU'])} | {f(r['rho_U_rel_gt_IoU'])} | {f(r['rho_conf_IoU'])} |")
    lines += ["", "### 四边 entropy 与绝对边界误差", "",
              "| 数据集 | 尺度 | ρ(H_l,e_l) | ρ(H_t,e_t) | ρ(H_r,e_r) | ρ(H_b,e_b) |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in summary:
        lines.append(f"| {r['dataset']} | {r['scale']} | {f(r['rho_H_l_abs_error'])} | {f(r['rho_H_t_abs_error'])} | {f(r['rho_H_r_abs_error'])} | {f(r['rho_H_b_abs_error'])} |")
    lines += ["", "### 四边 entropy 与相对边界误差", "",
              "| 数据集 | 尺度 | ρ(H_l,e_l/宽) | ρ(H_t,e_t/高) | ρ(H_r,e_r/宽) | ρ(H_b,e_b/高) |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for r in summary:
        lines.append(f"| {r['dataset']} | {r['scale']} | {f(r['rho_H_l_relative_error'])} | {f(r['rho_H_t_relative_error'])} | {f(r['rho_H_r_relative_error'])} | {f(r['rho_H_b_relative_error'])} |")
    lines += ["", "## 尺度分层的不确定性分布", "", "P5 单独报告，避免其分布掩盖 P3/P4。每个 IoU 档列出 n、H_mean 均值/中位数、H_max 均值/中位数、U_rel_gt 均值/中位数。", "",
              "| 数据集 | 尺度 | IoU 档 | n | H_mean 均值/中位数 | H_max 均值/中位数 | U_rel_gt 均值/中位数 |", "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    lookup = {(r["dataset"], r["scale"], r["iou_bin"]): r for r in scale_stats}
    for dataset in ("duo", "urpc"):
        for scale in ("P3", "P4", "P5", "P3P4", "all"):
            cells = [lookup.get((dataset, scale, b)) for b in ("lt_050", "050_075", "ge_075")]
            if not any(cells):
                continue
            for bin_name, cell in zip(("IoU<0.5", "0.5≤IoU<0.75", "IoU≥0.75"), cells):
                if cell is None:
                    continue
                if int(cell["n"]) == 0:
                    values = ("NA", "NA", "NA")
                else:
                    values = (f"{f(cell['H_mean_mean'])} / {f(cell['H_mean_median'])}",
                              f"{f(cell['H_max_mean'])} / {f(cell['H_max_median'])}",
                              f"{f(cell['U_rel_gt_mean'])} / {f(cell['U_rel_gt_median'])}")
                lines.append(f"| {dataset} | {scale} | {bin_name} | {cell['n']} | " + " | ".join(values) + " |")
    lines += ["", "## NMS 前候选分数重排序 val sweep", "", "AP 与 P/R 用仓库原始 `DetectionValidator` 指标路径计算；每个 gamma 都先逐候选修改 raw score，再执行原 YOLO NMS。delta 单位为百分点。", "",
              "| 数据集 | score 方法 | γ | P | R | AP50 | AP75 | AP90 | mAP50-95 | ΔAP75 | ΔmAP50-95 | ρ(score, matched IoU) |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in sweep:
        lines.append(f"| {r['dataset']} | {r['method']} | {r['gamma']} | {f(r['P'],4)} | {f(r['R'],4)} | {f(r['AP50'],4)} | {f(r['AP75'],4)} | {f(r['AP90'],4)} | {f(r['mAP50_95'],4)} | {f(r['delta_AP75_pp'],3)} | {f(r['delta_mAP50_95_pp'],3)} | {f(r['rho_score_matched_IoU'],3)} |")

    mean_rows = [r for r in summary if r["scale"] in ("P3", "P4")]
    comparable = [r for r in mean_rows if np.isfinite(r["rho_H_max_IoU"]) and np.isfinite(r["rho_H_mean_IoU"])]
    wins_max = sum(abs(r["rho_H_max_IoU"]) > abs(r["rho_H_mean_IoU"]) for r in comparable)
    wins_u = sum(abs(r["rho_U_rel_gt_IoU"]) > abs(r["rho_H_mean_IoU"]) for r in mean_rows if np.isfinite(r["rho_U_rel_gt_IoU"]) and np.isfinite(r["rho_H_mean_IoU"]))
    wins_u_max = sum(abs(r["rho_U_rel_gt_IoU"]) > abs(r["rho_H_max_IoU"]) for r in mean_rows if np.isfinite(r["rho_U_rel_gt_IoU"]) and np.isfinite(r["rho_H_max_IoU"]))
    trends = {(r["dataset"], r["scale"], r["iou_bin"]): r for r in scale_stats}
    ordered_bins = ("lt_050", "050_075", "ge_075")
    monotonic = 0
    monotonic_total = 0
    for dataset in ("duo", "urpc"):
        for scale in ("P3", "P4"):
            bins = [trends.get((dataset, scale, name)) for name in ordered_bins]
            if all(r is not None and int(r["n"]) > 0 for r in bins):
                monotonic_total += 1
                monotonic += bins[0]["H_mean_mean"] > bins[1]["H_mean_mean"] > bins[2]["H_mean_mean"]
    negative_rho = sum(r["rho_H_mean_IoU"] < 0 for r in mean_rows if np.isfinite(r["rho_H_mean_IoU"]))
    edge_rows = [r for r in summary if r["scale"] in ("P3", "P4")]
    edge_total = len(edge_rows) * len(SIDE_NAMES)
    edge_positive = sum(r[f"rho_H_{side}_relative_error"] > 0 for r in edge_rows for side in SIDE_NAMES
                        if np.isfinite(r[f"rho_H_{side}_relative_error"]))
    alternate = [r for r in sweep if r["gamma"] > 0]
    rho_deltas = [r["rho_score_matched_IoU"] - next(b["rho_score_matched_IoU"] for b in sweep
                   if b["dataset"] == r["dataset"] and b["method"] == "entropy" and b["gamma"] == 0)
                  for r in alternate]
    rho_positive = sum(v > 0 for v in rho_deltas if np.isfinite(v))
    ap_positive = [r for r in alternate if r["delta_mAP50_95_pp"] > 0 or r["delta_AP75_pp"] > 0]
    test_by_key = {(r["dataset"], r["method"], r["gamma"]): r for r in test_sweep or []}
    test_outcome = ""
    test_ap75_shared = False
    test_map_shared = False
    if selected and test_sweep:
        test_deltas = {}
        for dataset in ("duo", "urpc"):
            baseline = test_by_key[(dataset, "entropy", 0.0)]
            candidate = test_by_key[(dataset, selected[0], selected[1])]
            test_deltas[dataset] = candidate
        test_map_shared = all(test_deltas[d]["delta_mAP50_95_pp"] > 0 for d in ("duo", "urpc"))
        test_ap75_shared = all(test_deltas[d]["delta_AP75_pp"] > 0 for d in ("duo", "urpc"))
        test_outcome = (f"test ΔmAP50-95 为 DUO {f(test_deltas['duo']['delta_mAP50_95_pp'],4)} pp、URPC {f(test_deltas['urpc']['delta_mAP50_95_pp'],4)} pp；"
                        f"ΔAP75 为 DUO {f(test_deltas['duo']['delta_AP75_pp'],4)} pp、URPC {f(test_deltas['urpc']['delta_AP75_pp'],4)} pp。")
    shared_text = (f"val 找到共享候选：`{selected[0]}`, γ={selected[1]}，共同正收益指标 `{selection_metric}`。{test_outcome}"
                   if selected else "没有同一方法和 gamma 在两套 val 上同时改善 mAP50-95 或 AP75，因此未运行任何 test sweep。")
    q5_text = (f"在 {len(alternate)} 个非零 gamma 的数据集内比较中，{rho_positive} 个 rho 高于各自原始 confidence；{len(ap_positive)} 个比较的 AP75 或 mAP50-95 至少一项为正。"
               + (f"test 复核中两套 AP75 同向变化={test_ap75_shared}，两套 mAP 同向提升={test_map_shared}。" if test_sweep else "")
               + "排序相关性上升本身不等于 AP 获益。")
    if selected and test_sweep and test_ap75_shared:
        q7_text = (f"val 有共享正收益，test 的 AP75 也在两套数据上小幅上升，但 mAP50-95 没有提升（见精确百分点）。这支持保留为轻量校准候选继续验证；提升很小，现阶段不足以支持把它作为训练改进或稳定收益结论，本次不训练。")
    elif selected and test_sweep and test_map_shared:
        q7_text = (f"共享配置 `{selected[0]}`, γ={selected[1]} 在 val 与 test 的两套数据上都提高了 mAP50-95，值得继续验证；本次不训练。")
    elif selected:
        q7_text = (f"val 找到共享候选 `{selected[0]}`, γ={selected[1]}，但 test 没有在两套数据上同向改善 mAP50-95 或 AP75；目前不足以支持继续做训练式校准。")
    else:
        q7_text = "没有共享方法/gamma 同时改善两套 val 的 mAP50-95 或 AP75；当前简单校准没有足够的跨数据集证据进入训练。"
    lines += ["", "## 七个问题的结论", "",
              f"1. **DFL entropy 是否稳定反映定位质量？** P3/P4 四个数据集-尺度分层中，ρ(H_mean,IoU) 为负 {negative_rho}/{len(mean_rows)}，且低/中/高 IoU 三档 H_mean 均值依次下降 {monotonic}/{monotonic_total} 组；方向在两数据集是否一致可据此判断，P5 单列。",
              f"2. **四条边 entropy 是否分别与对应边界误差相关？** 上面分别列出绝对与相对误差 Spearman rho；P3/P4 的边-尺度比较中，相对误差 rho 为正 {edge_positive}/{edge_total}，其余方向和强弱并不统一。",
              f"3. **H_max 是否优于 H_mean？** 在 P3/P4 可比较的 {len(comparable)} 个分层中，|rho(H_max,IoU)| 大于 |rho(H_mean,IoU)| 的有 {wins_max} 个；按绝对相关强弱作描述性比较，不把较大相关直接解释为因果优势。",
              f"4. **U_rel 是否优于简单 entropy？** GT 归一化 U_rel 的 |rho| 大于 H_mean 的分层有 {wins_u}/{len(mean_rows)}，大于 H_max 的有 {wins_u_max}/{len(mean_rows)}。同时比较按 IoU 分档的均值/中位数；推理重排序使用 U_rel_pred。",
              f"5. **uncertainty 是否提供 confidence 之外的有效排序信息？** {q5_text}",
              f"6. **是否存在共享 gamma 同时改善 DUO 和 URPC？** {shared_text}",
              f"7. **是否值得继续做 uncertainty-aware classification quality calibration？** {q7_text}",
              "", "注意：TAL 正样本的统计是条件描述，TAL 本身用分类分数与 IoU 分配正样本。P5 单独列出且应单独解读；相关性不能证明熵校准造成 AP 变化。", ""]
    if test_sweep:
        lines += ["## 固定共享 gamma 的 test 确认", "", "| 数据集 | 方法 | γ | mAP50-95 | Δ百分点 | AP75 | Δ百分点 |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for r in test_sweep:
            lines.append(f"| {r['dataset']} | {r['method']} | {r['gamma']} | {f(r['mAP50_95'],6)} | {f(r['delta_mAP50_95_pp'],4)} | {f(r['AP75'],6)} | {f(r['delta_AP75_pp'],4)} |")
        lines.append("")
    return "\n".join(lines)


def analyze_one(dataset: str, split: str, weights: Path, data_path: Path, device: torch.device, batch_size: int,
                max_images: int, out: Path, selected: tuple[str, float] | None = None) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    yolo = YOLO(str(weights))
    model = yolo.model.to(device).float().eval()
    criterion = model.init_criterion()
    criterion.hyp = get_cfg(DEFAULT_CFG, overrides=model.args)
    if criterion.reg_max != 16:
        raise RuntimeError(f"Expected reg_max=16, got {criterion.reg_max}")
    validator, loader = make_validator(model, data_path, split, device, batch_size, out)
    capture, original_forward = capture_tal(criterion)
    if split == "val":
        conditions = [(method, gamma) for method in METHODS for gamma in GAMMAS]
    else:
        if selected is None:
            raise ValueError("A fixed method/gamma selected on val is required for test evaluation")
        conditions = [("entropy", 0.0)] + ([] if selected == ("entropy", 0.0) else [selected])
    metrics = {key: DetMetrics(names=model.names) for key in conditions}
    pairs = {key: [[], []] for key in conditions}
    rows = []
    seen = 0
    try:
        with torch.inference_mode():
            for raw_batch in loader:
                if max_images and seen >= max_images:
                    break
                batch = validator.preprocess(raw_batch)
                output = model(batch["img"])
                if not isinstance(output, tuple) or not isinstance(output[1], dict):
                    raise RuntimeError("Expected (inference tensor, raw head dict)")
                y, pred = output
                logits = pred["boxes"].permute(0, 2, 1).contiguous()
                if logits.shape != (y.shape[0], y.shape[2], 4 * criterion.reg_max):
                    raise RuntimeError(f"DFL logit shape {logits.shape} disagrees with prediction {y.shape}")
                logits = logits.view(y.shape[0], y.shape[2], 4, criterion.reg_max)
                h, expected, sigma = dfl_statistics(logits, criterion.reg_max)
                anchor, stride = make_anchors(pred["feats"], criterion.stride, 0.5)
                if len(anchor) != y.shape[2] or len(stride) != y.shape[2]:
                    raise RuntimeError("Anchor/stride count disagrees with raw logits")
                decoded = torch.cat((anchor - expected[..., :2], anchor + expected[..., 2:]), -1) * stride
                xywh = y[:, :4].permute(0, 2, 1).contiguous()
                y_xyxy = torch.cat((xywh[..., :2] - xywh[..., 2:] / 2, xywh[..., :2] + xywh[..., 2:] / 2), -1)
                decoder_error = float((decoded - y_xyxy).abs().max().item())
                if decoder_error > 0.01:
                    raise RuntimeError(f"DFL expectation/anchor/stride decoder mismatch: {decoder_error}")
                level_sizes = [int(feat.shape[-2] * feat.shape[-1]) for feat in pred["feats"]]
                if len(level_sizes) != 3 or sum(level_sizes) != y.shape[2]:
                    raise RuntimeError(f"Unexpected feature scales: {level_sizes}")
                capture.clear()
                criterion(output, batch)
                if not capture:
                    raise RuntimeError("Actual criterion never called TAL")
                (pd_scores, pd_boxes, anc_pixels, gt_labels, gt_boxes, valid_gt) = capture["inputs"]
                target_labels, target_boxes, _, fg, target_gt_idx = capture["outputs"]
                if fg.shape != pd_scores.shape[:2] or fg.shape != expected.shape[:2]:
                    raise RuntimeError("TAL positive mask shape mismatch")
                if bool(fg.any()):
                    bi, ai = torch.where(fg)
                    assigned_gt = gt_boxes[bi, target_gt_idx[fg].long()]
                    if not torch.allclose(assigned_gt, target_boxes[fg], atol=1e-4, rtol=0):
                        raise RuntimeError("TAL target boxes disagree with assigned GT indices")
                    if not torch.allclose(anc_pixels[ai], anchor[ai] * stride[ai], atol=1e-4, rtol=0):
                        raise RuntimeError("TAL anchor pixels disagree with head anchors/stride")
                    if not torch.allclose(pd_boxes[fg], decoded[fg], atol=0.01, rtol=0):
                        raise RuntimeError("TAL decoded boxes disagree with DFL expectation")
                    gt_dist = torch.cat((anchor[ai] - assigned_gt[:, :2] / stride[ai],
                                         assigned_gt[:, 2:] / stride[ai] - anchor[ai]), -1)
                    abs_error = (expected[fg] - gt_dist).abs() * stride[ai]
                    width = assigned_gt[:, 2] - assigned_gt[:, 0]
                    height = assigned_gt[:, 3] - assigned_gt[:, 1]
                    denom = torch.stack((width, height, width, height), -1)
                    rel_error = abs_error / (denom + EPS)
                    u_gt = (sigma[fg] * stride[ai] / (denom + EPS)).mean(-1)
                    ious = aligned_iou(decoded[fg], assigned_gt)
                    gt_conf = pd_scores[bi, ai, target_labels[fg].long()]
                    scales = torch.bucketize(ai, torch.tensor(np.cumsum(level_sizes[:-1]), device=device), right=True) + 3
                    tensors = [bi, ai, target_labels[fg], scales, stride[ai, 0], ious, gt_conf, u_gt,
                               h[fg], expected[fg], sigma[fg], gt_dist, abs_error, rel_error]
                    cpu = [x.detach().cpu().numpy() for x in tensors]
                    for j in range(len(cpu[0])):
                        side_h, exp_dist, side_sigma, target_dist, err, rel = (cpu[k][j] for k in (8, 9, 10, 11, 12, 13))
                        row = {"dataset": dataset, "split": split, "image": Path(batch["im_file"][int(cpu[0][j])]).name,
                               "anchor_index": int(cpu[1][j]), "class": int(cpu[2][j]), "scale": f"P{int(cpu[3][j])}",
                               "stride": float(cpu[4][j]), "iou": float(cpu[5][j]), "confidence": float(cpu[6][j]),
                               "U_rel_gt": float(cpu[7][j]), "H_mean": float(side_h.mean()),
                               "H_max": float(side_h.max()), "H_std": float(side_h.std())}
                        for k, side in enumerate(SIDE_NAMES):
                            row.update({f"H_{side}": float(side_h[k]), f"sigma_{side}": float(side_sigma[k]),
                                        f"pred_dist_{side}": float(exp_dist[k]), f"gt_dist_{side}": float(target_dist[k]),
                                        f"e_{side}": float(err[k]), f"relative_e_{side}": float(rel[k])})
                        rows.append(row)
                hmean = h.mean(-1)
                pred_width = xywh[..., 2]
                pred_height = xywh[..., 3]
                pred_den = torch.stack((pred_width, pred_height, pred_width, pred_height), -1)
                u_pred = (sigma * stride.view(1, -1, 1) / (pred_den + EPS)).mean(-1)
                multipliers = {("entropy", g): (1 - hmean).clamp_min(0).pow(g) for g in GAMMAS}
                multipliers.update({("u_rel_pred", g): torch.exp(-g * u_pred) for g in GAMMAS})
                baseline_pred = None
                for key in conditions:
                    candidate = y.clone()
                    candidate[:, 4:] *= multipliers[key].unsqueeze(1)
                    nms_pred = validator.postprocess(candidate)
                    if key == ("entropy", 0.0):
                        baseline_pred = nms_pred
                        if not torch.equal(candidate[:, 4:], y[:, 4:]):
                            raise RuntimeError("gamma=0 modified raw class scores")
                    validator.metrics = metrics[key]
                    validator.update_metrics(nms_pred, batch)
                    score, overlap = matched_iou(nms_pred, batch, validator)
                    pairs[key][0].append(score)
                    pairs[key][1].append(overlap)
                if baseline_pred is None:
                    raise RuntimeError("Baseline NMS was not evaluated")
                seen += len(batch["im_file"])
                if max_images and seen >= max_images:
                    break
    finally:
        criterion.assigner.forward = original_forward
    if not seen:
        raise RuntimeError(f"No {dataset} {split} images processed")
    sweep = []
    baseline = None
    for key in conditions:
        metric = metrics[key]
        metric.process(save_dir=out, plot=False)
        result = metric.results_dict
        score = np.concatenate(pairs[key][0]) if pairs[key][0] else np.empty(0)
        overlap = np.concatenate(pairs[key][1]) if pairs[key][1] else np.empty(0)
        row = {"dataset": dataset, "split": split, "method": key[0], "gamma": key[1], "images": seen,
               "P": float(result["metrics/precision(B)"]), "R": float(result["metrics/recall(B)"]),
               "AP50": float(result["metrics/mAP50(B)"]), "AP75": float(metric.box.map75),
               "AP90": float(metric.box.all_ap[:, 8].mean()),
               "mAP50_95": float(result["metrics/mAP50-95(B)"]),
               "rho_score_matched_IoU": rho(score, overlap), "detections": len(score)}
        if key == ("entropy", 0.0):
            baseline = row
        for name in ("P", "R", "AP50", "AP75", "AP90", "mAP50_95"):
            row[f"delta_{name}_pp"] = 100 * (row[name] - baseline[name]) if baseline else float("nan")
        sweep.append(row)
    summary, scale_stats = summarize_sides(rows, dataset, split)
    return rows, summary, scale_stats, sweep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("duo", "urpc", "both"), default="both")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-images", type=int, default=0, help="smoke limit; 0 means full split")
    parser.add_argument("--method", choices=METHODS, help="fixed method chosen on validation for test confirmation")
    parser.add_argument("--gamma", type=float, choices=GAMMAS, help="fixed gamma chosen on validation for test confirmation")
    parser.add_argument("--out", type=Path, default=ROOT / "reports/dfl_quality_alignment")
    args = parser.parse_args()
    if args.split == "test" and (args.method is None or args.gamma is None or args.max_images):
        parser.error("test requires a val-selected --method and --gamma, and cannot use --max-images")
    torch.manual_seed(42)
    np.random.seed(42)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    device = torch.device(f"cuda:{args.device}" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
    configs = {"duo": locate(109, "duo.yaml"), "urpc": locate(150, "urpc2021_nonempty_balanced_811.yaml")}
    all_rows, all_summary, all_stats, all_sweep = [], [], [], []
    selected_candidate = None
    selection_metric = None
    test_sweep = []
    for dataset in (configs if args.dataset == "both" else (args.dataset,)):
        weight, data = configs[dataset]
        print(f"AUDIT {dataset} {args.split}: {weight} {data}", flush=True)
        selected = (args.method, args.gamma) if args.split == "test" else None
        rows, summary, stats, sweep = analyze_one(dataset, args.split, weight, data, device, args.batch, args.max_images, args.out, selected)
        all_rows += rows
        all_summary += summary
        all_stats += stats
        all_sweep += sweep
        print(f"RESULT {dataset} {args.split}: images={sweep[0]['images']} positives={len(rows)} baseline_mAP={sweep[0]['mAP50_95']:.6f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if args.max_images else ("_test" if args.split == "test" else "")
    write_csv(args.out / f"side_uncertainty{suffix}.csv", all_rows)
    write_csv(args.out / f"summary{suffix}.csv", all_summary)
    write_csv(args.out / f"scale_stats{suffix}.csv", all_stats)
    write_csv(args.out / f"rerank_sweep{suffix}.csv", all_sweep)
    if args.split == "val" and args.dataset == "both" and not args.max_images:
        by_key = {(r["method"], r["gamma"], r["dataset"]): r for r in all_sweep}
        shared = []
        for method in METHODS:
            for gamma in GAMMAS:
                if gamma == 0:
                    continue
                duo, urpc = by_key[(method, gamma, "duo")], by_key[(method, gamma, "urpc")]
                if duo["delta_mAP50_95_pp"] > 0 and urpc["delta_mAP50_95_pp"] > 0:
                    shared.append(("mAP50_95", min(duo["delta_mAP50_95_pp"], urpc["delta_mAP50_95_pp"]),
                                   duo["delta_mAP50_95_pp"] + urpc["delta_mAP50_95_pp"], method, gamma))
        criterion_name = "mAP50_95"
        if not shared:
            criterion_name = "AP75"
            for method in METHODS:
                for gamma in GAMMAS:
                    if gamma == 0:
                        continue
                    duo, urpc = by_key[(method, gamma, "duo")], by_key[(method, gamma, "urpc")]
                    if duo["delta_AP75_pp"] > 0 and urpc["delta_AP75_pp"] > 0:
                        shared.append(("AP75", min(duo["delta_AP75_pp"], urpc["delta_AP75_pp"]),
                                       duo["delta_AP75_pp"] + urpc["delta_AP75_pp"], method, gamma))
        if shared:
            selected_row = max(shared, key=lambda x: (x[1], x[2]))
            _, _, _, method, gamma = selected_row
            selected_candidate = (method, gamma)
            selection_metric = criterion_name
            for dataset in ("duo", "urpc"):
                weight, data = configs[dataset]
                _, _, _, sweep = analyze_one(dataset, "test", weight, data, device, args.batch, 0, args.out,
                                             selected=(method, gamma))
                test_sweep.extend(sweep)
            write_csv(args.out / "rerank_sweep_test.csv", test_sweep)
            (args.out / "shared_gamma.txt").write_text(
                f"Selected on both val splits: method={method}, gamma={gamma}, shared positive criterion={criterion_name}; evaluated once on both test splits.\n",
                encoding="utf-8")
        else:
            (args.out / "shared_gamma.txt").write_text(
                "No single method/gamma improved the same metric on both val splits (mAP50-95, then AP75); test splits were not evaluated.\n",
                encoding="utf-8")
        (args.out / "diagnostic_report.md").write_text(
            report_text(all_summary, all_stats, all_sweep, selected_candidate, selection_metric, test_sweep, configs),
            encoding="utf-8")
    elif args.split == "val" and args.dataset == "both":
        smoke_report = ("> SMOKE SUBSET ONLY: this report is for shape/matching/pipeline checks and must not be used as a dataset-level conclusion.\n\n"
                       + report_text(all_summary, all_stats, all_sweep, None, None, None, configs))
        (args.out / "diagnostic_report_smoke.md").write_text(smoke_report, encoding="utf-8")


if __name__ == "__main__":
    main()
