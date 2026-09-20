#!/usr/bin/env python3
"""Analyze learned SRCF consistency and UDDCA degradation-aware gates on the detection test split."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.nn.modules import SRCF, UDDCAConv
from ultralytics.utils import YAML


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "duo.yaml"
MODEL_YAML_NAME = "yolo11n-uddca-srcf.yaml"
UDDCA_MODEL_YAML_NAME = "yolo11n-uddacaconv.yaml"
ALPHA_INIT = 0.1
GAMMA_INIT = 0.5
LETTERBOX_PAD = 114 / 255
# Placebo boxes: shift the real boxes by a random offset, keeping their size and count, so the only
# thing that changes is whether the rectangle sits on an object. The minimum shift keeps the placebo
# clear of the object it came from.
PLACEBO_DRAWS = 3
PLACEBO_MIN_SHIFT = 0.15
PLACEBO_MAX_SHIFT = 0.35
PLACEBO_SEED = 0
# torch.quantile rejects inputs above 2**24 elements, which pixel-pooled P2 gate maps exceed.
MAX_QUANTILE_ELEMENTS = 2**24
QUANTILE_SUBSAMPLE_SEED = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze SRCF and UDDCA gate mechanisms on the complete test split.")
    parser.add_argument(
        "--module",
        choices=("srcf", "uddca", "both"),
        default="srcf",
        help="which mechanism to analyze; 'uddca' inspects the degradation-aware gate",
    )
    parser.add_argument("--model", type=Path, default=None, help="best.pt; latest matching run if omitted")
    parser.add_argument(
        "--model-yaml",
        default=None,
        help="model YAML name used to auto-discover best.pt when --model is omitted",
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="dataset YAML")
    parser.add_argument("--imgsz", type=int, default=640, help="analysis image size")
    parser.add_argument("--batch", type=int, default=16, help="batch size")
    parser.add_argument("--workers", type=int, default=8, help="data loader workers")
    parser.add_argument("--device", default="0", help="CUDA device id or 'cpu'")
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="directory for CSV and Markdown outputs")
    return parser.parse_args()


def find_latest_best(model_yaml_name: str = MODEL_YAML_NAME) -> Path:
    """Find the newest best.pt whose args.yaml used the given model YAML."""
    matches: list[Path] = []
    for runs_root in (ROOT / "ultralytics" / "runs", ROOT / "runs"):
        if not runs_root.exists():
            continue
        for args_file in runs_root.rglob("args.yaml"):
            args = YAML.load(args_file)
            if Path(str(args.get("model", ""))).name != model_yaml_name:
                continue
            best = args_file.parent / "weights" / "best.pt"
            if best.is_file():
                matches.append(best)
    if not matches:
        raise FileNotFoundError(
            f"No best.pt trained with {model_yaml_name} was found under project runs directories."
        )
    return max(matches, key=lambda path: path.stat().st_mtime)


def resolve_device(value: str) -> torch.device:
    if value.lower() == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available. Use --device cpu to analyze on CPU.")
    return torch.device(f"cuda:{int(value.split(',')[0])}")


def build_test_loader(data_yaml: Path, imgsz: int, batch_size: int, workers: int, stride: int):
    data = check_det_dataset(str(data_yaml), autodownload=False)
    test_path = data.get("test")
    if not test_path:
        raise KeyError(f"Dataset YAML has no test split: {data_yaml}")
    cfg = get_cfg(
        overrides={
            "task": "detect",
            "mode": "val",
            "data": str(data_yaml),
            "imgsz": imgsz,
            "batch": batch_size,
            "workers": workers,
            "rect": False,
            "cache": False,
            "single_cls": False,
            "classes": None,
            "fraction": 1.0,
        }
    )
    dataset = build_yolo_dataset(
        cfg,
        img_path=test_path,
        batch=batch_size,
        data=data,
        mode="val",
        rect=False,
        stride=stride,
    )
    loader = build_dataloader(dataset, batch=batch_size, workers=workers, shuffle=False, drop_last=False)
    return loader, data, test_path


def build_union_mask(boxes: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Map normalized xywh boxes to a union mask without double-counting overlaps."""
    mask = torch.zeros((height, width), dtype=torch.bool)
    if boxes.numel() == 0:
        return mask

    x, y, w, h = boxes.float().unbind(dim=1)
    x1 = torch.floor((x - w / 2) * width).long().clamp(0, width - 1)
    y1 = torch.floor((y - h / 2) * height).long().clamp(0, height - 1)
    x2 = torch.ceil((x + w / 2) * width).long().clamp(0, width)
    y2 = torch.ceil((y + h / 2) * height).long().clamp(0, height)
    valid = (x2 > x1) & (y2 > y1)
    if not valid.any():
        return mask

    x1, y1, x2, y2 = (value[valid].view(-1, 1, 1) for value in (x1, y1, x2, y2))
    grid_x = torch.arange(width).view(1, 1, width)
    grid_y = torch.arange(height).view(1, height, 1)
    return ((grid_x >= x1) & (grid_x < x2) & (grid_y >= y1) & (grid_y < y2)).any(dim=0)


def scalar_stats(values: torch.Tensor) -> dict[str, float]:
    values = values.float().flatten()
    if values.numel() == 0:
        return {key: math.nan for key in ("mean", "std", "min", "max", "p10", "p25", "p50", "p75", "p90")}
    # torch.quantile rejects inputs above 2**24 elements, which pixel-pooled P2 gate maps exceed.
    # Beyond that, percentiles come from a fixed-seed random sample; mean/std/min/max stay exact.
    quantile_values = values
    if values.numel() > MAX_QUANTILE_ELEMENTS:
        generator = torch.Generator().manual_seed(QUANTILE_SUBSAMPLE_SEED)
        index = torch.randint(0, values.numel(), (MAX_QUANTILE_ELEMENTS,), generator=generator)
        quantile_values = values[index]
    quantiles = torch.quantile(quantile_values, torch.tensor([0.10, 0.25, 0.50, 0.75, 0.90]))
    return {
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "min": values.min().item(),
        "max": values.max().item(),
        "p10": quantiles[0].item(),
        "p25": quantiles[1].item(),
        "p50": quantiles[2].item(),
        "p75": quantiles[3].item(),
        "p90": quantiles[4].item(),
    }


def mean_or_nan(values: torch.Tensor) -> float:
    return values.float().mean().item() if values.numel() else math.nan


def stratified_diff(
    bin_candidate: torch.Tensor,
    gate_candidate: torch.Tensor,
    bin_reference: torch.Tensor,
    gate_reference: torch.Tensor,
    bins: int,
) -> float:
    """Candidate-minus-reference gate difference, pooled only over shared sharpness strata.

    Each stratum is weighted by min(candidate, reference) pixels so a stratum one side barely
    occupies cannot dominate. Strata present on only one side carry no information and are dropped.
    """
    weighted = 0.0
    total = 0.0
    for index in range(bins):
        candidate_in_bin = bin_candidate == index
        reference_in_bin = bin_reference == index
        candidate_count = int(candidate_in_bin.sum())
        reference_count = int(reference_in_bin.sum())
        if not candidate_count or not reference_count:
            continue
        weight = min(candidate_count, reference_count)
        weighted += weight * (
            float(gate_candidate[candidate_in_bin].mean()) - float(gate_reference[reference_in_bin].mean())
        )
        total += weight
    return weighted / total if total else math.nan


def fmt(value: float, digits: int = 6) -> str:
    return "nan" if math.isnan(value) else f"{value:.{digits}f}"


def stage_from_structure(module: SRCF, low_shape: tuple[int, ...], input_height: int, network) -> str:
    """Identify the top-down fusion from source wiring, preceding Upsample and actual lateral stride."""
    sources = list(module.f) if isinstance(module.f, (list, tuple)) else [module.f]
    previous = network.model[module.i - 1]
    if len(sources) != 2 or sources[0] != -1 or not isinstance(previous, torch.nn.Upsample):
        raise RuntimeError(
            f"SRCF layer {module.i} is not wired as [previous Upsample, lateral]: from={sources}, "
            f"previous={type(previous).__name__}."
        )
    lateral_stride = input_height // low_shape[-2]
    if lateral_stride == 16:
        return "P5↑→P4"
    if lateral_stride == 8:
        return "P4↑→P3"
    raise RuntimeError(f"Unexpected SRCF lateral stride {lateral_stride} at layer {module.i}.")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyze(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    model_path = (args.model or find_latest_best(args.model_yaml or MODEL_YAML_NAME)).resolve()
    data_yaml = args.data.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(str(args.device))

    yolo = YOLO(str(model_path))
    network = yolo.model.to(device).eval()
    srcf_modules = [(name, module) for name, module in network.named_modules() if isinstance(module, SRCF)]
    srcf_modules.sort(key=lambda item: item[1].i)
    if len(srcf_modules) != 2:
        raise RuntimeError(f"Expected exactly 2 SRCF modules, found {len(srcf_modules)}: {[name for name, _ in srcf_modules]}")

    stride = int(network.stride.max().item())
    loader, data, test_path = build_test_loader(data_yaml, args.imgsz, args.batch, args.workers, stride)
    captures: dict[str, dict] = {}
    aggregate = {
        name: {key: [] for key in ("agreement_inside", "agreement_outside", "weight_inside", "weight_outside")}
        for name, _ in srcf_modules
    }
    module_meta: dict[str, dict] = {}
    per_image_rows: list[dict] = []

    hooks = []
    for name, module in srcf_modules:
        def capture(mod, inputs, output, module_name=name):
            high, low = inputs[0]
            qh = F.normalize(mod.high_proj(high), p=2, dim=1, eps=1e-6)
            ql = F.normalize(mod.low_proj(low), p=2, dim=1, eps=1e-6)
            cosine = (qh * ql).sum(dim=1, keepdim=True)
            agreement = (cosine + 1.0) * 0.5
            alpha = 0.5 * torch.sigmoid(mod.alpha_logit)
            weight = 1.0 + alpha * cosine
            reconstructed = torch.cat((high, low * weight), dim=1)
            if not torch.allclose(output, reconstructed, rtol=1e-5, atol=1e-6):
                max_error = (output - reconstructed).abs().max().item()
                raise RuntimeError(f"SRCF reconstruction mismatch at {module_name}: max error={max_error}")
            captures[module_name] = {
                "agreement": agreement.detach().cpu(),
                "weight": weight.detach().cpu(),
                "high_shape": tuple(high.shape),
                "low_shape": tuple(low.shape),
                "output_shape": tuple(output.shape),
            }
        hooks.append(module.register_forward_hook(capture))

    image_count = 0
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            captures.clear()
            images = batch["img"].to(device, non_blocking=True).float() / 255.0
            network(images)
            if set(captures) != {name for name, _ in srcf_modules}:
                raise RuntimeError(f"Not every SRCF hook fired in batch {batch_index}: {list(captures)}")

            batch_boxes = batch["bboxes"].cpu()
            batch_ids = batch["batch_idx"].long().cpu()
            image_files = list(batch["im_file"])
            batch_size = images.shape[0]

            if not module_meta:
                for name, module in srcf_modules:
                    cap = captures[name]
                    stage = stage_from_structure(module, cap["low_shape"], images.shape[-2], network)
                    module_meta[name] = {
                        "module_name": name,
                        "module_index": module.i,
                        "from": list(module.f),
                        "stage": stage,
                        "high_shape": cap["high_shape"],
                        "low_shape": cap["low_shape"],
                        "output_shape": cap["output_shape"],
                        "c_high": module.c_high,
                        "c_low": module.c_low,
                        "embed_channels": module.embed_channels,
                        "output_channels": module.out_channels,
                        "alpha_logit": module.alpha_logit.detach().cpu().item(),
                        "alpha_final": (0.5 * torch.sigmoid(module.alpha_logit.detach())).cpu().item(),
                    }

            for image_index in range(batch_size):
                row = {"image_name": Path(image_files[image_index]).name}
                boxes = batch_boxes[batch_ids == image_index]
                for slot, (name, _) in enumerate(srcf_modules, start=1):
                    agreement = captures[name]["agreement"][image_index, 0]
                    weight = captures[name]["weight"][image_index, 0]
                    inside_mask = build_union_mask(boxes, agreement.shape[0], agreement.shape[1])
                    outside_mask = ~inside_mask
                    agreement_inside = agreement[inside_mask]
                    agreement_outside = agreement[outside_mask]
                    weight_inside = weight[inside_mask]
                    weight_outside = weight[outside_mask]
                    aggregate[name]["agreement_inside"].append(agreement_inside)
                    aggregate[name]["agreement_outside"].append(agreement_outside)
                    aggregate[name]["weight_inside"].append(weight_inside)
                    aggregate[name]["weight_outside"].append(weight_outside)

                    ai = mean_or_nan(agreement_inside)
                    ao = mean_or_nan(agreement_outside)
                    wi = mean_or_nan(weight_inside)
                    wo = mean_or_nan(weight_outside)
                    row.update(
                        {
                            f"srcf{slot}_stage": module_meta[name]["stage"],
                            f"srcf{slot}_inside_agreement": ai,
                            f"srcf{slot}_outside_agreement": ao,
                            f"srcf{slot}_agreement_diff": ai - ao,
                            f"srcf{slot}_inside_weight": wi,
                            f"srcf{slot}_outside_weight": wo,
                            f"srcf{slot}_weight_diff": wi - wo,
                        }
                    )
                per_image_rows.append(row)
            image_count += batch_size
            if (batch_index + 1) % 10 == 0 or batch_index + 1 == len(loader):
                print(f"Processed {image_count}/{len(loader.dataset)} test images")

    for hook in hooks:
        hook.remove()

    summary_rows: list[dict] = []
    for name, _ in srcf_modules:
        values = {
            key: torch.cat(chunks) if chunks else torch.empty(0)
            for key, chunks in aggregate[name].items()
        }
        ai = scalar_stats(values["agreement_inside"])
        ao = scalar_stats(values["agreement_outside"])
        wi = scalar_stats(values["weight_inside"])
        wo = scalar_stats(values["weight_outside"])
        agreement_all = torch.cat((values["agreement_inside"], values["agreement_outside"]))
        weight_all = torch.cat((values["weight_inside"], values["weight_outside"]))
        ag = scalar_stats(agreement_all)
        wg = scalar_stats(weight_all)
        meta = module_meta[name]
        stage_slot = 1 if meta["stage"] == "P5↑→P4" else 2
        image_diffs = [row[f"srcf{stage_slot}_agreement_diff"] for row in per_image_rows]
        valid_diffs = [value for value in image_diffs if not math.isnan(value)]
        positive_fraction = sum(value > 0 for value in valid_diffs) / len(valid_diffs) if valid_diffs else math.nan
        pooled_std = math.sqrt((ai["std"] ** 2 + ao["std"] ** 2) * 0.5)
        summary_rows.append(
            {
                **meta,
                "alpha_init": ALPHA_INIT,
                "delta_alpha": meta["alpha_final"] - ALPHA_INIT,
                "agreement_inside_mean": ai["mean"],
                "agreement_inside_std": ai["std"],
                "agreement_inside_median": ai["p50"],
                "agreement_inside_p10": ai["p10"],
                "agreement_inside_p25": ai["p25"],
                "agreement_inside_p50": ai["p50"],
                "agreement_inside_p75": ai["p75"],
                "agreement_inside_p90": ai["p90"],
                "agreement_outside_mean": ao["mean"],
                "agreement_outside_std": ao["std"],
                "agreement_outside_median": ao["p50"],
                "agreement_outside_p10": ao["p10"],
                "agreement_outside_p25": ao["p25"],
                "agreement_outside_p50": ao["p50"],
                "agreement_outside_p75": ao["p75"],
                "agreement_outside_p90": ao["p90"],
                "agreement_diff": ai["mean"] - ao["mean"],
                "agreement_ratio": ai["mean"] / (ao["mean"] + 1e-6),
                "agreement_effect_size": (ai["mean"] - ao["mean"]) / (pooled_std + 1e-12),
                "agreement_positive_image_fraction": positive_fraction,
                "agreement_global_mean": ag["mean"],
                "agreement_global_std": ag["std"],
                "agreement_global_p10": ag["p10"],
                "agreement_global_p25": ag["p25"],
                "agreement_global_p50": ag["p50"],
                "agreement_global_p75": ag["p75"],
                "agreement_global_p90": ag["p90"],
                "weight_inside_mean": wi["mean"],
                "weight_inside_std": wi["std"],
                "weight_outside_mean": wo["mean"],
                "weight_outside_std": wo["std"],
                "weight_diff": wi["mean"] - wo["mean"],
                "weight_min": wg["min"],
                "weight_max": wg["max"],
                "weight_mean": wg["mean"],
                "weight_std": wg["std"],
                "weight_mean_abs_delta": (weight_all - 1.0).abs().mean().item(),
                "weight_gt_1_pct": (weight_all > 1.0).float().mean().item() * 100.0,
                "weight_lt_1_pct": (weight_all < 1.0).float().mean().item() * 100.0,
            }
        )

    summary_rows.sort(key=lambda row: 0 if row["stage"] == "P5↑→P4" else 1)
    per_image_fields = ["image_name"]
    for slot in (1, 2):
        per_image_fields.extend(
            [
                f"srcf{slot}_stage",
                f"srcf{slot}_inside_agreement",
                f"srcf{slot}_outside_agreement",
                f"srcf{slot}_agreement_diff",
                f"srcf{slot}_inside_weight",
                f"srcf{slot}_outside_weight",
                f"srcf{slot}_weight_diff",
            ]
        )
    per_image_path = output_dir / "srcf_per_image.csv"
    summary_path = output_dir / "srcf_mechanism_analysis.csv"
    report_path = output_dir / "srcf_mechanism_analysis.md"
    write_csv(per_image_path, per_image_rows, per_image_fields)
    write_csv(summary_path, summary_rows, list(summary_rows[0].keys()))

    stronger = max(summary_rows, key=lambda row: row["weight_mean_abs_delta"])
    lines = [
        "# SRCF Mechanism Analysis",
        "",
        f"- Model: `{model_path}`",
        f"- Dataset: `{data_yaml}`",
        f"- Test images: {image_count}",
        f"- Resolved test path: `{test_path}`",
        "- GT mapping: normalized xywh after validation letterbox, floor left/top + ceil right/bottom, union mask.",
        "- Statistics are feature-pixel weighted; per-image values are available in `srcf_per_image.csv`.",
        "",
        "## Module wiring and shapes",
        "",
        "| Module | Index | From | Stage | High shape | Low shape | Output shape | C_high | C_low | Embed | C_out |",
        "|---|---:|---|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['module_name']} | {row['module_index']} | {row['from']} | {row['stage']} | "
            f"{row['high_shape']} | {row['low_shape']} | {row['output_shape']} | {row['c_high']} | "
            f"{row['c_low']} | {row['embed_channels']} | {row['output_channels']} |"
        )
    lines.extend(
        [
            "",
            "## Learned alpha",
            "",
            "| Module | alpha_init | alpha_logit | alpha_final | Δalpha |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['stage']} | {fmt(row['alpha_init'])} | {fmt(row['alpha_logit'])} | "
            f"{fmt(row['alpha_final'])} | {fmt(row['delta_alpha'])} |"
        )
    lines.extend(
        [
            "",
            "## Agreement: GT union versus background",
            "",
            "| Module | Agreement GT | Agreement BG | Diff | Ratio | Effect size | Positive-image fraction |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['stage']} | {fmt(row['agreement_inside_mean'])} | {fmt(row['agreement_outside_mean'])} | "
            f"{fmt(row['agreement_diff'])} | {fmt(row['agreement_ratio'])} | "
            f"{fmt(row['agreement_effect_size'])} | {fmt(row['agreement_positive_image_fraction'] * 100, 2)}% |"
        )
    lines.extend(
        [
            "",
            "## Agreement percentiles",
            "",
            "| Module | Region | P10 | P25 | P50 | P75 | P90 | Mean | Std |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        for region in ("inside", "outside"):
            label = "GT" if region == "inside" else "BG"
            lines.append(
                f"| {row['stage']} | {label} | {fmt(row[f'agreement_{region}_p10'])} | "
                f"{fmt(row[f'agreement_{region}_p25'])} | {fmt(row[f'agreement_{region}_p50'])} | "
                f"{fmt(row[f'agreement_{region}_p75'])} | {fmt(row[f'agreement_{region}_p90'])} | "
                f"{fmt(row[f'agreement_{region}_mean'])} | {fmt(row[f'agreement_{region}_std'])} |"
            )
    lines.extend(
        [
            "",
            "## Modulation weight",
            "",
            "| Module | Weight GT | Weight BG | Diff |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['stage']} | {fmt(row['weight_inside_mean'])} ± {fmt(row['weight_inside_std'])} | "
            f"{fmt(row['weight_outside_mean'])} ± {fmt(row['weight_outside_std'])} | {fmt(row['weight_diff'])} |"
        )
    lines.extend(
        [
            "",
            "| Module | Min | Max | Mean | Std | Mean |weight-1| | weight>1 % | weight<1 % |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['stage']} | {fmt(row['weight_min'])} | {fmt(row['weight_max'])} | "
            f"{fmt(row['weight_mean'])} | {fmt(row['weight_std'])} | {fmt(row['weight_mean_abs_delta'])} | "
            f"{fmt(row['weight_gt_1_pct'], 2)}% | {fmt(row['weight_lt_1_pct'], 2)}% |"
        )
    lines.extend(["", "## Evidence-based interpretation", ""])
    for row in summary_rows:
        direction = "更高" if row["agreement_diff"] > 0 else "更低"
        lines.append(
            f"- {row['stage']}: 目标框 union 区域的跨尺度一致性均值比背景{direction} "
            f"{abs(row['agreement_diff']):.6f}；这只描述区域统计差异，不表示目标识别能力。"
        )
    lines.append(
        f"- 按全局 mean |weight-1| 衡量，{stronger['stage']} 的实际调制更强 "
        f"({stronger['weight_mean_abs_delta']:.6f})。"
    )
    lines.append(
        "- SRCF 的机制解释应建立在跨尺度一致性、alpha 学习结果和实际有界权重统计上；"
        "不能把 agreement 表述为 foreground probability、target attention 或像素级目标识别。"
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nSRCF modules:")
    for row in summary_rows:
        print(
            f"  {row['stage']} | {row['module_name']} (index {row['module_index']}) | "
            f"high={row['high_shape']} low={row['low_shape']} out={row['output_shape']} | "
            f"alpha_logit={row['alpha_logit']:.8f} alpha={row['alpha_final']:.8f}"
        )
    print(f"Saved: {per_image_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {report_path}")
    return per_image_path, summary_path, report_path


DEGRADATION_METRICS = (
    "dcp_mean",
    "dcp_p90",
    "rms_contrast",
    "lap_var",
    "blue_green_ratio",
    "red_ratio",
    "brightness",
)
DCP_PATCH = 15
CONSTANT_GATE_STD = 0.01
# Number of within-image sharpness strata used to control the GT/background comparison.
SHARPNESS_BINS = 10
LAPLACIAN_KERNEL = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])


def read_image_bgr(path: str) -> np.ndarray | None:
    """Read a colour image through a byte buffer so non-ASCII Windows paths still work."""
    try:
        buffer = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def compute_degradation_metrics(im_file: str) -> dict[str, float]:
    """Describe underwater degradation with standard image statistics on the original image.

    ``dcp_mean``/``dcp_p90`` come from the dark channel prior: brighter values mean stronger
    backscatter and haze. ``rms_contrast`` and ``lap_var`` fall as blur and scattering grow.
    ``blue_green_ratio`` rises with wavelength-dependent red attenuation. These are relative
    descriptors within one dataset, not calibrated physical measurements.
    """
    missing = {key: math.nan for key in DEGRADATION_METRICS}
    image = read_image_bgr(str(im_file))
    if image is None:
        return missing

    bgr = image.astype(np.float32) / 255.0
    blue, green, red = bgr[..., 0], bgr[..., 1], bgr[..., 2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    total = blue + green + red + 1e-6

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (DCP_PATCH, DCP_PATCH))
    dark = cv2.erode(bgr.min(axis=2), kernel)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)

    return {
        "dcp_mean": float(dark.mean()),
        "dcp_p90": float(np.percentile(dark, 90)),
        "rms_contrast": float(gray.std()),
        "lap_var": float(laplacian.var()),
        "blue_green_ratio": float(((blue + green) / 2.0 / total).mean()),
        "red_ratio": float((red / total).mean()),
        "brightness": float(gray.mean()),
    }


def average_ranks(values: torch.Tensor) -> torch.Tensor:
    """Return average ranks, so tied values share their mean rank (as scipy.stats.rankdata does)."""
    values = values.double()
    count = values.numel()
    if count == 0:
        return values
    order = torch.argsort(values, stable=True)
    sorted_values = values[order]
    positions = torch.arange(1, count + 1, dtype=torch.float64)

    is_new_group = torch.ones(count, dtype=torch.bool)
    is_new_group[1:] = sorted_values[1:] != sorted_values[:-1]
    group_index = torch.cumsum(is_new_group, dim=0) - 1
    group_count = int(group_index[-1]) + 1

    group_sums = torch.zeros(group_count, dtype=torch.float64).index_add_(0, group_index, positions)
    group_sizes = torch.zeros(group_count, dtype=torch.float64).index_add_(
        0, group_index, torch.ones(count, dtype=torch.float64)
    )
    ranks_sorted = (group_sums / group_sizes)[group_index]

    ranks = torch.empty(count, dtype=torch.float64)
    ranks[order] = ranks_sorted
    return ranks


def pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    """Pearson correlation of two equal-length 1-D series."""
    x, y = x.double(), y.double()
    x_centred = x - x.mean()
    y_centred = y - y.mean()
    denominator = x_centred.norm() * y_centred.norm()
    if float(denominator) < 1e-12:
        return math.nan
    return float((x_centred @ y_centred) / denominator)


def spearman(x: torch.Tensor, y: torch.Tensor) -> float:
    """Spearman rank correlation, ties handled through average ranks."""
    if x.numel() < 3:
        return math.nan
    return pearson(average_ranks(x), average_ranks(y))


def fisher_z_p_value(rho: float, count: int) -> tuple[float, float]:
    """Two-sided p-value for a correlation via the Fisher z-transform (normal approximation)."""
    if not math.isfinite(rho) or count < 4:
        return math.nan, math.nan
    clipped = max(min(rho, 1.0 - 1e-12), -1.0 + 1e-12)
    z = math.atanh(clipped) * math.sqrt(count - 3)
    return z, math.erfc(abs(z) / math.sqrt(2.0))


def correlate_series(x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """Correlate two per-image series, dropping images where either value is missing."""
    mask = torch.isfinite(x) & torch.isfinite(y)
    x_valid, y_valid = x[mask], y[mask]
    count = int(x_valid.numel())
    spearman_r = spearman(x_valid, y_valid)
    z, p_value = fisher_z_p_value(spearman_r, count)
    return {
        "n": count,
        "pearson": pearson(x_valid, y_valid) if count >= 3 else math.nan,
        "spearman": spearman_r,
        "z": z,
        "p_value": p_value,
    }


def local_sharpness_map(images: torch.Tensor, feature_height: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean squared Laplacian per feature cell, aligned pixel-for-pixel with a gate map.

    Computed on the network input rather than the original file so the map lines up exactly with
    the gate resolution; the within-image relative ordering of sharp and blurred regions, which is
    what the stratification needs, survives the letterbox resize.

    Returns the sharpness map and a mask of cells fully inside the image content. Letterbox padding
    is perfectly flat, so its Laplacian is exactly 0: left in, it forms a spike that fills the
    lowest sharpness bin and drags every per-image quantile edge down with it.
    """
    stride = images.shape[-2] // feature_height
    gray = images.mean(dim=1, keepdim=True)
    kernel = LAPLACIAN_KERNEL.to(device=images.device, dtype=images.dtype).view(1, 1, 3, 3)
    laplacian = F.conv2d(gray, kernel, padding=1)
    sharpness = F.avg_pool2d(laplacian.pow(2), kernel_size=stride, stride=stride)

    # The content rectangle is contiguous and centered, so its row and column spans are its extent.
    def span_present(flags: torch.Tensor, dim: int) -> torch.Tensor:
        forward = flags.cumsum(dim=dim) > 0
        return forward & (forward.flip(dim).cumsum(dim).flip(dim) > 0)

    content = (images - LETTERBOX_PAD).abs().amax(dim=1, keepdim=True) > 1e-6
    row_span = span_present(content.any(dim=-1), -1).unsqueeze(-1)
    col_span = span_present(content.any(dim=-2), -2).unsqueeze(-2)
    content_cells = F.avg_pool2d((row_span & col_span).float(), kernel_size=stride, stride=stride) == 1
    return sharpness, content_cells


def uddca_stage_name(input_height: int, feature_height: int) -> str:
    """Name the pyramid level from the ratio between network input and feature height."""
    stride = input_height // feature_height
    return {4: "P2", 8: "P3", 16: "P4", 32: "P5"}.get(stride, f"stride{stride}")


def analyze_uddca_gates(
    args: argparse.Namespace,
) -> tuple[Path, Path, Path, Path, Path, Path]:
    model_yaml_name = args.model_yaml or UDDCA_MODEL_YAML_NAME
    model_path = (args.model or find_latest_best(model_yaml_name)).resolve()
    data_yaml = args.data.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(str(args.device))

    yolo = YOLO(str(model_path))
    network = yolo.model.to(device).eval()
    uddca_modules = [(name, module) for name, module in network.named_modules() if isinstance(module, UDDCAConv)]
    if not uddca_modules:
        raise RuntimeError(
            f"No UDDCAConv module found in {model_path}. Pass --model pointing at a checkpoint trained "
            "from a UDDCA model YAML such as yolo11n-uddacaconv.yaml."
        )

    stride = int(network.stride.max().item())
    loader, data, test_path = build_test_loader(data_yaml, args.imgsz, args.batch, args.workers, stride)

    # Hook the gate branches separately instead of recomputing the forward pass: local_gate is
    # the spatial branch (B,1,H,W) and channel_gate the channel branch (B,C,1,1), whose product
    # is the full (B,C,H,W) gate. Keeping them apart shows which branch carries the adaptation.
    captures: dict[str, dict] = {name: {} for name, _ in uddca_modules}
    hooks = []
    for name, module in uddca_modules:
        def capture_parent(mod, inputs, output, module_name=name):
            captures[module_name]["gamma"] = float(mod.gamma.detach().float().cpu())
            captures[module_name]["input_shape"] = tuple(inputs[0].shape)

        def capture_local(mod, inputs, output, module_name=name):
            captures[module_name]["local"] = output.detach().float().cpu()

        def capture_channel(mod, inputs, output, module_name=name):
            captures[module_name]["channel"] = output.detach().float().cpu()

        hooks.append(module.register_forward_hook(capture_parent))
        hooks.append(module.gate.local_gate.register_forward_hook(capture_local))
        hooks.append(module.gate.channel_gate.register_forward_hook(capture_channel))

    module_meta: dict[str, dict] = {}
    per_image_rows: list[dict] = []
    degradation_rows: list[dict] = []
    strata_rows: list[dict] = []
    per_image_gate: dict[str, list[float]] = {name: [] for name, _ in uddca_modules}
    aggregate = {
        name: {"gate_inside": [], "gate_outside": [], "within_std": [], "gate_mean_per_image": []}
        for name, _ in uddca_modules
    }
    image_count = 0

    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            for value in captures.values():
                value.clear()
            images = batch["img"].to(device, non_blocking=True).float() / 255.0
            network(images)

            missing = [
                name
                for name, _ in uddca_modules
                if "local" not in captures[name] or "channel" not in captures[name]
            ]
            if missing:
                raise RuntimeError(f"UDDCA hooks did not fire in batch {batch_index} for: {missing}")

            # One sharpness map per module, since each operates at its own stride.
            sharpness_maps = {
                name: local_sharpness_map(images, int(captures[name]["local"].shape[-2]))
                for name, _ in uddca_modules
            }

            batch_boxes = batch["bboxes"].cpu()
            batch_ids = batch["batch_idx"].long().cpu()
            image_files = list(batch["im_file"])
            batch_size = images.shape[0]

            if not module_meta:
                for name, module in uddca_modules:
                    cap = captures[name]
                    hidden = next(
                        (
                            layer.out_channels
                            for layer in module.gate.channel_gate.modules()
                            if isinstance(layer, nn.Conv2d)
                        ),
                        None,
                    )
                    module_meta[name] = {
                        "module_name": name,
                        "stage": uddca_stage_name(images.shape[-2], int(cap["local"].shape[-2])),
                        "channels": int(cap["channel"].shape[1]),
                        "hidden_channels": hidden,
                        "gamma": cap["gamma"],
                        "gamma_init": GAMMA_INIT,
                        "delta_gamma": cap["gamma"] - GAMMA_INIT,
                        "input_shape": list(cap["input_shape"]),
                    }

            for image_index in range(batch_size):
                im_file = str(image_files[image_index])
                image_name = Path(im_file).name
                metrics = compute_degradation_metrics(im_file)
                degradation_rows.append({"image_name": image_name, **metrics})
                boxes = batch_boxes[batch_ids == image_index]
                generator = torch.Generator().manual_seed(PLACEBO_SEED + image_index)
                placebo_offsets = []
                for _ in range(PLACEBO_DRAWS):
                    angle = float(torch.rand(1, generator=generator)) * 2 * math.pi
                    radius = PLACEBO_MIN_SHIFT + float(torch.rand(1, generator=generator)) * (
                        PLACEBO_MAX_SHIFT - PLACEBO_MIN_SHIFT
                    )
                    placebo_offsets.append((radius * math.cos(angle), radius * math.sin(angle)))

                for name, _ in uddca_modules:
                    cap = captures[name]
                    local = cap["local"][image_index, 0]
                    channel = cap["channel"][image_index, :, 0, 0]
                    channel_mean = float(channel.mean())
                    # Channel-averaged effective gate: mean_c(local * channel_c) = local * mean_c(channel_c).
                    gate_map = local * channel_mean

                    inside_mask = build_union_mask(boxes, gate_map.shape[0], gate_map.shape[1])
                    gate_flat = gate_map.flatten()
                    flat_inside = inside_mask.flatten()
                    sharpness, content = sharpness_maps[name]
                    sharp_flat = sharpness[image_index, 0].cpu().flatten()
                    content_flat = content[image_index, 0].cpu().flatten()
                    inside_set = flat_inside & content_flat
                    outside_set = ~flat_inside & content_flat
                    gate_inside = gate_flat[inside_set]
                    gate_outside = gate_flat[outside_set]
                    gate_inside_mean = mean_or_nan(gate_inside)
                    gate_outside_mean = mean_or_nan(gate_outside)
                    gate_mean = float(gate_map.mean())
                    gate_std = float(gate_map.std(unbiased=False))

                    # Stratify this image's feature pixels by local sharpness so GT and background
                    # pixels are only ever compared within the same sharpness stratum.
                    sharp_inside = sharp_flat[inside_set]
                    sharp_outside = sharp_flat[outside_set]
                    edges = torch.quantile(
                        sharp_flat[content_flat].float(),
                        torch.linspace(0.0, 1.0, SHARPNESS_BINS + 1, device=sharp_flat.device)[1:-1],
                    )
                    bin_inside = torch.bucketize(sharp_inside, edges)
                    bin_outside = torch.bucketize(sharp_outside, edges)

                    # Placebo: the same comparison against rectangles of the same size and count,
                    # moved off the objects. Same box geometry, no object under it.
                    placebo_diffs = []
                    for offset_x, offset_y in placebo_offsets:
                        shifted = boxes.clone()
                        shifted[:, 0] += offset_x
                        shifted[:, 1] += offset_y
                        placebo_set = (
                            build_union_mask(shifted, gate_map.shape[0], gate_map.shape[1]).flatten() & content_flat
                        )
                        placebo_diffs.append(
                            stratified_diff(
                                torch.bucketize(sharp_flat[placebo_set], edges),
                                gate_flat[placebo_set],
                                bin_outside,
                                gate_outside,
                                SHARPNESS_BINS,
                            )
                        )

                    strata_row = {
                        "image_name": image_name,
                        "module_name": name,
                        "stage": module_meta[name]["stage"],
                        "naive_inside_gate": gate_inside_mean,
                        "naive_outside_gate": gate_outside_mean,
                        "sharpness_inside_mean": mean_or_nan(sharp_inside),
                        "sharpness_outside_mean": mean_or_nan(sharp_outside),
                        "matched_diff_image": stratified_diff(
                            bin_inside, gate_inside, bin_outside, gate_outside, SHARPNESS_BINS
                        ),
                        "placebo_matched_diff": mean_or_nan(torch.tensor(placebo_diffs, dtype=torch.float64)),
                    }
                    for bin_index in range(SHARPNESS_BINS):
                        inside_in_bin = bin_inside == bin_index
                        outside_in_bin = bin_outside == bin_index
                        strata_row[f"bin{bin_index}_inside_gate"] = mean_or_nan(gate_inside[inside_in_bin])
                        strata_row[f"bin{bin_index}_outside_gate"] = mean_or_nan(gate_outside[outside_in_bin])
                        strata_row[f"bin{bin_index}_inside_count"] = int(inside_in_bin.sum())
                        strata_row[f"bin{bin_index}_outside_count"] = int(outside_in_bin.sum())
                    strata_rows.append(strata_row)

                    aggregate[name]["gate_inside"].append(gate_inside)
                    aggregate[name]["gate_outside"].append(gate_outside)
                    aggregate[name]["within_std"].append(gate_std)
                    aggregate[name]["gate_mean_per_image"].append(gate_mean)
                    per_image_gate[name].append(gate_mean)

                    per_image_rows.append(
                        {
                            "image_name": image_name,
                            "module_name": name,
                            "stage": module_meta[name]["stage"],
                            "channels": module_meta[name]["channels"],
                            "gamma": module_meta[name]["gamma"],
                            "gate_mean": gate_mean,
                            "gate_std": gate_std,
                            "gate_inside_mean": gate_inside_mean,
                            "gate_outside_mean": gate_outside_mean,
                            "gate_inside_minus_outside": gate_inside_mean - gate_outside_mean,
                            "channel_gate_mean": channel_mean,
                            "channel_gate_std": float(channel.std(unbiased=False)),
                            **metrics,
                        }
                    )

            image_count += batch_size
            if (batch_index + 1) % 10 == 0 or batch_index + 1 == len(loader):
                print(f"Processed {image_count}/{len(loader.dataset)} test images")

    for hook in hooks:
        hook.remove()

    strata_accum = {
        name: {
            bin_index: {"inside_sum": 0.0, "inside_count": 0, "outside_sum": 0.0, "outside_count": 0}
            for bin_index in range(SHARPNESS_BINS)
        }
        for name, _ in uddca_modules
    }
    naive_per_image = {name: [] for name, _ in uddca_modules}
    matched_per_image = {name: [] for name, _ in uddca_modules}
    placebo_per_image = {name: [] for name, _ in uddca_modules}
    placebo_beaten = {name: 0 for name, _ in uddca_modules}
    for row in strata_rows:
        name = row["module_name"]
        for bin_index in range(SHARPNESS_BINS):
            inside_count = row[f"bin{bin_index}_inside_count"]
            outside_count = row[f"bin{bin_index}_outside_count"]
            if not inside_count or not outside_count:
                continue
            accumulator = strata_accum[name][bin_index]
            accumulator["inside_sum"] += row[f"bin{bin_index}_inside_gate"] * inside_count
            accumulator["inside_count"] += inside_count
            accumulator["outside_sum"] += row[f"bin{bin_index}_outside_gate"] * outside_count
            accumulator["outside_count"] += outside_count
        # Images without a GT region carry no region comparison at all; they are the same images
        # for every estimator below, so the columns differ only by what they control for.
        if not math.isfinite(row["matched_diff_image"]):
            continue
        naive_per_image[name].append(row["naive_inside_gate"] - row["naive_outside_gate"])
        matched_per_image[name].append(row["matched_diff_image"])
        placebo = row["placebo_matched_diff"]
        if math.isfinite(placebo):
            placebo_per_image[name].append(placebo)
            placebo_beaten[name] += row["matched_diff_image"] < placebo

    matched_stats: dict[str, dict] = {}
    for name, _ in uddca_modules:
        module_strata = [row for row in strata_rows if row["module_name"] == name]
        naive = float(torch.tensor(naive_per_image[name], dtype=torch.float64).mean())
        matched = float(torch.tensor(matched_per_image[name], dtype=torch.float64).mean())
        placebo = float(torch.tensor(placebo_per_image[name], dtype=torch.float64).mean())
        matched_stats[name] = {
            "naive_diff": naive,
            "matched_diff": matched,
            "retention": matched / naive if naive else math.nan,
            "placebo_matched_diff": placebo,
            "placebo_to_matched": placebo / matched if matched else math.nan,
            "placebo_beaten_images": placebo_beaten[name],
            "placebo_image_count": len(placebo_per_image[name]),
            "sharpness_inside_mean": float(
                torch.tensor([row["sharpness_inside_mean"] for row in module_strata], dtype=torch.float64).nanmean()
            ),
            "sharpness_outside_mean": float(
                torch.tensor([row["sharpness_outside_mean"] for row in module_strata], dtype=torch.float64).nanmean()
            ),
        }

    summary_rows: list[dict] = []
    for name, _ in uddca_modules:
        inside_values = torch.cat(aggregate[name]["gate_inside"]) if aggregate[name]["gate_inside"] else torch.empty(0)
        outside_values = (
            torch.cat(aggregate[name]["gate_outside"]) if aggregate[name]["gate_outside"] else torch.empty(0)
        )
        gate_all = torch.cat((inside_values, outside_values))
        inside = scalar_stats(inside_values)
        outside = scalar_stats(outside_values)
        overall = scalar_stats(gate_all)
        within_std = torch.tensor(aggregate[name]["within_std"], dtype=torch.float64)
        between_means = torch.tensor(aggregate[name]["gate_mean_per_image"], dtype=torch.float64)
        between_std = float(between_means.std(unbiased=False)) if between_means.numel() > 1 else math.nan
        pooled_std = math.sqrt((inside["std"] ** 2 + outside["std"] ** 2) * 0.5)
        summary_rows.append(
            {
                **module_meta[name],
                "gate_mean": overall["mean"],
                "gate_std": overall["std"],
                "gate_min": overall["min"],
                "gate_max": overall["max"],
                "gate_p10": overall["p10"],
                "gate_p25": overall["p25"],
                "gate_p50": overall["p50"],
                "gate_p75": overall["p75"],
                "gate_p90": overall["p90"],
                "gate_within_image_std": float(within_std.mean()) if within_std.numel() else math.nan,
                "gate_between_image_std": between_std,
                "weight_mean_abs_delta": float((gate_all - 0.5).abs().mean()) if gate_all.numel() else math.nan,
                "effective_weight_mean": overall["mean"] + 0.5,
                "gate_inside_mean": inside["mean"],
                "gate_outside_mean": outside["mean"],
                "gate_inside_minus_outside": inside["mean"] - outside["mean"],
                "gate_effect_size": (inside["mean"] - outside["mean"]) / (pooled_std + 1e-12),
                **matched_stats[name],
            }
        )

    correlation_rows: list[dict] = []
    for name, _ in uddca_modules:
        gate_series = torch.tensor(per_image_gate[name], dtype=torch.float64)
        for metric in DEGRADATION_METRICS:
            metric_series = torch.tensor([row[metric] for row in degradation_rows], dtype=torch.float64)
            correlation_rows.append(
                {
                    "module_name": name,
                    "stage": module_meta[name]["stage"],
                    "metric": metric,
                    **correlate_series(gate_series, metric_series),
                }
            )

    def strongest_correlation(module_name: str) -> dict | None:
        candidates = [
            row
            for row in correlation_rows
            if row["module_name"] == module_name and math.isfinite(row["spearman"])
        ]
        return max(candidates, key=lambda row: abs(row["spearman"]), default=None)

    def gate_verdict(row: dict) -> str:
        within = row["gate_within_image_std"]
        between = row["gate_between_image_std"]
        if not math.isfinite(within) or not math.isfinite(between):
            return "统计量不足，无法判读"
        best = strongest_correlation(row["module_name"])
        if within < CONSTANT_GATE_STD and between < CONSTANT_GATE_STD:
            return "常数门控：几乎不随空间或输入变化，degradation-aware 叙事不成立"
        if between < CONSTANT_GATE_STD:
            return "空间自适应，但不随图像整体退化程度变化"
        if within < CONSTANT_GATE_STD:
            return "逐图自适应但空间近似均匀，等价于逐图标量缩放"
        if best is not None and abs(best["spearman"]) >= 0.3 and best["p_value"] < 0.01:
            return f"空间与逐图均变化，且与 {best['metric']} 显著相关，degradation-aware 叙事成立"
        return "空间与逐图均变化，但与退化指标无显著相关，属动态调制而非退化感知"

    def matched_verdict(row: dict) -> str:
        retention = row["retention"]
        if not math.isfinite(retention):
            return "无法匹配：没有同时含 GT 与背景像素的清晰度分层"
        if abs(row["matched_diff"]) < 0.01:
            return "匹配后差值接近 0：区域差异可由局部清晰度解释，不构成目标选择性"
        if abs(retention) < 0.2:
            return f"匹配后仅保留 {retention:.0%}：区域差异主要由局部清晰度解释"
        if abs(retention) < 0.5:
            return f"匹配后保留 {retention:.0%}：清晰度解释了一部分，仍有残余区域差异"
        return f"匹配后保留 {retention:.0%}：区域差异不能由清晰度解释"

    def placebo_verdict(row: dict) -> str:
        if not math.isfinite(row["placebo_to_matched"]):
            return "安慰剂框未能匹配，无对照"
        ratio = row["placebo_to_matched"]
        if abs(ratio) >= 0.7:
            return f"安慰剂框复现了 {ratio:.0%} 的区域差异：属同尺寸矩形区域的普遍效应，不是目标选择性"
        if abs(ratio) >= 0.3:
            return f"安慰剂框复现 {ratio:.0%}：目标位置只贡献了一部分额外差异"
        return f"安慰剂框仅复现 {ratio:.0%}：区域差异与目标位置绑定"

    sharpness_matched_rows: list[dict] = []
    for name, _ in uddca_modules:
        for bin_index in range(SHARPNESS_BINS):
            accumulator = strata_accum[name][bin_index]
            inside_mean = (
                accumulator["inside_sum"] / accumulator["inside_count"] if accumulator["inside_count"] else math.nan
            )
            outside_mean = (
                accumulator["outside_sum"] / accumulator["outside_count"]
                if accumulator["outside_count"]
                else math.nan
            )
            sharpness_matched_rows.append(
                {
                    "module_name": name,
                    "stage": module_meta[name]["stage"],
                    "sharpness_bin": bin_index,
                    "inside_pixels": accumulator["inside_count"],
                    "outside_pixels": accumulator["outside_count"],
                    "gate_inside": inside_mean,
                    "gate_outside": outside_mean,
                    "gate_inside_minus_outside": inside_mean - outside_mean,
                }
            )

    per_image_path = output_dir / "uddca_gate_per_image.csv"
    summary_path = output_dir / "uddca_gate_summary.csv"
    correlation_path = output_dir / "uddca_gate_degradation_correlation.csv"
    matched_path = output_dir / "uddca_gate_sharpness_matched.csv"
    strata_path = output_dir / "uddca_gate_strata_per_image.csv"
    report_path = output_dir / "uddca_gate_analysis.md"
    write_csv(per_image_path, per_image_rows, list(per_image_rows[0].keys()))
    write_csv(summary_path, summary_rows, list(summary_rows[0].keys()))
    write_csv(correlation_path, correlation_rows, list(correlation_rows[0].keys()))
    write_csv(matched_path, sharpness_matched_rows, list(sharpness_matched_rows[0].keys()))
    write_csv(strata_path, strata_rows, list(strata_rows[0].keys()))

    lines = [
        "# UDDCA 退化感知门控分析",
        "",
        f"- Model: `{model_path}`",
        f"- Dataset: `{data_yaml}`",
        f"- Test images: {image_count}",
        f"- Resolved test path: `{test_path}`",
        f"- UDDCAConv 模块数: {len(uddca_modules)}",
        f"- gamma 初值: {GAMMA_INIT}",
        "",
        "gate = UnderwaterDegradationGate(feat) = local_gate(空间分支) × channel_gate(通道分支)，取值 [0,1]。",
        "实际调制为 weight = 0.5 + gate，输出 x + gamma · weight · feat。",
        "逐图逐模块记录的是通道平均后的有效门控图 gate_map = local × mean_c(channel)。",
        "退化指标在**原始图像**上计算，不是 letterbox 后的网络输入。",
        "相关性以**图像**为单位（n = 图像数），避免像素级伪重复导致的虚高显著性。",
        "",
        "判读阈值：图内 std 与图间 std 均 < "
        f"{CONSTANT_GATE_STD} 视为常数门控；显著相关要求 |Spearman| ≥ 0.3 且 p < 0.01。",
        "",
        "## 模块清单",
        "",
        "| Module | Stage | C | Hidden | gamma | Δgamma | Input shape |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['module_name']} | {row['stage']} | {row['channels']} | {row['hidden_channels']} | "
            f"{fmt(row['gamma'], 4)} | {fmt(row['delta_gamma'], 4)} | {row['input_shape']} |"
        )

    lines.extend(
        [
            "",
            "## 门控统计",
            "",
            "| Module | Stage | mean | std | min | p10 | p50 | p90 | max | 图内std | 图间std | mean\\|w−1\\| |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['module_name']} | {row['stage']} | {fmt(row['gate_mean'])} | {fmt(row['gate_std'])} | "
            f"{fmt(row['gate_min'])} | {fmt(row['gate_p10'])} | {fmt(row['gate_p50'])} | "
            f"{fmt(row['gate_p90'])} | {fmt(row['gate_max'])} | {fmt(row['gate_within_image_std'])} | "
            f"{fmt(row['gate_between_image_std'])} | {fmt(row['weight_mean_abs_delta'])} |"
        )

    lines.extend(
        [
            "",
            "## 结果判读",
            "",
            "| Module | Stage | 判据 | 最强相关指标 | Spearman | p |",
            "|---|---|---|---|---:|---:|",
        ]
    )
    for row in summary_rows:
        best = strongest_correlation(row["module_name"])
        metric = best["metric"] if best else "—"
        rho = fmt(best["spearman"], 4) if best else "—"
        p_value = fmt(best["p_value"], 4) if best else "—"
        lines.append(
            f"| {row['module_name']} | {row['stage']} | {gate_verdict(row)} | {metric} | {rho} | {p_value} |"
        )

    lines.extend(
        [
            "",
            "## 区域对比：GT union vs 背景",
            "",
            "| Module | Stage | GT 内 gate | 背景 gate | 差值 | 效应量 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['module_name']} | {row['stage']} | {fmt(row['gate_inside_mean'])} | "
            f"{fmt(row['gate_outside_mean'])} | {fmt(row['gate_inside_minus_outside'])} | "
            f"{fmt(row['gate_effect_size'], 3)} |"
        )
    lines.append("")
    lines.append(
        "上表逐像素池化且未控制混淆因素，只作为匹配分析的对照，不应单独解读为门控对目标的注意力。"
    )

    lines.extend(
        [
            "",
            "## 清晰度匹配后的 GT/背景对比",
            "",
            "匹配做法：把每张图的特征像素按**该图内部**的局部清晰度分层——清晰度取网络输入上的 "
            "Laplacian 方差，按特征图步长池化后与 gate 逐像素对齐——"
            f"共 {SHARPNESS_BINS} 个分位层，只在同一层内比较 GT 与背景，"
            "再按 min(GT 像素数, 背景像素数) 加权合成该图差值。",
            "naive 与匹配后两列使用**同一批图像**，差别只来自是否做清晰度匹配。"
            "保留比例 = 匹配后差值 / naive 差值。",
            "",
            "| Module | Stage | naive 差值 | 匹配后差值 | 保留比例 | GT 平均清晰度 | 背景平均清晰度 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['module_name']} | {row['stage']} | {fmt(row['naive_diff'])} | "
            f"{fmt(row['matched_diff'])} | {fmt(row['retention'], 3)} | "
            f"{fmt(row['sharpness_inside_mean'], 4)} | {fmt(row['sharpness_outside_mean'], 4)} |"
        )

    lines.extend(["", "| Module | 判读 |", "|---|---|"])
    for row in summary_rows:
        lines.append(f"| {row['module_name']} | {matched_verdict(row)} |")

    lines.extend(
        [
            "",
            "### 安慰剂框对照",
            "",
            f"每张图把真实框整体平移一个随机偏移（方向均匀，长度在 [{PLACEBO_MIN_SHIFT}, "
            f"{PLACEBO_MAX_SHIFT}] 图像边长内，种子 seed+图像序号），保持框的数量、尺寸和相对布局，"
            f"只把矩形挪离目标；每图独立抽 {PLACEBO_DRAWS} 次。"
            "安慰剂框走完全相同的分层与加权流程，并以同一批背景像素为参照。",
            "",
            "| Module | Stage | 真实框差值 | 安慰剂框差值 | 安慰剂/真实 | 真实框更负的图像数 | 图像数 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary_rows:
        lines.append(
            f"| {row['module_name']} | {row['stage']} | {fmt(row['matched_diff'])} | "
            f"{fmt(row['placebo_matched_diff'])} | {fmt(row['placebo_to_matched'], 3)} | "
            f"{row['placebo_beaten_images']} | {row['placebo_image_count']} |"
        )

    lines.extend(["", "| Module | 判读 |", "|---|---|"])
    for row in summary_rows:
        lines.append(f"| {row['module_name']} | {placebo_verdict(row)} |")

    for row in summary_rows:
        lines.extend(
            [
                "",
                f"### {row['module_name']}（{row['stage']}）分层明细",
                "",
                "| 清晰度层 | GT gate | 背景 gate | 差值 | GT 像素 | 背景像素 |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for entry in sharpness_matched_rows:
            if entry["module_name"] != row["module_name"]:
                continue
            lines.append(
                f"| {entry['sharpness_bin']} | {fmt(entry['gate_inside'])} | {fmt(entry['gate_outside'])} | "
                f"{fmt(entry['gate_inside_minus_outside'])} | {entry['inside_pixels']} | "
                f"{entry['outside_pixels']} |"
            )

    lines.extend(
        [
            "",
            "## 门控均值与退化指标的相关性",
            "",
            "| Module | Stage | metric | n | Pearson | Spearman | z | p |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in correlation_rows:
        lines.append(
            f"| {row['module_name']} | {row['stage']} | {row['metric']} | {row['n']} | "
            f"{fmt(row['pearson'], 4)} | {fmt(row['spearman'], 4)} | {fmt(row['z'], 3)} | "
            f"{fmt(row['p_value'], 4)} |"
        )

    constant_modules = [
        row["module_name"] for row in summary_rows if row["gate_within_image_std"] < CONSTANT_GATE_STD
    ]
    degradations = [row for row in summary_rows if "degradation-aware 叙事成立" in gate_verdict(row)]
    lines.extend(
        [
            "",
            "## 说明与边界",
            "",
            "- gate 在 [0,1] 上取值，weight = 0.5 + gate 只提供 3 倍相对调制范围；"
            "该范围是否被用满，取决于门控实际方差，而非常数偏移。",
            "- 图内 std 衡量空间选择性，图间 std 衡量门控是否随输入图像变化；"
            "两者都接近 0 时，无论 gate 均值是多少，该门控都不携带输入相关信息。",
            "- 相关性检验以图像为单位。gate 与退化指标的关系可能是非单调的，"
            "Spearman 只反映单调关联；不显著不等于无关，只说明没有单调关联证据。",
            "- 退化指标是相对描述量，不是经标定的物理量；跨数据集比较需要重新标定。",
            "- 本分析只描述已训练权重的行为，不构成因果证明，也不代表模块对精度的贡献。",
            "- 清晰度匹配只控制了局部清晰度这一个混淆因素。GT 与背景在纹理、颜色、"
            "深度上仍然不同；匹配后残余的差值不能唯一归因于目标语义。",
            "- 分层在单张图内部进行，因此比较的是同一张图里锐利区域与模糊区域的门控差异，"
            "不是跨图差异。",
            "- 安慰剂框保持框的尺寸与数量，只改变落点，因此它检验的是「目标位置」而非「矩形区域形状」。"
            "若安慰剂框复现了同等差异，则真实框的差值不能归因于目标语义。",
            "- 安慰剂框平移后可能有一部分落到图像内容之外，这部分被内容掩膜截掉，"
            "故安慰剂框的实际面积略小于原框。",
            "",
        ]
    )
    if constant_modules:
        lines.append(
            f"- **注意**：{', '.join(constant_modules)} 的图内 std 低于 {CONSTANT_GATE_STD}，"
            "空间分支在这些层近似常数，需要进一步核对。"
        )
    else:
        lines.append(
            f"- 未发现图内 std < {CONSTANT_GATE_STD} 的层，空间分支在所有被检层均有变化。"
        )
    if degradations:
        lines.append(
            f"- {', '.join(row['module_name'] for row in degradations)} 的 gate 与退化指标显著相关，"
            "可作为 degradation-aware 的证据；但仍需常数门控对照训练确认其对精度的贡献。"
        )
    else:
        lines.append(
            "- 没有层的 gate 与退化指标达到显著相关阈值。若该结论在更多数据上保持，"
            "论文不宜把该门控表述为退化感知机制。"
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nUDDCA modules:")
    for row in summary_rows:
        print(
            f"  {row['module_name']} | {row['stage']} | C={row['channels']} | gamma={row['gamma']:.6f} | "
            f"gate mean={row['gate_mean']:.6f} std={row['gate_std']:.6f} | "
            f"within-std={fmt(row['gate_within_image_std'])} between-std={fmt(row['gate_between_image_std'])}"
        )
        print(f"    -> {gate_verdict(row)}")
        print(
            f"    -> GT/背景: naive={fmt(row['naive_diff'])} matched={fmt(row['matched_diff'])} "
            f"retention={fmt(row['retention'], 3)} | {matched_verdict(row)}"
        )
        print(
            f"    -> 安慰剂: placebo={fmt(row['placebo_matched_diff'])} "
            f"ratio={fmt(row['placebo_to_matched'], 3)} | {placebo_verdict(row)}"
        )
    print(f"Saved: {per_image_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {correlation_path}")
    print(f"Saved: {matched_path}")
    print(f"Saved: {strata_path}")
    print(f"Saved: {report_path}")
    return per_image_path, summary_path, correlation_path, matched_path, strata_path, report_path


def main() -> None:
    args = parse_args()
    if args.module in ("srcf", "both"):
        analyze(args)
    if args.module in ("uddca", "both"):
        analyze_uddca_gates(args)


if __name__ == "__main__":
    main()
