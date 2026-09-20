#!/usr/bin/env python3
"""Measure the actual FPS contribution on fixed batches.

The training CSV stores only the classification loss after FPS has been added,
so it cannot recover ``lambda * warmup * L_FPS / L_BCE`` exactly.  This script
replays a checkpoint on deterministic batches and computes both terms from the
current detection criterion without changing model parameters or loss code.

Example:
    python tools/measure_fps_ratio.py \
        --checkpoint ultralytics/runs/detect/runs/train/baseline_exp_25-126/weights/last.pt \
        --epoch 100 --batches 8 --split train
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
LOCAL_ULTRALYTICS = ROOT / "ultralytics"
# The import root must be the project directory (not the package directory),
# otherwise running this file from ``tools/`` can select site-packages first.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO  # noqa: E402
from ultralytics.cfg import get_cfg  # noqa: E402
from ultralytics.data.utils import check_det_dataset  # noqa: E402
from ultralytics.models.yolo.detect.val import DetectionValidator  # noqa: E402
from ultralytics.utils import DEFAULT_CFG  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure exact FPS contribution on fixed batches.")
    parser.add_argument("--checkpoint", required=True, help="checkpoint to replay (best.pt or last.pt)")
    parser.add_argument("--data", default="D:/yolo-ce/duo.yaml", help="dataset YAML")
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--epoch", type=float, default=None, help="epoch represented by checkpoint; infer when omitted")
    parser.add_argument("--batches", type=int, default=8, help="number of fixed batches to measure")
    parser.add_argument("--batch", type=int, default=16, help="batch size used by the diagnostic loader")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="0", help="CUDA device id or cpu")
    parser.add_argument(
        "--variant",
        choices=("v2", "v3"),
        default=None,
        help="optional in-memory FPS loss variant override for comparison",
    )
    parser.add_argument(
        "--output",
        default="runs/diagnostics/fps_ratio/fps_ratio_measurements.csv",
        help="CSV output path",
    )
    return parser.parse_args()


def resolve_device(value: str) -> torch.device:
    value = str(value).strip().lower()
    if value == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(f"cuda:{value.split(',')[0]}")


def infer_checkpoint_epoch(checkpoint: str) -> float | None:
    """Read the last recorded epoch from checkpoint metadata when available."""
    try:
        checkpoint_data = torch.load(checkpoint, map_location="cpu")
    except Exception:
        return None
    train_results = checkpoint_data.get("train_results", {}) if isinstance(checkpoint_data, dict) else {}
    epochs = train_results.get("epoch", []) if isinstance(train_results, dict) else []
    return float(epochs[-1]) if epochs else None


def scalar(value: Any) -> float:
    """Convert a finite scalar tensor/value to Python float for diagnostics."""
    if torch.is_tensor(value):
        value = value.detach().float().cpu().item()
    return float(value)


def measure(args: argparse.Namespace) -> dict[str, Any]:
    if args.batches < 1:
        raise ValueError("--batches must be positive")

    checkpoint = str(Path(args.checkpoint).resolve())
    device = resolve_device(args.device)
    model = YOLO(checkpoint).model.to(device).float().eval()

    # A checkpoint stores model construction arguments as a dict, while the
    # criterion expects the complete hyperparameter namespace.
    cfg = get_cfg(
        DEFAULT_CFG,
        overrides={
            "task": "detect",
            "data": args.data,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "device": str(device),
            "plots": False,
            "split": args.split,
            "rect": False,
            "half": False,
        },
    )
    model.args = cfg
    fps_config = model.yaml.get("fps", {}) or {}
    if not bool(fps_config.get("enabled", False)):
        raise RuntimeError("The checkpoint YAML has FPS disabled; use an FPS-enabled checkpoint.")

    epoch = args.epoch if args.epoch is not None else infer_checkpoint_epoch(checkpoint)
    if epoch is None:
        raise RuntimeError("Cannot infer checkpoint epoch; pass --epoch explicitly.")

    validator = DetectionValidator(
        dataloader=None,
        save_dir=ROOT / "runs/diagnostics/fps_ratio",
        args=cfg,
    )
    validator.device = device
    validator.data = check_det_dataset(args.data)
    validator.stride = model.model[-1].stride
    dataloader = validator.get_dataloader(validator.data[args.split], args.batch)

    criterion = model.init_criterion()
    model.criterion = criterion
    criterion.updates = epoch
    criterion.fps_enabled = True
    if args.variant is not None:
        criterion.fps_variant = args.variant

    total_bce = 0.0
    total_added = 0.0
    total_raw_fps = 0.0
    ratios: list[float] = []
    selected_counts: list[float] = []
    candidate_counts: list[float] = []
    score_quantiles: dict[str, list[float]] = {
        f"selected_score_p{q}": [] for q in (25, 50, 75, 90, 95)
    }
    finite = True

    for batch_index, batch in enumerate(dataloader):
        if batch_index >= args.batches:
            break
        batch = validator.preprocess(batch)
        with torch.no_grad():
            predictions = model(batch["img"])
            raw_predictions = predictions[1] if isinstance(predictions, tuple) else predictions

            # Disable only the optional FPS term to recover the unmodified BCE
            # from exactly the same predictions and assignment.
            criterion.fps_enabled = False
            _, loss_without_fps, _ = criterion.get_assigned_targets_and_loss(raw_predictions, batch)
            cls_gain = scalar(criterion.hyp.cls)
            if cls_gain <= 0.0:
                raise RuntimeError(f"Expected a positive cls gain, got {cls_gain}.")
            loss_bce = scalar(loss_without_fps[1]) / cls_gain

            criterion.fps_enabled = True
            _, _, _ = criterion.get_assigned_targets_and_loss(raw_predictions, batch)
            fps_stats = criterion.last_fps_stats
            warmup = scalar(fps_stats["warmup_factor"])
            raw_fps = scalar(fps_stats["loss_fps"])
            fps_added = criterion.fps_lambda * warmup * raw_fps
            ratio = fps_added / (loss_bce + 1e-6)

        values = (loss_bce, raw_fps, fps_added, ratio)
        if not all(math.isfinite(v) for v in values):
            finite = False
        total_bce += loss_bce
        total_raw_fps += raw_fps
        total_added += fps_added
        ratios.append(ratio)
        selected_counts.append(scalar(fps_stats["num_selected"]))
        candidate_counts.append(scalar(fps_stats["num_candidates"]))
        for key in score_quantiles:
            score_quantiles[key].append(scalar(fps_stats[key]))
        print(
            f"batch {batch_index + 1}: L_BCE={loss_bce:.6g}, L_FPS={raw_fps:.6g}, "
            f"added={fps_added:.6g}, r_FPS={ratio:.4%}, "
            f"candidates={candidate_counts[-1]:.0f}, selected={selected_counts[-1]:.0f}"
        )

    measured_batches = len(ratios)
    if measured_batches == 0:
        raise RuntimeError("No batches were available for measurement.")
    mean_bce = total_bce / measured_batches
    mean_added = total_added / measured_batches
    result = {
        "checkpoint": checkpoint,
        "epoch": float(epoch),
        "split": args.split,
        "batches": measured_batches,
        "variant": criterion.fps_variant,
        "lambda": criterion.fps_lambda,
        "warmup_factor": scalar(criterion.last_fps_stats["warmup_factor"]),
        "mean_L_BCE": mean_bce,
        "mean_L_FPS": total_raw_fps / measured_batches,
        "mean_fps_added": mean_added,
        "r_FPS_global": mean_added / (mean_bce + 1e-6),
        "r_FPS_batch_mean": sum(ratios) / measured_batches,
        "r_FPS_min": min(ratios),
        "r_FPS_max": max(ratios),
        "selected_mean": sum(selected_counts) / measured_batches,
        "candidate_mean": sum(candidate_counts) / measured_batches,
        "finite": finite,
    }
    result.update({f"mean_{key}": sum(values) / measured_batches for key, values in score_quantiles.items()})
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output.exists()
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result))
        if write_header:
            writer.writeheader()
        writer.writerow(result)

    print("\nFPS ratio summary")
    for key in (
        "epoch",
        "variant",
        "batches",
        "mean_L_BCE",
        "mean_L_FPS",
        "mean_fps_added",
        "r_FPS_global",
        "r_FPS_batch_mean",
        "selected_mean",
        "candidate_mean",
        "mean_selected_score_p25",
        "mean_selected_score_p50",
        "mean_selected_score_p75",
        "mean_selected_score_p90",
        "mean_selected_score_p95",
        "finite",
    ):
        print(f"{key}: {result[key]}")
    print(f"CSV: {output}")
    return result


if __name__ == "__main__":
    measure(parse_args())
