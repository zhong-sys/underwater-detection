"""Train the SRCF context head with isolated adapter-input gradients."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data")
    parser.add_argument("--device")
    parser.add_argument("--name")
    args = parser.parse_args()
    if not args.data or not args.device or not args.name:
        parser.error("training requires --data, --device and --name")

    model = YOLO(str(ROOT / "yolo11n-uddca-srcf-context-head-isolated.yaml"), task="detect")
    model.train(
        data=str((ROOT / args.data).resolve()),
        epochs=300,
        patience=30,
        batch=16,
        imgsz=640,
        device=args.device,
        workers=8,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        seed=42,
        deterministic=True,
        pretrained=False,
        amp=True,
        cache=False,
        project=str(ROOT / "ultralytics/runs/detect/runs/train"),
        name=args.name,
        exist_ok=False,
        cos_lr=False,
        close_mosaic=10,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
    )


if __name__ == "__main__":
    main()
