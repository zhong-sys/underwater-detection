"""Run the official DUCNet model on the repository's DUO_811 split."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / ".ultralytics_settings")
os.environ["MPLCONFIGDIR"] = str(ROOT / ".matplotlib")
os.environ["TEMP"] = str(ROOT / ".tmp")
os.environ["TMP"] = str(ROOT / ".tmp")
(ROOT / ".tmp").mkdir(exist_ok=True)
(ROOT / ".matplotlib").mkdir(exist_ok=True)

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--data", default="D:/yolo-ce/duo.yaml")
    parser.add_argument("--project", default=str(ROOT / "runs" / "duo"))
    parser.add_argument("--name", default="ducnet_duo_seed42")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    model = YOLO(str(ROOT / "ultralytics/cfg/models/DUCNet.yaml"))
    train_args = {
        "data": args.data,
        "epochs": 300,
        "patience": 30,
        "batch": 16,
        "imgsz": 640,
        "save": True,
        "save_period": -1,
        "cache": False,
        "device": str(args.device),
        "workers": 8,
        "exist_ok": False,
        "pretrained": False,
        "optimizer": "SGD",
        "verbose": True,
        "seed": 42,
        "deterministic": True,
        "single_cls": False,
        "rect": False,
        "cos_lr": False,
        "close_mosaic": 10,
        "resume": False,
        "amp": True,
        "fraction": 1.0,
        "profile": False,
        "freeze": None,
        "multi_scale": False,
        "val": True,
        "split": "val",
        "save_json": False,
        "conf": None,
        "iou": 0.7,
        "max_det": 300,
        "half": False,
        "dnn": False,
        "plots": True,
        "lr0": 0.01,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        "nbs": 64,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "bgr": 0.0,
        "mosaic": 1.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "copy_paste_mode": "flip",
        "auto_augment": "randaugment",
        "erasing": 0.4,
    }

    if args.smoke:
        train_args.update(
            epochs=1,
            patience=1,
            workers=0,
            fraction=0.005,
            val=False,
            save=False,
            plots=False,
            project=str(ROOT / "runs" / "smoke"),
            name="ducnet_duo_seed42",
        )
    else:
        train_args.update(
            project=args.project,
            name=args.name,
        )

    model.train(**train_args)


if __name__ == "__main__":
    main()
