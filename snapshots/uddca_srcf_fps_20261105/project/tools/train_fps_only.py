"""Train standard YOLO11n+FPS using each dataset's saved baseline recipe."""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from ultralytics import YOLO


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["duo", "urpc"], required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    baseline = "92" if args.dataset == "duo" else "152"
    recipe = ROOT / f"ultralytics/runs/detect/runs/train/baseline_exp_25-{baseline}/args.yaml"
    settings = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    for key in ("task", "mode", "model", "save_dir"):
        settings.pop(key, None)
    settings.update(device=args.device, project=str(ROOT / "runs/position_controls"),
                    name=f"{args.dataset}_fps_only_seed42_20261015", exist_ok=False, resume=False)
    print("Baseline recipe:", recipe, flush=True)
    print(yaml.safe_dump(settings, sort_keys=False), flush=True)
    YOLO(str(ROOT / "yolo11n-fps-only.yaml")).train(**settings)
