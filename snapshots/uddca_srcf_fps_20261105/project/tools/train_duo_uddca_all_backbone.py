"""Full-backbone UDDCA placement control using the saved exp97 recipe."""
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
    parser.add_argument("--placement", choices=["all", "p4p5"], default="all")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    recipe = ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-97/args.yaml"
    settings = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    for key in ("task", "mode", "model", "save_dir"):
        settings.pop(key, None)
    model_yaml = "yolo11n-uddca-p4p5.yaml" if args.placement == "p4p5" else "yolo11n-uddca-all-backbone.yaml"
    name = "duo_uddca_p4p5_seed42_20261014" if args.placement == "p4p5" else "duo_uddca_all_backbone_seed42_20261014"
    settings.update(device=args.device, project=str(ROOT / "runs/position_controls"),
                    name=name, exist_ok=False, resume=False)
    print("Recipe:", recipe, flush=True)
    print(yaml.safe_dump(settings, sort_keys=False), flush=True)
    YOLO(str(ROOT / model_yaml)).train(**settings)
