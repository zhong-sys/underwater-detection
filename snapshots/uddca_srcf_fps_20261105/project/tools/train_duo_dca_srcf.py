"""DCA+SRCF same-position control, using the saved exp109 training recipe."""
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
    parser.add_argument("--dataset", choices=["duo", "urpc"], default="duo")
    parser.add_argument("--device", default="0")
    parser.add_argument("--without-srcf", action="store_true", help="DCA-only control against the saved UDDCA-only recipe")
    args = parser.parse_args()
    baseline = "150" if args.dataset == "urpc" else "109"
    if args.without_srcf:
        baseline = "149" if args.dataset == "urpc" else "97"
    recipe = ROOT / f"ultralytics/runs/detect/runs/train/baseline_exp_25-{baseline}/args.yaml"
    settings = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    for key in ("task", "mode", "model", "save_dir"):
        settings.pop(key, None)
    name = "urpc_dca_srcf_p2p3_p5p4_seed42_20261013" if args.dataset == "urpc" else "duo_dca_srcf_p2p3_p5p4_seed42_20261012"
    model_yaml = "yolo11n-dca-srcf-p5p4-only.yaml"
    if args.without_srcf:
        name = f"{args.dataset}_dca_only_p2p3_seed42_20261015"
        model_yaml = "yolo11n-dcaconv.yaml"
    settings.update(device=args.device, project=str(ROOT / "runs/position_controls"),
                    name=name, exist_ok=False, resume=False)
    print("Recipe:", recipe, flush=True)
    print(yaml.safe_dump(settings, sort_keys=False), flush=True)
    YOLO(str(ROOT / model_yaml)).train(**settings)
