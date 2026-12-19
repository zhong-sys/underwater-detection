"""URPC2021 SRCF-only control using the saved exp150 recipe."""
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
    recipe = ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-150/args.yaml"
    settings = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    for key in ("task", "mode", "model", "save_dir"):
        settings.pop(key, None)
    settings.update(device="1", project=str(ROOT / "runs/position_controls"),
                    name="urpc_srcf_only_p5p4_seed42_20261015", exist_ok=False, resume=False)
    print("Recipe:", recipe, flush=True)
    print(yaml.safe_dump(settings, sort_keys=False), flush=True)
    YOLO(str(ROOT / "yolo11n-srcf-p5p4-only.yaml")).train(**settings)
