"""Train URPC2021 RT-DETR-L using the completed DUO comparison recipe."""

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from ultralytics import RTDETR


if __name__ == "__main__":
    recipe = ROOT / "runs/sota_baselines/duo_rtdetr_l_coco_seed42_640_nomosaic_workers0_20261004/args.yaml"
    args = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    for key in ("model", "task", "mode", "save_dir"):
        args.pop(key, None)
    args.update(
        data=str(ROOT / "urpc2021_nonempty_balanced_811.yaml"),
        device="0",
        project=str(ROOT / "runs/sota_baselines"),
        name="urpc_rtdetr_l_coco_seed42_640_nomosaic_workers0_20261008",
        exist_ok=False,
        resume=False,
    )
    print(f"Recipe: {recipe}", flush=True)
    print(yaml.safe_dump(args, sort_keys=False), flush=True)
    model = RTDETR(str(ROOT / "runs/sota_baselines/pretrained/rtdetr-l.pt"))
    model.train(**args)
