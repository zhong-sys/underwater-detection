"""Train original UDDCA+SRCF with Slide BCE weighting and a saved baseline recipe."""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from ultralytics import YOLO
from ultralytics.cfg import get_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["duo", "urpc"], required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-config", action="store_true", help="Check and print settings without training")
    args = parser.parse_args()
    baseline = "109" if args.dataset == "duo" else "150"
    recipe = ROOT / f"ultralytics/runs/detect/runs/train/baseline_exp_25-{baseline}/args.yaml"
    settings = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    for key in ("task", "mode", "model", "save_dir"):
        settings.pop(key, None)
    # Both historical baselines were initialized from this architecture with pretrained=False.
    model_yaml = ROOT / "yolo11n-uddca-srcf-p5p4-only.yaml"
    structure = yaml.safe_load(model_yaml.read_text(encoding="utf-8"))
    assert not structure.get("fps", {}).get("enabled", False), "This control must not enable FPS."
    assert settings["pretrained"] is False, "Baseline initialization must be reviewed if it changes."
    name = "duo" if args.dataset == "duo" else "urpc2021"
    settings.update(epochs=300, batch=16, imgsz=640, seed=args.seed, cls_loss_type="slide",
                    device=args.device, project=str(ROOT / "runs/slide_loss"),
                    name=f"{name}_uddca_srcf_slide_seed{args.seed}", exist_ok=False, resume=False)
    # Validate the actual registered trainer arguments even in print-only mode.
    get_cfg(overrides=settings)
    print(f"Baseline recipe: {recipe}\nModel: {model_yaml}\nFPS: disabled", flush=True)
    print(yaml.safe_dump(settings, sort_keys=False), flush=True)
    if not args.print_config:
        output = Path(settings["project"]) / settings["name"]
        if output.exists():
            raise FileExistsError(f"Refusing to reuse an existing experiment: {output}")
        YOLO(str(model_yaml)).train(**settings)


if __name__ == "__main__":
    main()
