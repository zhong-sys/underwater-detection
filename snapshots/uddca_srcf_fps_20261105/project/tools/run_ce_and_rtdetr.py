"""Independent entry points for the requested YOLO-CE train and RT-DETR test."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from ultralytics import RTDETR, YOLO


def freeze_sobel(trainer):
    for name, parameter in trainer.model.named_parameters():
        if ".sobel_branch." in name:
            parameter.requires_grad_(False)
    print("Fixed Sobel kernels remain frozen after trainer setup.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["ce", "ce-urpc", "rtdetr-test", "rtdetr-val"])
    args = parser.parse_args()
    if args.job in {"ce", "ce-urpc"}:
        urpc = args.job == "ce-urpc"
        baseline = "150" if urpc else "109"
        dataset = "urpc2021_nonempty_balanced_811.yaml" if urpc else "duo.yaml"
        prefix = "urpc" if urpc else "duo"
        recipe = ROOT / f"ultralytics/runs/detect/runs/train/baseline_exp_25-{baseline}/args.yaml"
        settings = yaml.safe_load(recipe.read_text(encoding="utf-8"))
        for key in ("model", "task", "mode", "save_dir"):
            settings.pop(key, None)
        settings.update(data=str(ROOT / dataset), device="0" if urpc else "1",
                        project=str(ROOT / "runs/sota_baselines"),
                        name=f"{prefix}_yolo_ce_seed42_20261009", exist_ok=False, resume=False)
        print("Training recipe:", recipe, flush=True)
        print(yaml.safe_dump(settings, sort_keys=False), flush=True)
        model = YOLO(str(ROOT / "yolo11-CE.yaml"))
        model.add_callback("on_pretrain_routine_end", freeze_sobel)
        model.train(**settings)
    else:
        weights = ROOT / "runs/sota_baselines/urpc_rtdetr_l_coco_seed42_640_nomosaic_workers0_20261008/weights/best.pt"
        data = ROOT / "urpc2021_nonempty_balanced_811.yaml"
        split = "val" if args.job == "rtdetr-val" else "test"
        settings = dict(data=str(data), split=split, imgsz=640, batch=16,
                        device="0", workers=0, conf=0.001, iou=0.70,
                        max_det=300, rect=True, half=False, augment=False,
                        seed=42, plots=True, project=str(ROOT / "runs/sota_baselines"),
                        name=f"urpc_rtdetr_l_{split}_20261009", exist_ok=False)
        from ultralytics.utils.torch_utils import get_flops
        model = RTDETR(str(weights))
        parameters = sum(p.numel() for p in model.model.parameters())
        gflops = get_flops(model.model, imgsz=640)
        metrics = model.val(**settings)
        result = dict(checkpoint=str(weights), settings=settings,
                      results=metrics.results_dict, AP75=float(metrics.box.map75),
                      AP90=float(metrics.box.all_ap[:, 8].mean()),
                      class_ap=metrics.box.all_ap.tolist(), speed=metrics.speed,
                      parameters=parameters, GFLOPs=gflops,
                      per_class=[dict(class_id=int(c), name=model.names[int(c)],
                                      P=float(metrics.box.p[i]), R=float(metrics.box.r[i]),
                                      AP50=float(metrics.box.all_ap[i, 0]),
                                      AP75=float(metrics.box.all_ap[i, 5]),
                                      AP90=float(metrics.box.all_ap[i, 8]),
                                      AP50_95=float(metrics.box.all_ap[i].mean()))
                                 for i, c in enumerate(metrics.box.ap_class_index)])
        output = Path(metrics.save_dir) / f"{split}_metrics.json"
        output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
