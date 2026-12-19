"""Read-only Slide/TAL weighting probe on a fixed DUO train subset (no training/test)."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.loss import slide_loss_weights, v8DetectionLoss
from ultralytics.utils.metrics import bbox_iou
from audit_fps_class_gradient import build_fixed_train_batches


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    n = len(rows)
    up = sum(max(-r["g_bce"], 0) for r in rows)
    down = sum(max(r["g_bce"], 0) for r in rows)
    extra_up = sum(max(-r["g_slide"], 0) - max(-r["g_bce"], 0) for r in rows)
    extra_down = sum(max(r["g_slide"], 0) - max(r["g_bce"], 0) for r in rows)
    high = [r for r in rows if r["iou"] >= .75]
    return {"positives": n, "gt_count": len({(r["image"], r["gt_index"]) for r in rows}),
            "iou_mean": float(np.mean([r["iou"] for r in rows])) if n else None,
            "tal_t_mean": float(np.mean([r["t"] for r in rows])) if n else None,
            "weight_mean": float(np.mean([r["weight"] for r in rows])) if n else None,
            "weighted_fraction": sum(r["weight"] > 1 for r in rows) / n if n else None,
            "region_disagreement_fraction": sum(r["region_t"] != r["region_iou"] for r in rows) / n if n else None,
            "iou75_count": len(high),
            "iou75_unweighted_fraction": sum(r["weight"] == 1 for r in high) / len(high) if high else None,
            "bce_up": up, "bce_down": down, "extra_up": extra_up, "extra_down": extra_down,
            "up_multiplier": (up + extra_up) / up if up else None,
            "down_multiplier": (down + extra_down) / down if down else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="0")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--out", type=Path, default=ROOT / "reports/slide_loss_probe")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    device = torch.device(f"cuda:{args.device}")
    specs = {
        "exp109": ROOT / "ultralytics/runs/detect/runs/train/baseline_exp_25-109/weights/best.pt",
        "slide_seed42": ROOT / "runs/slide_loss/duo_uddca_srcf_slide_seed42/weights/best.pt",
    }
    data = check_det_dataset(str(ROOT / "duo.yaml"), autodownload=False)
    batches = None
    all_rows, batch_rows, groups = [], [], []
    summary = {"split": "train", "sampling_seed": 42, "images": args.samples,
               "imgsz": 640, "batch": args.batch, "augmentation": False, "precision": "FP32",
               "model_mode": "eval", "data": str(ROOT / "duo.yaml"),
               "size_definition": "GT letterbox pixel area: small<1024, medium<9216, else large",
               "gradient_unit": "cls gain * batch_size / max(sum(target_scores),1); no AMP/DDP scaling",
               "weights": {k: str(v) for k, v in specs.items()}, "models": {}}
    for role, path in specs.items():
        model = YOLO(str(path)).model.to(device).float().eval()
        model.requires_grad_(False)
        original_args = model.args if isinstance(model.args, dict) else vars(model.args)
        model.args = SimpleNamespace(**{**DEFAULT_CFG_DICT, **original_args, "cls_loss_type": "bce"})
        criterion = v8DetectionLoss(model)
        assert not criterion.fps_enabled and not criterion.high_iou_enabled and not criterion.cdpa_enabled
        assert criterion.class_weights is None
        bn = [(m, m.running_mean.clone(), m.running_var.clone(), m.num_batches_tracked.clone())
              for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
        if batches is None:
            batches, manifest, gt_counts = build_fixed_train_batches(model, data, args.batch, args.samples, 42)
            write_csv(args.out / "sample_images.csv", manifest)
            summary["sample_gt_by_class"] = gt_counts
        role_rows, role_batches = [], []
        for batch_id, source in enumerate(batches):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in source.items()}
            batch["img"] = batch["img"].float() / 255
            with torch.no_grad():
                output = model(batch["img"])
                raw = output[1]
                assigned, losses, _ = criterion.get_assigned_targets_and_loss(raw, batch)
                fg, gt_idx, gt_boxes, anchors, strides = assigned
                boxes = criterion.bbox_decode(anchors, raw["boxes"].permute(0, 2, 1).contiguous()) * strides
                targets = criterion.last_target_scores_raw
                weights, mu = slide_loss_weights(targets, boxes, gt_boxes, fg)
                bi, ai = fg.nonzero(as_tuple=True)
                iou = bbox_iou(boxes[fg], gt_boxes[fg], xywh=False).view(-1)
                cls = torch.empty_like(ai)
                for image_i in range(batch["img"].shape[0]):
                    mask = bi == image_i
                    labels = batch["cls"][batch["batch_idx"].view(-1) == image_i].view(-1).long()
                    cls[mask] = labels[gt_idx[bi[mask], ai[mask]]]
                t = targets[bi, ai, cls]
                w = weights[bi, ai, cls]
                area = (gt_boxes[fg][:, 2:] - gt_boxes[fg][:, :2]).prod(-1)
                denom = max(targets.sum(), 1)
            # Logits are detached leaves: no detector backward or optimizer.
            z = raw["scores"].permute(0, 2, 1).detach().clone().requires_grad_()
            factor = model.args.cls * batch["img"].shape[0]
            bce = criterion.bce(z, targets)
            l_bce = bce.sum() / denom * factor
            l_slide = (bce * weights).sum() / denom * factor
            g_bce = torch.autograd.grad(l_bce, z, retain_graph=True)[0]
            g_slide = torch.autograd.grad(l_slide, z)[0]
            torch.testing.assert_close(l_bce.detach(), losses[1] * batch["img"].shape[0])
            torch.testing.assert_close(g_slide, weights * g_bce, rtol=1e-5, atol=1e-8)
            assert torch.isfinite(g_slide).all() and torch.equal(g_bce[targets == 0], g_slide[targets == 0])
            p = z.detach().sigmoid()[bi, ai, cls]
            delta = g_slide - g_bce
            abs_bce, abs_slide = g_bce.abs().sum().item(), g_slide.abs().sum().item()
            br = {"model": role, "batch": batch_id, "mu": mu.item(), "denominator": float(denom),
                  "foreground": int(fg.sum()), "bce_cls_batch_scaled": l_bce.item(),
                  "slide_cls_batch_scaled": l_slide.item(), "bce_abs_gradient": abs_bce,
                  "slide_abs_gradient": abs_slide,
                  "extra_up_all_logits": (-delta.clamp_max(0)).sum().item(),
                  "extra_down_all_logits": delta.clamp_min(0).sum().item(),
                  "zero_target_gradient_unchanged": True}
            role_batches.append(br)
            region_t = torch.where(t <= mu - .1, 0, torch.where(t < mu, 1, 2))
            region_u = torch.where(iou <= mu - .1, 0, torch.where(iou < mu, 1, 2))
            values = torch.stack([bi, ai, cls, gt_idx[bi, ai], iou, t, p, w, area,
                                  region_t, region_u, g_bce[bi, ai, cls], g_slide[bi, ai, cls]], 1).cpu().tolist()
            for v in values:
                image_i, anchor_i, class_i, gt_i = map(int, v[:4])
                row = {"model": role, "batch": batch_id, "image": source["im_file"][image_i],
                       "gt_index": gt_i, "anchor": anchor_i, "class_id": class_i,
                       "class_name": data["names"][class_i], "iou": v[4], "t": v[5],
                       "probability": v[6], "weight": v[7], "gt_area": v[8],
                       "size": "small" if v[8] < 1024 else "medium" if v[8] < 9216 else "large",
                       "level": "P3" if anchor_i < 6400 else "P4" if anchor_i < 8000 else "P5",
                       "region_t": int(v[9]), "region_iou": int(v[10]), "mu": mu.item(),
                       "g_bce": v[11], "g_slide": v[12]}
                role_rows.append(row)
            print(f"{role} batch {batch_id+1}/{len(batches)}: fg={int(fg.sum())} mu={mu.item():.4f}", flush=True)
        for module, mean, var, tracked in bn:
            assert not module.training
            assert torch.equal(mean, module.running_mean) and torch.equal(var, module.running_var)
            assert torch.equal(tracked, module.num_batches_tracked)
        assert all(p.grad is None and not p.requires_grad for p in model.parameters())
        total = summarize(role_rows)
        total.update({"mu_min": min(r["mu"] for r in role_batches), "mu_max": max(r["mu"] for r in role_batches),
                      "all_logit_abs_gradient_multiplier": sum(r["slide_abs_gradient"] for r in role_batches) /
                                                            sum(r["bce_abs_gradient"] for r in role_batches),
                      "detector_and_bn_frozen_checks_passed": True})
        summary["models"][role] = total
        for field in ("class_name", "size", "level", "region_t"):
            for value in sorted({r[field] for r in role_rows}):
                groups.append({"model": role, "group": field, "value": value,
                               **summarize([r for r in role_rows if r[field] == value])})
        all_rows.extend(role_rows)
        batch_rows.extend(role_batches)
        del model, criterion, output, raw, bn
        torch.cuda.empty_cache()
    write_csv(args.out / "positive_candidates.csv", all_rows)
    write_csv(args.out / "batch_stats.csv", batch_rows)
    write_csv(args.out / "group_stats.csv", groups)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# Slide / TAL fixed-checkpoint train-sample probe", "",
             "128-image seed42 uniform train sample; eval FP32, no augmentation, no optimizer, no test.",
             "All ratios concern this sample, not the historical training trajectory.", "",
             "| Model | fg | mean IoU | mean t | weighted % | region disagreement % | IoU>=.75 unweighted % | up multiplier | down multiplier | all-logit abs multiplier |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for role, r in summary["models"].items():
        lines.append(f"| {role} | {r['positives']} | {r['iou_mean']:.4f} | {r['tal_t_mean']:.4f} | "
                     f"{100*r['weighted_fraction']:.2f} | {100*r['region_disagreement_fraction']:.2f} | "
                     f"{100*r['iou75_unweighted_fraction']:.2f} | {r['up_multiplier']:.4f} | "
                     f"{r['down_multiplier']:.4f} | {r['all_logit_abs_gradient_multiplier']:.4f} |")
    lines.extend(["", "## Interpretation limits", "",
                  "IoU and TAL t are distinct; region disagreement alone does not prove harmful weighting.",
                  "Weights multiply both upward and downward classification gradients. Soft positives are not all upward gradients.",
                  "Per-class/size/level counts and gradients: group_stats.csv. Matched GT identity includes image path.",
                  "Total gradient comparisons include unchanged background logits; foreground comparisons use the assigned true class.",
                  "Any proposed geometry-based weighting or normalization still needs a separate controlled validation experiment.",
                  "No detector parameter gradients were computed; all detector parameters stayed frozen and BN buffers unchanged."])
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
