"""Short, fixed-input checks for the optional Slide classification loss."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.torch_utils import init_seeds


def evaluate(model, raw, batch, mode):
    model.args.cls_loss_type = mode
    criterion = v8DetectionLoss(model)
    preds = {k: v.detach().clone().requires_grad_() for k, v in raw.items() if k != "feats"}
    preds["feats"] = raw["feats"]
    assigned, loss, _ = criterion.get_assigned_targets_and_loss(preds, batch)
    (loss.sum() * preds["boxes"].shape[0]).backward()
    return {
        "loss": loss.detach(),
        "boxes_grad": preds["boxes"].grad,
        "scores_grad": preds["scores"].grad,
        "fg": assigned[0],
        "target_scores": criterion.last_target_scores_raw,
    }, assigned, criterion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-reference", action="store_true")
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/slide_loss_checks")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu" if args.device == "cpu" else f"cuda:{args.device}")
    init_seeds(42, deterministic=True)
    model = DetectionModel(str(ROOT / "yolo11n-uddca-srcf-p5p4-only.yaml"), nc=4, verbose=False).to(device)
    model.args = get_cfg()
    model.train()
    reference = args.out / "prechange_bce.pt"
    if args.capture_reference:
        assert not reference.exists(), "Do not overwrite the pre-change reference."
        images = torch.rand(1, 3, 640, 640, device=device)
        with torch.no_grad():
            raw = model(images)
        batches = {
            "foreground": {"batch_idx": torch.tensor([0.], device=device),
                           "cls": torch.tensor([[2.]], device=device),
                           "bboxes": torch.tensor([[.5, .5, .2, .2]], device=device)},
            "empty": {"batch_idx": torch.empty(0, device=device),
                      "cls": torch.empty(0, 1, device=device),
                      "bboxes": torch.empty(0, 4, device=device)},
        }
        results = {name: evaluate(model, raw, batch, "bce")[0] for name, batch in batches.items()}
        torch.save({"raw": raw, "batches": batches, "results": results, "images": images}, reference)
        print(f"Captured ORIGINAL loss and gradients: {reference}", flush=True)
        return

    from ultralytics.utils.loss import slide_loss_weights

    saved = torch.load(reference, map_location=device)
    report = {"prechange_reference": str(reference), "device": str(device), "checks": {}}
    mu = torch.tensor(.5, device=device)
    # The helper computes mu from ordinary IoU; this pair has exactly IoU=0.5.
    box = torch.tensor([[[0., 0., 2., 2.]]], device=device)
    gt = torch.tensor([[[0., 0., 1., 2.]]], device=device)
    _, measured_mu = slide_loss_weights(mu, box, gt, torch.ones(1, 1, dtype=torch.bool, device=device))
    # bbox_iou includes epsilon, so test exact piecewise boundaries with its actual mu.
    lower = measured_mu - .1
    t = torch.stack([measured_mu.new_tensor(0), lower, torch.nextafter(lower, measured_mu),
                     measured_mu - .01, measured_mu, measured_mu.new_tensor(.75), measured_mu.new_tensor(1)])
    t.requires_grad_()
    box.requires_grad_()
    weights, _ = slide_loss_weights(t, box, gt, torch.ones(1, 1, dtype=torch.bool, device=device))
    expected = torch.stack([mu.new_tensor(1), mu.new_tensor(1), (1-measured_mu).exp(),
                            (1-measured_mu).exp(), (1-measured_mu).exp(), mu.new_tensor(.25).exp(), mu.new_tensor(1)]).detach()
    torch.testing.assert_close(weights, expected, rtol=1e-6, atol=1e-7)
    assert not weights.requires_grad and not measured_mu.requires_grad
    _, floor_mu = slide_loss_weights(t, box, gt + 100, torch.ones(1, 1, dtype=torch.bool, device=device))
    torch.testing.assert_close(floor_mu, mu.new_tensor(.2), rtol=0, atol=0)
    report["checks"]["piecewise_boundaries"] = {"targets": t.tolist(), "weights": weights.tolist(), "mu": measured_mu.item()}

    for name, batch in saved["batches"].items():
        bce, assigned, criterion = evaluate(model, saved["raw"], batch, "bce")
        for key, value in saved["results"][name].items():
            assert (bce[key] is None if value is None else torch.equal(bce[key], value)), f"Pre-change BCE mismatch: {name}/{key}"
        slide, slide_assigned, _ = evaluate(model, saved["raw"], batch, "slide")
        assert torch.equal(bce["fg"], slide["fg"])
        assert torch.equal(bce["target_scores"], slide["target_scores"])
        assert torch.equal(bce["loss"][[0, 2]], slide["loss"][[0, 2]])
        assert (slide["boxes_grad"] is None if bce["boxes_grad"] is None
                else torch.equal(bce["boxes_grad"], slide["boxes_grad"]))
        for key in ("loss", "boxes_grad", "scores_grad"):
            if slide[key] is not None:
                assert torch.isfinite(slide[key]).all(), f"Nonfinite {name}/{key}"
        anchors, strides = make_anchors(saved["raw"]["feats"], criterion.stride, .5)
        decoded = criterion.bbox_decode(anchors, saved["raw"]["boxes"].permute(0, 2, 1).contiguous())
        w, batch_mu = slide_loss_weights(slide["target_scores"], decoded * strides, assigned[2], assigned[0])
        scores = saved["raw"]["scores"].permute(0, 2, 1).contiguous()
        manual = (criterion.bce(scores, slide["target_scores"]) * w).sum() / max(slide["target_scores"].sum(), 1)
        torch.testing.assert_close(slide["loss"][1], manual * model.args.cls, rtol=0, atol=0)
        if name == "empty":
            assert batch_mu.item() == .5 and torch.equal(w, torch.ones_like(w))
            assert torch.equal(bce["loss"], slide["loss"])
        else:
            assert slide["fg"].sum() > 0
        # Full model backward, not just cached prediction leaves.
        model.zero_grad(set_to_none=True)
        model.args.cls_loss_type = "slide"
        full_loss, _ = v8DetectionLoss(model)(model(saved["images"]), batch)
        full_loss.sum().backward()
        assert torch.isfinite(full_loss).all()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if name == "foreground":
            assert model.model[-1].cv2[0][-1].weight.grad is not None
        assert model.model[-1].cv3[0][-1].weight.grad is not None
        report["checks"][name] = {"prechange_bce_loss_and_gradients_exact": True,
            "tal_unchanged": True, "box_dfl_and_box_gradients_exact": True,
            "foreground_count": int(slide["fg"].sum()), "mu": batch_mu.item(),
            "bce_loss": bce["loss"].tolist(), "slide_loss": slide["loss"].tolist(),
            "full_model_backward_finite": True}
    path = args.out / "results.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"PASS: {path}")


if __name__ == "__main__":
    main()
