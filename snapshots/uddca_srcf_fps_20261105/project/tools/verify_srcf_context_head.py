"""Minimal construction, identity, gradient, and timing checks for SRCFContextDetect."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel


def load_state(model: torch.nn.Module, checkpoint: Path) -> tuple[int, int]:
    checkpoint_data = torch.load(checkpoint, map_location="cpu")
    source = checkpoint_data["model"].float().state_dict()
    target = model.state_dict()
    matched = {key: value for key, value in source.items() if key in target and value.shape == target[key].shape}
    model.load_state_dict(matched, strict=False)
    return len(matched), len(target)


def build_model(yaml_path: str, nc: int, device: torch.device) -> torch.nn.Module:
    path = Path(yaml_path)
    if not path.is_absolute():
        path = ROOT / path
    return DetectionModel(str(path), nc=nc, verbose=False).to(device)


def finite_gradients(model: torch.nn.Module) -> bool:
    return all(param.grad is None or torch.isfinite(param.grad).all() for param in model.parameters())


def feature_outputs(model: torch.nn.Module, image: torch.Tensor) -> dict[int, torch.Tensor]:
    outputs = []
    value = image
    for layer in model.model[:-1]:
        if layer.f != -1:
            value = outputs[layer.f] if isinstance(layer.f, int) else [value if j == -1 else outputs[j] for j in layer.f]
        value = layer(value)
        outputs.append(value)
    return {index: outputs[index] for index in (13, 16, 19, 22)}


def tensor_error(left: torch.Tensor, right: torch.Tensor) -> dict[str, float]:
    error = (left.float() - right.float()).abs()
    return {"max": error.max().item(), "mean": error.mean().item()}


def grad_norm(model: torch.nn.Module, prefix: str) -> float:
    values = [p.grad.detach().float().norm().item() for name, p in model.named_parameters() if name.startswith(prefix) and p.grad is not None]
    return sum(values) ** 0.5 if values else 0.0


def time_model(model: torch.nn.Module, image: torch.Tensor, repeats: int = 20) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(3):
            model(image)
        if image.is_cuda:
            torch.cuda.synchronize(image.device)
        start = time.perf_counter()
        for _ in range(repeats):
            model(image)
        if image.is_cuda:
            torch.cuda.synchronize(image.device)
    return (time.perf_counter() - start) * 1000 / repeats


def profile_gflops(model: torch.nn.Module, image: torch.Tensor) -> float | None:
    try:
        from thop import profile

        model.eval()
        flops, _ = profile(model, inputs=(image,), verbose=False)
        return flops / 1e9
    except Exception:
        return None


def real_batch_check(args, checkpoint: Path, device: torch.device) -> dict:
    trainer = DetectionTrainer(
        overrides={
            "model": str((ROOT / args.yaml).resolve()),
            "data": str((ROOT / args.data).resolve()),
            "device": args.device,
            "batch": args.real_batch_size,
            "imgsz": 640,
            "epochs": 1,
            "patience": 1,
            "workers": 0,
            "amp": False,
            "pretrained": False,
            "optimizer": "SGD",
            "lr0": 0.01,
            "momentum": 0.937,
            "cache": False,
            "plots": False,
            "project": "runs/verify_srcf_context_head",
            "name": "real_batch",
            "exist_ok": True,
        }
    )
    trainer._setup_train()
    loaded, total = load_state(trainer.model, checkpoint)
    batch = trainer.preprocess_batch(next(iter(trainer.train_loader)))
    trainer.model.train()
    tracked_prefixes = (
        "model.23.context_out",
        "model.23.context_proj",
        "model.23.cv3",
        "model.23.cv2",
        "model.12",
        "model.2",
    )
    snapshots = {
        prefix: [parameter.detach().clone() for name, parameter in trainer.model.named_parameters() if name.startswith(prefix)]
        for prefix in tracked_prefixes
    }
    trainer.optimizer.zero_grad(set_to_none=True)
    predictions = trainer.model(batch["img"])
    loss_vector, loss_items = trainer.model.loss(batch, predictions)
    loss = loss_vector.sum()
    loss.backward()
    finite_loss = bool(torch.isfinite(loss))
    finite_grad = finite_gradients(trainer.model)
    gradient_norms = {prefix: grad_norm(trainer.model, prefix) for prefix in tracked_prefixes}
    trainer.optimizer.step()
    update_norms = {
        prefix: sum(
            (parameter.detach() - before).float().norm().item() ** 2
            for before, (name, parameter) in zip(
                snapshots[prefix],
                [(name, parameter) for name, parameter in trainer.model.named_parameters() if name.startswith(prefix)],
            )
        )
        ** 0.5
        for prefix in tracked_prefixes
    }
    with torch.no_grad():
        batch_features = feature_outputs(trainer.model, batch["img"])
    batch_feature_stats = {
        str(index): {
            "mean": value.float().mean().item(),
            "std": value.float().std(unbiased=False).item(),
            "shape": list(value.shape),
        }
        for index, value in batch_features.items()
    }
    return {
        "loaded_tensors": [loaded, total],
        "batch_images": int(batch["img"].shape[0]),
        "loss": float(loss.detach().cpu()),
        "loss_vector": [float(value) for value in loss_vector.detach().cpu().flatten()],
        "loss_items": [float(value) for value in loss_items.detach().cpu().flatten()],
        "finite_loss": finite_loss,
        "finite_gradients": finite_grad,
        "optimizer_step": True,
        "gradient_norms": gradient_norms,
        "update_norms": update_norms,
        "feature_stats": batch_feature_stats,
        "device": str(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--yaml", default="yolo11n-uddca-srcf-context-head.yaml")
    parser.add_argument("--baseline-yaml", default="yolo11n-uddca-srcf-p5p4-only.yaml")
    parser.add_argument(
        "--checkpoint",
        default="ultralytics/runs/detect/runs/train/baseline_exp_25-109/weights/best.pt",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--nc", type=int, default=4)
    parser.add_argument("--data", default="duo.yaml")
    parser.add_argument("--real-batch-size", type=int, default=2)
    parser.add_argument("--skip-real-batch", action="store_true")
    parser.add_argument("--out", default="runs/verify_srcf_context_head/report.json")
    args = parser.parse_args()

    device_name = f"cuda:{args.device}" if args.device.isdigit() else args.device
    device = torch.device(device_name)
    baseline = build_model(args.baseline_yaml, args.nc, device)
    candidate = build_model(args.yaml, args.nc, device)
    matched_base, total_base = load_state(baseline, Path(args.checkpoint))
    matched_candidate, total_candidate = load_state(candidate, Path(args.checkpoint))

    baseline.eval()
    candidate.eval()
    torch.manual_seed(42)
    image = torch.rand(1, 3, 640, 640, device=device)
    with torch.no_grad():
        base_out = baseline(image)
        candidate_out = candidate(image)
    base_decoded, base_raw = base_out
    candidate_decoded, candidate_raw = candidate_out
    identity_error = tensor_error(base_decoded, candidate_decoded)
    raw_box_error = tensor_error(base_raw["boxes"], candidate_raw["boxes"])
    raw_score_error = tensor_error(base_raw["scores"], candidate_raw["scores"])
    with torch.no_grad():
        base_features = feature_outputs(baseline, image)
        candidate_features = feature_outputs(candidate, image)
    feature_stats = {
        str(index): {
            "baseline_mean": value.float().mean().item(),
            "baseline_std": value.float().std(unbiased=False).item(),
            "candidate_mean": candidate_features[index].float().mean().item(),
            "candidate_std": candidate_features[index].float().std(unbiased=False).item(),
        }
        for index, value in base_features.items()
    }

    baseline.train()
    candidate.train()
    with torch.no_grad():
        base_train_raw = baseline(image)
        candidate_train_raw = candidate(image)
    train_box_error = tensor_error(base_train_raw["boxes"], candidate_train_raw["boxes"])
    train_score_error = tensor_error(base_train_raw["scores"], candidate_train_raw["scores"])

    head = candidate.model[-1]
    candidate.train()
    optimizer = torch.optim.SGD(candidate.parameters(), lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    train_preds = candidate(image)
    (train_preds["scores"].float().mean() + train_preds["boxes"].float().mean()).backward()
    output_grad = max(
        (module.weight.grad.abs().max().item() for module in head.context_out if module.weight.grad is not None),
        default=0.0,
    )
    inner_grad_first = max(
        (module[0].weight.grad.abs().max().item() for module in head.local_proj if module[0].weight.grad is not None),
        default=0.0,
    )
    finite_first = finite_gradients(candidate)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    train_preds = candidate(image)
    (train_preds["scores"].float().mean() + train_preds["boxes"].float().mean()).backward()
    inner_grad_second = max(
        (module[0].weight.grad.abs().max().item() for module in head.local_proj if module[0].weight.grad is not None),
        default=0.0,
    )
    finite_second = finite_gradients(candidate)

    baseline_fused = build_model(args.baseline_yaml, args.nc, device)
    candidate_fused = build_model(args.yaml, args.nc, device)
    load_state(baseline_fused, Path(args.checkpoint))
    load_state(candidate_fused, Path(args.checkpoint))
    baseline_fused.eval()
    candidate_fused.eval()
    with torch.no_grad():
        before_fuse = candidate_fused(image)
    baseline_fused.fuse(verbose=False)
    candidate_fused.fuse(verbose=False)
    with torch.no_grad():
        after_fuse = candidate_fused(image)
        baseline_fused_output = baseline_fused(image)
        candidate_fused_output = candidate_fused(image)
    fuse_error = tensor_error(before_fuse[0], after_fuse[0])

    real_batch = None if args.skip_real_batch else real_batch_check(args, Path(args.checkpoint), device)

    baseline.eval()
    candidate.eval()
    report = {
        "device": str(device),
        "input": [1, 3, 640, 640],
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "matched_tensors": {
            "baseline": [matched_base, total_base],
            "candidate": [matched_candidate, total_candidate],
        },
        "output_shape": list(base_decoded.shape),
        "raw_output_shape": {"boxes": list(base_raw["boxes"].shape), "scores": list(base_raw["scores"].shape)},
        "identity_error_eval_decoded": identity_error,
        "identity_error_eval_raw_boxes": raw_box_error,
        "identity_error_eval_raw_scores": raw_score_error,
        "identity_error_train_raw_boxes": train_box_error,
        "identity_error_train_raw_scores": train_score_error,
        "fuse_error_decoded": fuse_error,
        "fuse_output_shape": list(baseline_fused_output[0].shape),
        "feature_stats": feature_stats,
        "gradient": {
            "output_projection_max_abs_first_backward": output_grad,
            "inner_projection_max_abs_first_backward": inner_grad_first,
            "inner_projection_max_abs_second_backward": inner_grad_second,
            "finite_first": finite_first,
            "finite_second": finite_second,
        },
        "parameters": {
            "baseline": sum(p.numel() for p in baseline.parameters()),
            "candidate": sum(p.numel() for p in candidate.parameters()),
            "added": sum(p.numel() for p in candidate.parameters()) - sum(p.numel() for p in baseline.parameters()),
        },
        "gflops": {"baseline": profile_gflops(baseline, image), "candidate": profile_gflops(candidate, image)},
        "latency_ms": {"baseline": time_model(baseline, image), "candidate": time_model(candidate, image)},
        "real_batch": real_batch,
    }
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
