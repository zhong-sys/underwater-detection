"""Audit feature-space, optimization, and normalization compatibility before training."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel


CASES = {
    "duo": {
        "data": "duo.yaml",
        "checkpoint": "ultralytics/runs/detect/runs/train/baseline_exp_25-109/weights/best.pt",
    },
    "urpc2021": {
        "data": "urpc2021_nonempty_balanced_811.yaml",
        "checkpoint": "ultralytics/runs/detect/runs/train/baseline_exp_25-150/weights/best.pt",
    },
}


def load_state(model: torch.nn.Module, checkpoint: Path) -> tuple[int, int]:
    data = torch.load(checkpoint, map_location="cpu")
    source = data["model"].float().state_dict()
    target = model.state_dict()
    matched = {key: value for key, value in source.items() if key in target and value.shape == target[key].shape}
    model.load_state_dict(matched, strict=False)
    return len(matched), len(target)


def feature_outputs(model: torch.nn.Module, image: torch.Tensor) -> dict[int, torch.Tensor]:
    outputs = []
    value = image
    for layer in model.model[:-1]:
        if layer.f != -1:
            value = outputs[layer.f] if isinstance(layer.f, int) else [value if j == -1 else outputs[j] for j in layer.f]
        value = layer(value)
        outputs.append(value)
    return {index: outputs[index] for index in (13, 16, 19, 22)}


def stats(value: torch.Tensor) -> dict[str, float | list[int]]:
    value = value.detach().float()
    return {
        "shape": list(value.shape),
        "mean": value.mean().item(),
        "std": value.std(unbiased=False).item(),
        "abs_mean": value.abs().mean().item(),
        "p01": torch.quantile(value.flatten(), 0.01).item(),
        "p99": torch.quantile(value.flatten(), 0.99).item(),
    }


def adapter_stats(head: torch.nn.Module, features: dict[int, torch.Tensor]) -> dict[str, dict[str, float | list[int]]]:
    context = head.context_proj(features[13])
    context_p3 = F.interpolate(context, size=features[16].shape[-2:], mode="nearest")
    result = {"F13": stats(features[13]), "F16": stats(features[16]), "F19": stats(features[19]), "F22": stats(features[22])}
    for name, feature, semantic, level in (("P3", features[16], context_p3, 0), ("P4", features[19], context, 1)):
        local = head.local_proj[level](feature)
        local_3 = head.local_conv3[level](local)
        local_5 = head.local_conv5[level](local)
        gate = head.context_gates[level](torch.cat((local, semantic), dim=1)).softmax(dim=1)
        mixed = gate[:, 0:1] * local_3 + gate[:, 1:2] * local_5
        result[f"{name}.X"] = stats(local)
        result[f"{name}.S"] = stats(semantic)
        result[f"{name}.L"] = stats(local_3)
        result[f"{name}.C"] = stats(local_5)
        result[f"{name}.mixed"] = stats(mixed)
        result[f"{name}.gate_local"] = stats(gate[:, 0:1])
        result[f"{name}.gate_context"] = stats(gate[:, 1:2])
        result[f"{name}.output_weight_abs_mean"] = {"value": float(head.context_out[level].weight.detach().abs().mean())}
    return result


def grouped_parameters(model: torch.nn.Module) -> dict[str, list[tuple[str, torch.nn.Parameter]]]:
    groups: dict[str, list[tuple[str, torch.nn.Parameter]]] = {
        "adapter_out": [],
        "adapter_inner": [],
        "detect_cls": [],
        "detect_reg": [],
        "srcf": [],
        "uddca": [],
    }
    for name, parameter in model.named_parameters():
        if name.startswith("model.23.context_out"):
            groups["adapter_out"].append((name, parameter))
        elif name.startswith(("model.23.context_", "model.23.local_")):
            groups["adapter_inner"].append((name, parameter))
        elif name.startswith("model.23.cv3"):
            groups["detect_cls"].append((name, parameter))
        elif name.startswith("model.23.cv2"):
            groups["detect_reg"].append((name, parameter))
        elif name.startswith("model.12"):
            groups["srcf"].append((name, parameter))
        elif name.startswith(("model.2", "model.4")):
            groups["uddca"].append((name, parameter))
    return groups


def norm(values: list[torch.Tensor]) -> float:
    return float(sum(value.float().pow(2).sum() for value in values).sqrt()) if values else 0.0


def optimization_probe(trainer: DetectionTrainer, steps: int = 5) -> list[dict]:
    model = trainer.model
    model.train()
    groups = grouped_parameters(model)
    iterator = iter(trainer.train_loader)
    records = []
    for step in range(steps):
        batch = trainer.preprocess_batch(next(iterator))
        before = {group: [parameter.detach().clone() for _, parameter in values] for group, values in groups.items()}
        trainer.optimizer.zero_grad(set_to_none=True)
        predictions = model(batch["img"])
        loss_vector, loss_items = model.loss(batch, predictions)
        loss = loss_vector.sum()
        loss.backward()
        gradients = {group: norm([parameter.grad for _, parameter in values if parameter.grad is not None]) for group, values in groups.items()}
        trainer.optimizer.step()
        updates = {
            group: norm([parameter.detach() - old for old, (_, parameter) in zip(before[group], values)])
            for group, values in groups.items()
        }
        records.append(
            {
                "step": step + 1,
                "loss": float(loss.detach().cpu()),
                "loss_items": [float(value) for value in loss_items.detach().cpu().flatten()],
                "gradient_norm": gradients,
                "parameter_update_norm": updates,
                "parameter_norm": {group: norm([parameter.detach() for _, parameter in values]) for group, values in groups.items()},
                "relative_update": {
                    group: updates[group] / max(norm([parameter.detach() for _, parameter in values]), 1e-12)
                    for group, values in groups.items()
                },
                "finite_loss": bool(torch.isfinite(loss)),
                "finite_gradients": all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None),
            }
        )
    return records


def build_trainer(case: dict, device: str, name: str) -> DetectionTrainer:
    trainer = DetectionTrainer(
        overrides={
            "model": str((ROOT / "yolo11n-uddca-srcf-context-head.yaml").resolve()),
            "data": str((ROOT / case["data"]).resolve()),
            "device": device,
            "batch": 16,
            "imgsz": 640,
            "epochs": 1,
            "patience": 1,
            "workers": 0,
            "amp": False,
            "pretrained": False,
            "optimizer": "SGD",
            "lr0": 0.01,
            "momentum": 0.937,
            "weight_decay": 0.0005,
            "cache": False,
            "plots": False,
            "project": "runs/audit_srcf_context_compatibility",
            "name": name,
            "exist_ok": True,
        }
    )
    trainer._setup_train()
    load_state(trainer.model, (ROOT / case["checkpoint"]).resolve())
    return trainer


def main() -> None:
    device = sys.argv[1] if len(sys.argv) > 1 else "0"
    report = {"audit": "SRCFContextDetect compatibility", "device": device, "cases": {}}
    for name, case in CASES.items():
        trainer = build_trainer(case, device, name)
        batch = trainer.preprocess_batch(next(iter(trainer.train_loader)))
        model = trainer.model
        model.eval()
        with torch.no_grad():
            features = feature_outputs(model, batch["img"])
            adapter = adapter_stats(model.model[-1], features)
        trainer.model.train()
        report["cases"][name] = {
            "data": str((ROOT / case["data"]).resolve()),
            "checkpoint": str((ROOT / case["checkpoint"]).resolve()),
            "batch_shape": list(batch["img"].shape),
            "feature_and_adapter_stats": adapter,
            "optimization_probe": optimization_probe(trainer),
            "normalization_review": {
                "new_bn_or_gn": 0,
                "new_activations": "SiLU after context/local 1x1 projections; no new normalization",
                "fusion_boundary": "F_l + R_l, followed by the original Detect classification branch",
                "regression_path": "F_l is passed unchanged to the original regression branch",
            },
        }
    output = ROOT / "runs/audit_srcf_context_compatibility/report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
