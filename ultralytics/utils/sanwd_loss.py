"""Scale-adaptive Normalized Wasserstein Distance loss."""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn


def nwd_auxiliary_loss(
    pred_boxes_px: torch.Tensor,
    target_boxes_px: torch.Tensor,
    target_scores: torch.Tensor,
    target_scores_sum: torch.Tensor,
    input_hw: tuple[int, int],
    mode: str = "plain",
    c_ratio: float = 0.02,
    scale_mid: float = 0.05,
    scale_temp: float = 0.02,
) -> torch.Tensor:
    """Compute the configured NWD auxiliary loss for TAL-positive boxes."""
    if pred_boxes_px.ndim != 2 or pred_boxes_px.shape[-1] != 4:
        raise ValueError(f"pred_boxes_px must have shape [N, 4], got {tuple(pred_boxes_px.shape)}.")
    if target_boxes_px.shape != pred_boxes_px.shape:
        raise ValueError(
            "target_boxes_px must have the same shape as pred_boxes_px, "
            f"got {tuple(target_boxes_px.shape)} and {tuple(pred_boxes_px.shape)}."
        )
    if target_scores.ndim not in {1, 2} or target_scores.shape[0] != pred_boxes_px.shape[0]:
        raise ValueError(
            "target_scores must have shape [N] or [N, C] with the same N as the boxes, "
            f"got {tuple(target_scores.shape)}."
        )
    if not pred_boxes_px.is_floating_point() or not target_boxes_px.is_floating_point():
        raise TypeError("NWD boxes must use floating-point tensors.")
    if pred_boxes_px.device != target_boxes_px.device or pred_boxes_px.device != target_scores.device:
        raise ValueError("NWD boxes and target scores must be on the same device.")
    if len(input_hw) != 2 or int(input_hw[0]) <= 0 or int(input_hw[1]) <= 0:
        raise ValueError(f"input_hw must contain positive (H, W), got {input_hw}.")
    if mode not in {"plain", "scale"}:
        raise ValueError(f"Unknown NWD mode '{mode}', expected 'plain' or 'scale'.")
    if c_ratio <= 0.0 or scale_temp <= 0.0:
        raise ValueError("c_ratio and scale_temp must be positive.")

    if pred_boxes_px.shape[0] == 0:
        return pred_boxes_px.sum() * 0.0

    # Keep the prediction graph intact while doing the distance/exponential calculation in float32.
    pred = pred_boxes_px.float()
    target = target_boxes_px.detach().float()
    pred_center = 0.5 * (pred[:, :2] + pred[:, 2:])
    target_center = 0.5 * (target[:, :2] + target[:, 2:])
    pred_wh = pred[:, 2:] - pred[:, :2]
    target_wh = target[:, 2:] - target[:, :2]
    v = torch.cat((pred_center - target_center, 0.5 * (pred_wh - target_wh)), dim=-1)
    distance = torch.linalg.vector_norm(v, dim=-1)

    height, width = int(input_hw[0]), int(input_hw[1])
    normalization = pred.new_tensor(c_ratio * math.sqrt(height * width))
    loss_nwd = -torch.expm1(-distance / normalization)

    if mode == "plain":
        weight = torch.ones_like(loss_nwd)
    else:
        gt_area = target_wh[:, 0] * target_wh[:, 1]
        scale = torch.sqrt(gt_area / float(height * width))
        weight = torch.sigmoid((scale_mid - scale) / scale_temp)

    quality = target_scores.sum(dim=-1) if target_scores.ndim == 2 else target_scores
    quality = quality.reshape(-1).float()
    denominator = torch.as_tensor(target_scores_sum, device=pred.device, dtype=torch.float32).reshape(())
    return (quality * weight * loss_nwd).sum() / denominator


class ScaleAdaptiveNWDLoss(nn.Module):
    """Compute an NWD auxiliary loss weighted toward small ground-truth boxes."""

    DEFAULT_ETA = 0.25
    DEFAULT_TAU = 35.381376268811245
    DEFAULT_KAPPA = 8.845344067202811
    DEFAULT_CONSTANT = 35.381376268811245

    def __init__(
        self,
        eta: float | None = None,
        tau: float | None = None,
        kappa: float | None = None,
        constant: float | None = None,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.eta = self._resolve_value(eta, "SANWD_ETA", self.DEFAULT_ETA)
        self.tau = self._resolve_value(tau, "SANWD_TAU", self.DEFAULT_TAU)
        self.kappa = self._resolve_value(kappa, "SANWD_KAPPA", self.DEFAULT_KAPPA)
        self.constant = self._resolve_value(constant, "SANWD_CONSTANT", self.DEFAULT_CONSTANT)
        self.eps = float(eps)

        if self.eta < 0:
            raise ValueError(f"eta must be >= 0, got {self.eta}.")
        for name, value in (("tau", self.tau), ("kappa", self.kappa), ("constant", self.constant)):
            if value <= 0:
                raise ValueError(f"{name} must be > 0, got {value}.")
        if self.eps <= 0:
            raise ValueError(f"eps must be > 0, got {self.eps}.")

    @staticmethod
    def _resolve_value(value: float | None, env_name: str, default: float) -> float:
        """Resolve an explicit value first, then an environment value, then the default."""
        if value is not None:
            return float(value)
        raw_value = os.getenv(env_name)
        if raw_value is None:
            return float(default)
        try:
            return float(raw_value)
        except ValueError as exc:
            raise ValueError(f"Environment variable {env_name} must be a float, got {raw_value!r}.") from exc

    @staticmethod
    def _validate_boxes(boxes: torch.Tensor, name: str) -> None:
        if not isinstance(boxes, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(boxes).__name__}.")
        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError(f"{name} must have shape [N, 4], got {tuple(boxes.shape)}.")
        if not boxes.is_floating_point():
            raise TypeError(f"{name} must use a floating-point dtype, got {boxes.dtype}.")

    def forward(
        self, pred_boxes_px: torch.Tensor, target_boxes_px: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return auxiliary NWD loss, raw NWD loss, and scale weight, each shaped [N, 1]."""
        self._validate_boxes(pred_boxes_px, "pred_boxes_px")
        self._validate_boxes(target_boxes_px, "target_boxes_px")
        if pred_boxes_px.shape != target_boxes_px.shape:
            raise ValueError(
                "pred_boxes_px and target_boxes_px must have identical shapes, "
                f"got {tuple(pred_boxes_px.shape)} and {tuple(target_boxes_px.shape)}."
            )
        if pred_boxes_px.device != target_boxes_px.device:
            raise ValueError(
                "pred_boxes_px and target_boxes_px must be on the same device, "
                f"got {pred_boxes_px.device} and {target_boxes_px.device}."
            )

        if pred_boxes_px.shape[0] == 0:
            empty = pred_boxes_px.new_empty((0, 1))
            return empty, empty.clone(), empty.clone()

        # Compute in float32 under AMP while preserving autograd to the original prediction tensor.
        pred = pred_boxes_px.float()
        target = target_boxes_px.detach().float()

        pred_cx = (pred[:, 0] + pred[:, 2]) * 0.5
        pred_cy = (pred[:, 1] + pred[:, 3]) * 0.5
        pred_w = (pred[:, 2] - pred[:, 0]).clamp_min(self.eps)
        pred_h = (pred[:, 3] - pred[:, 1]).clamp_min(self.eps)

        target_cx = (target[:, 0] + target[:, 2]) * 0.5
        target_cy = (target[:, 1] + target[:, 3]) * 0.5
        target_w = (target[:, 2] - target[:, 0]).clamp_min(self.eps)
        target_h = (target[:, 3] - target[:, 1]).clamp_min(self.eps)

        wasserstein_sq = (pred_cx - target_cx).square() + (pred_cy - target_cy).square()
        wasserstein_sq = wasserstein_sq + 0.25 * (
            (pred_w - target_w).square() + (pred_h - target_h).square()
        )
        distance = (torch.sqrt(wasserstein_sq + self.eps) - self.eps**0.5).clamp_min(0.0)
        nwd_similarity = torch.exp(-distance / self.constant)
        nwd_loss = (1.0 - nwd_similarity).unsqueeze(-1)

        target_scale = torch.sqrt(target_w * target_h + self.eps)
        scale_weight = torch.sigmoid((self.tau - target_scale) / self.kappa).unsqueeze(-1)
        auxiliary_nwd_loss = self.eta * scale_weight * nwd_loss

        expected_shape = (pred_boxes_px.shape[0], 1)
        for name, value in (
            ("auxiliary_nwd_loss", auxiliary_nwd_loss),
            ("nwd_loss", nwd_loss),
            ("scale_weight", scale_weight),
        ):
            if value.shape != expected_shape:
                raise RuntimeError(f"{name} must have shape {expected_shape}, got {tuple(value.shape)}.")
        return auxiliary_nwd_loss, nwd_loss, scale_weight
