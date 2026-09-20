"""Noise-aware wavelet detail downsampling for lightweight feature preservation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv


class NWDCDown(nn.Module):
    """Downsample while adding softly thresholded Haar high-frequency details."""

    def __init__(self, c1: int, c2: int, gamma_init: float = 0.1):
        super().__init__()
        if c1 <= 0 or c2 <= 0:
            raise ValueError(f"NWDCDown channels must be positive, got c1={c1}, c2={c2}.")

        self.c1 = c1
        self.c2 = c2
        self.base = Conv(c1, c2, 3, 2)
        self.detail_proj = Conv(3 * c1, c2, 1, 1, act=False)

        # Orthonormal 2x2 Haar high-frequency filters: LH, HL and HH. LL is omitted.
        haar_bands = torch.tensor(
            [
                [[-1.0, -1.0], [1.0, 1.0]],
                [[-1.0, 1.0], [-1.0, 1.0]],
                [[1.0, -1.0], [-1.0, 1.0]],
            ],
            dtype=torch.float32,
        ).div_(2.0)
        haar_weight = haar_bands[:, None].repeat(c1, 1, 1, 1)
        self.register_buffer("haar_weight", haar_weight, persistent=True)
        self.haar_groups = c1

        self.theta = nn.Parameter(torch.zeros(3))
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def _validate_input(self, x: torch.Tensor) -> None:
        """Validate the tensor contract shared by forward and diagnostics."""
        if x.ndim != 4:
            raise ValueError(f"NWDCDown expects BCHW input, got shape {tuple(x.shape)}.")
        if x.shape[1] != self.c1:
            raise ValueError(f"NWDCDown expects {self.c1} input channels, got {x.shape[1]}.")

    def _detail_components(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return raw bands, thresholded bands and per-band threshold ratios."""
        # Match the ceil(H/2), ceil(W/2) shape produced by the padded stride-2 base convolution.
        pad_h, pad_w = x.shape[-2] % 2, x.shape[-1] % 2
        detail_input = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate") if pad_h or pad_w else x
        haar_weight = self.haar_weight.to(device=x.device, dtype=x.dtype)
        bands = F.conv2d(detail_input, haar_weight, stride=2, groups=self.haar_groups)
        bands = bands.reshape(x.shape[0], self.c1, 3, bands.shape[-2], bands.shape[-1])

        energy = bands.abs().mean(dim=(-2, -1), keepdim=True)
        ratio = 0.5 * self.theta.sigmoid().to(dtype=bands.dtype).view(1, 1, 3, 1, 1)
        cleaned = bands.sign() * F.relu(bands.abs() - ratio * energy)
        return bands, cleaned, ratio

    def _forward_components(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute both output branches and retain wavelet tensors for diagnostics."""
        self._validate_input(x)
        base = self.base(x)
        bands, cleaned, ratio = self._detail_components(x)
        detail = self.detail_proj(cleaned.permute(0, 2, 1, 3, 4).flatten(1, 2))

        if detail.shape != base.shape:
            raise RuntimeError(
                f"NWDCDown branch shape mismatch: base={tuple(base.shape)}, detail={tuple(detail.shape)}."
            )
        return base, detail, bands, cleaned, ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base, detail, _, _, _ = self._forward_components(x)
        return base + self.gamma.to(dtype=detail.dtype) * detail

    @torch.no_grad()
    def diagnostic_stats(self, x: torch.Tensor) -> dict[str, float | list[float]]:
        """Return branch and threshold statistics without building an autograd graph."""
        base, detail, bands, cleaned, ratio = self._forward_components(x)
        base_rms = base.float().square().mean().sqrt()
        detail_rms = detail.float().square().mean().sqrt()
        eps = torch.finfo(torch.float32).eps
        contribution_ratio = self.gamma.detach().float().abs() * detail_rms / base_rms.clamp_min(eps)
        reduce_dims = (0, 1, 3, 4)

        return {
            "gamma": float(self.gamma.detach().float().cpu()),
            "base_rms": float(base_rms.cpu()),
            "detail_rms": float(detail_rms.cpu()),
            "detail_to_base_ratio": float(contribution_ratio.cpu()),
            "threshold_ratio": ratio.float().mean(dim=reduce_dims).cpu().tolist(),
            "band_abs_before": bands.float().abs().mean(dim=reduce_dims).cpu().tolist(),
            "band_abs_after": cleaned.float().abs().mean(dim=reduce_dims).cpu().tolist(),
            "band_nonzero_ratio": cleaned.ne(0).float().mean(dim=reduce_dims).cpu().tolist(),
        }
