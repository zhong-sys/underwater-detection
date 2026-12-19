"""Frequency-constrained weak fusion modules."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ("FixedLowPass", "FCWF")


class FixedLowPass(nn.Module):
    """Apply a fixed 3x3 binomial low-pass filter independently to each channel."""

    def __init__(self, channels: int):
        super().__init__()
        if channels < 1:
            raise ValueError(f"FixedLowPass requires channels >= 1, got {channels}.")
        self.channels = int(channels)
        kernel = torch.tensor(
            [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=torch.float32
        ).div_(16.0)
        self.register_buffer("kernel", kernel.view(1, 1, 3, 3).repeat(self.channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Filter ``x`` without introducing learnable parameters."""
        if x.ndim != 4:
            raise RuntimeError(f"FixedLowPass expects a 4D tensor, got shape={tuple(x.shape)}.")
        if x.shape[1] != self.channels:
            raise RuntimeError(f"FixedLowPass expects {self.channels} channels, got {x.shape[1]}.")
        if x.shape[-2] < 2 or x.shape[-1] < 2:
            raise RuntimeError("FixedLowPass reflection padding requires both spatial dimensions >= 2.")
        kernel = self.kernel.to(device=x.device, dtype=x.dtype)
        x_pad = F.pad(x, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(x_pad, kernel, stride=1, padding=0, groups=self.channels)


class FCWF(nn.Module):
    """Fuse aligned P5/P4 features through bounded low-frequency interpolation only."""

    alpha_max = 0.5

    def __init__(self, c_high: int, c_low: int):
        super().__init__()
        if c_high < 1 or c_low < 1:
            raise ValueError(f"FCWF requires positive input channels, got c_high={c_high}, c_low={c_low}.")

        self.c_high = int(c_high)
        self.c_low = int(c_low)
        self.out_channels = self.c_high + self.c_low
        self.high_low_proj = nn.Conv2d(self.c_high, self.c_low, 1, 1, 0, bias=False)
        self.high_low_pass = FixedLowPass(self.c_high)
        self.low_low_pass = FixedLowPass(self.c_low)
        self.alpha_logit = nn.Parameter(torch.tensor(-3.17805383, dtype=torch.float32))

        # Diagnostics are opt-in to avoid reductions and device synchronization during training.
        self.diagnostics_enabled = False
        self.last_diagnostics: dict[str, torch.Tensor | tuple[int, ...]] = {}

    @property
    def alpha(self) -> torch.Tensor:
        """Return the bounded global low-frequency fusion coefficient."""
        return self.alpha_max * torch.sigmoid(self.alpha_logit)

    def set_diagnostics(self, enabled: bool = True) -> None:
        """Enable lightweight detached statistics readable from a forward hook."""
        self.diagnostics_enabled = bool(enabled)
        if not self.diagnostics_enabled:
            self.last_diagnostics = {}

    @staticmethod
    def _mean_std(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = x.detach().float()
        return x.mean(), x.std(unbiased=False)

    def _record_diagnostics(
        self,
        xh: torch.Tensor,
        xl: torch.Tensor,
        lh: torch.Tensor,
        ll: torch.Tensor,
        lh_proj: torch.Tensor,
        correction: torch.Tensor,
        low_corrected: torch.Tensor,
    ) -> None:
        stats: dict[str, torch.Tensor | tuple[int, ...]] = {
            "alpha": self.alpha.detach().float(),
            "xh_shape": tuple(xh.shape),
            "xl_shape": tuple(xl.shape),
            "lh_shape": tuple(lh.shape),
            "ll_shape": tuple(ll.shape),
            "lh_proj_shape": tuple(lh_proj.shape),
            "correction_shape": tuple(correction.shape),
            "low_corrected_shape": tuple(low_corrected.shape),
        }
        for name, value in (
            ("xh", xh),
            ("xl", xl),
            ("lh", lh),
            ("ll", ll),
            ("lh_proj", lh_proj),
            ("correction", correction),
            ("low_corrected", low_corrected),
        ):
            stats[f"{name}_mean"], stats[f"{name}_std"] = self._mean_std(value)
        denominator = xl.detach().float().abs().mean().clamp_min(1e-9)
        scaled_correction = self.alpha.detach().float() * correction.detach().float()
        stats["semantic_correction_ratio"] = scaled_correction.abs().mean() / denominator
        self.last_diagnostics = stats

    def forward(self, x: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Preserve high-level features and apply weak low-frequency correction to P4."""
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise RuntimeError(f"FCWF expects [high, low], got {type(x).__name__} with length {len(x) if isinstance(x, (list, tuple)) else 'N/A'}.")
        high, low = x
        if high.ndim != 4 or low.ndim != 4:
            raise RuntimeError(f"FCWF expects two 4D tensors, got high={tuple(high.shape)}, low={tuple(low.shape)}.")
        if high.shape[-2:] != low.shape[-2:]:
            raise RuntimeError(
                "FCWF requires spatially aligned inputs, "
                f"but received high={tuple(high.shape[-2:])} and low={tuple(low.shape[-2:])}."
            )
        if high.shape[1] != self.c_high or low.shape[1] != self.c_low:
            raise RuntimeError(
                f"FCWF channel mismatch: expected high/low={self.c_high}/{self.c_low}, "
                f"got {high.shape[1]}/{low.shape[1]}."
            )

        xh = high
        xl = low
        lh = self.high_low_pass(xh)
        ll = self.low_low_pass(xl)
        lh_proj = self.high_low_proj(lh)
        correction = lh_proj - ll
        low_corrected = xl + self.alpha.to(dtype=xl.dtype) * correction

        if self.diagnostics_enabled:
            self._record_diagnostics(xh, xl, lh, ll, lh_proj, correction, low_corrected)

        # Preserve the original fusion width and keep the high branch untouched.
        return torch.cat((high, low_corrected), dim=1)
