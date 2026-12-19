"""Semantic-guided partial calibration for lightweight top-down feature fusion."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SBCFLite(nn.Module):
    """Preserve high features and calibrate a small low-level channel subset."""

    def __init__(self, c_high: int, c_low: int, partial_ratio: float = 0.25, eta: float = 0.1):
        super().__init__()
        if c_high <= 0 or c_low <= 0:
            raise ValueError(f"SBCFLite channels must be positive, got c_high={c_high}, c_low={c_low}.")
        if not 0.0 < partial_ratio <= 1.0:
            raise ValueError(f"partial_ratio must be in (0, 1], got {partial_ratio}.")
        if eta < 0.0:
            raise ValueError(f"eta must be non-negative, got {eta}.")

        self.c_high = int(c_high)
        self.c_low = int(c_low)
        self.partial_ratio = float(partial_ratio)
        self.eta = float(eta)
        self.c_part = max(1, round(self.c_low * self.partial_ratio))

        self.gate_feat = nn.Sequential(
            nn.Conv2d(self.c_high, self.c_high, 3, padding=1, groups=self.c_high, bias=False),
            nn.BatchNorm2d(self.c_high),
            nn.SiLU(inplace=True),
        )
        self.gate_logits = nn.Conv2d(self.c_high, 1, 1, bias=True)
        nn.init.zeros_(self.gate_logits.weight)
        nn.init.zeros_(self.gate_logits.bias)

        self.detail = nn.Sequential(
            nn.Conv2d(self.c_part, self.c_part, 3, padding=1, groups=self.c_part, bias=False),
            nn.BatchNorm2d(self.c_part),
            nn.SiLU(inplace=True),
        )

    def _validate_and_align(self, x: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]):
        """Validate two BCHW inputs and align a one-pixel high-level size mismatch."""
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("SBCFLite expects [high, low] as exactly two input tensors.")
        high, low = x
        if high.ndim != 4 or low.ndim != 4:
            raise ValueError(
                f"SBCFLite expects BCHW tensors, got high={tuple(high.shape)}, low={tuple(low.shape)}."
            )
        if high.shape[0] != low.shape[0]:
            raise ValueError(f"SBCFLite batch sizes differ: high={high.shape[0]}, low={low.shape[0]}.")
        if high.shape[1] != self.c_high or low.shape[1] != self.c_low:
            raise ValueError(
                f"SBCFLite channel mismatch: expected ({self.c_high}, {self.c_low}), "
                f"got ({high.shape[1]}, {low.shape[1]})."
            )

        high_hw, low_hw = high.shape[-2:], low.shape[-2:]
        if high_hw != low_hw:
            differences = tuple(abs(a - b) for a, b in zip(high_hw, low_hw))
            if any(difference > 1 for difference in differences):
                raise ValueError(
                    f"SBCFLite spatial sizes must match or differ by at most one pixel, "
                    f"got high={high_hw}, low={low_hw}."
                )
            high = F.interpolate(high, size=low_hw, mode="nearest")
        return high, low

    def compute_gate(self, high: torch.Tensor) -> torch.Tensor:
        """Generate the shared spatial calibration gate from high-level semantics only."""
        return torch.tanh(self.gate_logits(self.gate_feat(high)))

    def forward(self, x: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        high, low = self._validate_and_align(x)
        gate = self.compute_gate(high)
        low_a, low_b = low[:, : self.c_part], low[:, self.c_part :]
        low_a_out = low_a + self.eta * gate * self.detail(low_a)
        output = torch.cat((high, low_a_out, low_b), dim=1)
        expected_channels = self.c_high + self.c_low
        if output.shape[1] != expected_channels:
            raise RuntimeError(
                f"SBCFLite output must have {expected_channels} channels, got {output.shape[1]}."
            )
        return output
