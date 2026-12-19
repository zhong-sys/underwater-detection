"""Residual Complementary Cross-scale Fusion module."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Sequence


class RCCF(nn.Module):
    """Fuse high- and low-level features with a shared complementary mask."""

    def __init__(self, c_high: int, c_low: int, max_scale: float = 0.5):
        super().__init__()
        if c_high <= 0 or c_low <= 0:
            raise ValueError(f"RCCF expects positive channels, got c_high={c_high}, c_low={c_low}.")
        if not 0.0 <= max_scale <= 1.0:
            raise ValueError(f"RCCF max_scale must be in [0, 1], got {max_scale}.")

        self.c_high = c_high
        self.c_low = c_low
        self.max_scale = float(max_scale)
        self.mask_net = nn.Sequential(
            nn.Conv2d(5, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(inplace=True),
            nn.Conv2d(8, 1, kernel_size=3, padding=1, bias=True),
        )

        nn.init.zeros_(self.mask_net[-1].weight)
        nn.init.zeros_(self.mask_net[-1].bias)

    def _validate_inputs(self, x: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("RCCF expects exactly two inputs: [high, low].")
        high, low = x
        if high.ndim != 4 or low.ndim != 4:
            raise ValueError(
                f"RCCF expects 4D BCHW inputs, got high={tuple(high.shape)} and low={tuple(low.shape)}."
            )
        if high.shape[1] != self.c_high or low.shape[1] != self.c_low:
            raise ValueError(
                f"RCCF channel mismatch: expected high={self.c_high}, low={self.c_low}; "
                f"got high={high.shape[1]}, low={low.shape[1]}."
            )
        if high.shape[0] != low.shape[0] or high.shape[-2:] != low.shape[-2:]:
            raise ValueError(
                "RCCF requires matching batch and spatial dimensions, "
                f"got high={tuple(high.shape)} and low={tuple(low.shape)}."
            )
        return high, low

    @staticmethod
    def _spatial_cue(high: torch.Tensor, low: torch.Tensor) -> torch.Tensor:
        high_avg = high.mean(dim=1, keepdim=True)
        high_max = high.amax(dim=1, keepdim=True)
        low_avg = low.mean(dim=1, keepdim=True)
        low_max = low.amax(dim=1, keepdim=True)
        difference = (high_avg - low_avg).abs()
        return torch.cat((high_avg, high_max, low_avg, low_max, difference), dim=1)

    def forward(self, x: list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        high, low = self._validate_inputs(x)
        cue = self._spatial_cue(high, low)
        mask = self.mask_net(cue).sigmoid()
        delta = mask - mask.new_tensor(0.5)

        high_out = high * (1.0 - self.max_scale * delta)
        low_out = low * (1.0 + self.max_scale * delta)
        return torch.cat((high_out, low_out), dim=1)


class RCCF_v2(nn.Module):
    """Lightweight complementary fusion driven by embedding disagreement."""

    def __init__(self, c_high: int, c_low: int, embed_ch: int = 8, max_scale: float = 0.25, eps: float = 1e-6):
        super().__init__()
        if c_high <= 0 or c_low <= 0 or embed_ch <= 0:
            raise ValueError(
                f"RCCF_v2 expects positive channels, got c_high={c_high}, c_low={c_low}, embed_ch={embed_ch}."
            )
        if not 0.0 <= max_scale <= 1.0:
            raise ValueError(f"RCCF_v2 max_scale must be in [0, 1], got {max_scale}.")

        self.c_high = c_high
        self.c_low = c_low
        self.eps = float(eps)
        self.max_scale = float(max_scale)
        self.embed_high = nn.Sequential(
            nn.Conv2d(c_high, embed_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_ch),
        )
        self.embed_low = nn.Sequential(
            nn.Conv2d(c_low, embed_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_ch),
        )
        self.mask_net = nn.Sequential(
            nn.Conv2d(4, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(inplace=True),
            nn.Conv2d(8, 1, kernel_size=3, padding=1, bias=True),
        )

        # tanh(0)=0, so scale=0 and the initial module is exactly Concat.
        nn.init.zeros_(self.mask_net[-1].weight)
        nn.init.zeros_(self.mask_net[-1].bias)

    def _validate_inputs(self, x: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("RCCF_v2 expects exactly two inputs: [high, low].")
        high, low = x
        if high.ndim != 4 or low.ndim != 4:
            raise ValueError(
                f"RCCF_v2 expects 4D BCHW inputs, got high={tuple(high.shape)} and low={tuple(low.shape)}."
            )
        if high.shape[1] != self.c_high or low.shape[1] != self.c_low:
            raise ValueError(
                f"RCCF_v2 channel mismatch: expected high={self.c_high}, low={self.c_low}; "
                f"got high={high.shape[1]}, low={low.shape[1]}."
            )
        if high.shape[0] != low.shape[0] or high.shape[-2:] != low.shape[-2:]:
            raise ValueError(
                "RCCF_v2 requires matching batch and spatial dimensions, "
                f"got high={tuple(high.shape)} and low={tuple(low.shape)}."
            )
        return high, low

    def forward(self, x: Sequence[torch.Tensor]) -> torch.Tensor:
        """Return complementary modulated ``cat([high_out, low_out])``."""
        high, low = self._validate_inputs(x)
        e_high = self.embed_high(high)
        e_low = self.embed_low(low)

        n_high = F.normalize(e_high, p=2, dim=1, eps=self.eps)
        n_low = F.normalize(e_low, p=2, dim=1, eps=self.eps)
        agreement = (n_high * n_low).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
        conflict = (1.0 - agreement) * 0.5

        delta = e_high - e_low
        magnitude = torch.tanh(delta.abs().mean(dim=1, keepdim=True))
        high_strength = torch.tanh(e_high.abs().mean(dim=1, keepdim=True))
        low_strength = torch.tanh(e_low.abs().mean(dim=1, keepdim=True))
        cue = torch.cat((conflict, magnitude, high_strength, low_strength), dim=1)

        gate = torch.tanh(self.mask_net(cue))
        scale = self.max_scale * gate
        high_out = high * (1.0 - scale)
        low_out = low * (1.0 + scale)
        return torch.cat((high_out, low_out), dim=1)
