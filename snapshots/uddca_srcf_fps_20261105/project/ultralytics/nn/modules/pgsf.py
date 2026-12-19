"""Partial GS Fusion module for lightweight neck feature fusion."""

import torch
import torch.nn as nn

from .conv import Conv


class GSConv(nn.Module):
    """Lightweight spatial-channel interaction using standard and depthwise convolution."""

    def __init__(self, c1: int, c2: int, k: int = 5):
        super().__init__()
        if c1 <= 0 or c2 <= 0:
            raise ValueError(f"GSConv expects positive channels, got c1={c1}, c2={c2}.")
        if c2 % 2 != 0:
            raise ValueError(f"GSConv output channels must be even for channel shuffle, got c2={c2}.")

        hidden = c2 // 2
        self.primary = Conv(c1, hidden, 1, 1)
        self.cheap = Conv(hidden, hidden, k, 1, g=hidden)

    @staticmethod
    def _channel_shuffle(x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if c % 2 != 0:
            raise ValueError(f"GSConv channel shuffle requires an even channel count, got {c}.")
        return x.reshape(b, 2, c // 2, h, w).permute(0, 2, 1, 3, 4).reshape(b, c, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        primary = self.primary(x)
        # GSConv provides low-cost spatial and channel information interaction.
        return self._channel_shuffle(torch.cat((primary, self.cheap(primary)), dim=1))


class PGSF(nn.Module):
    """Partial GS Fusion with an unchanged path for small-object localization details."""

    def __init__(self, c1: int, c2: int, keep_ratio: float = 0.5):
        super().__init__()
        if c1 <= 0 or c2 <= 0:
            raise ValueError(f"PGSF expects positive channels, got c1={c1}, c2={c2}.")
        if keep_ratio != 0.5:
            raise ValueError(f"PGSF currently requires keep_ratio=0.5, got {keep_ratio}.")
        if c2 % 4 != 0:
            raise ValueError(
                f"PGSF output channels must be divisible by 4 for equal split and GSConv shuffle, got c2={c2}."
            )

        branch_channels = c2 // 2
        self.c1 = c1
        self.c2 = c2
        self.branch_channels = branch_channels
        self.project = Conv(c1, c2, 1, 1)
        self.gsconv = GSConv(branch_channels, branch_channels)
        self.fuse = Conv(c2, c2, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"PGSF expects a 4D tensor (B, C, H, W), got shape={tuple(x.shape)}.")
        if x.shape[1] != self.c1:
            raise ValueError(f"PGSF expected {self.c1} input channels, got {x.shape[1]}.")

        projected = self.project(x)
        preserved, transformed = torch.chunk(projected, 2, dim=1)
        # The preserved path retains small-object localization details.
        fused = self.fuse(torch.cat((preserved, self.gsconv(transformed)), dim=1))
        return projected + fused
