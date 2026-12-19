"""Fixed Haar frequency split downsampling."""

import torch
import torch.nn as nn

__all__ = ("FSD",)


class FSD(nn.Module):
    """Downsample with fixed Haar low-frequency and signed detail branches."""

    def __init__(self, c1, c2):
        super().__init__()
        c_low = c2 // 2
        c_detail = c2 - c_low

        self.low = nn.Sequential(
            nn.Conv2d(c1, c_low, 1, bias=False),
            nn.BatchNorm2d(c_low),
            nn.SiLU(),
        )
        self.detail = nn.Sequential(
            nn.Conv2d(3 * c1, c_detail, 1, bias=False),
            nn.BatchNorm2d(c_detail),
            nn.SiLU(),
            nn.Conv2d(c_detail, c_detail, 3, 1, 1, groups=c_detail, bias=False),
            nn.BatchNorm2d(c_detail),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(c2, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )

    def forward(self, x):
        if x.shape[-2] % 2 or x.shape[-1] % 2:
            raise ValueError(f"FSD requires even spatial dimensions, got {tuple(x.shape[-2:])}.")

        a = x[:, :, 0::2, 0::2]
        b = x[:, :, 0::2, 1::2]
        c = x[:, :, 1::2, 0::2]
        d = x[:, :, 1::2, 1::2]

        ll = (a + b + c + d) * 0.5
        lh = (-a - b + c + d) * 0.5
        hl = (-a + b - c + d) * 0.5
        hh = (a - b - c + d) * 0.5

        low = self.low(ll)
        detail = self.detail(torch.cat((lh, hl, hh), dim=1))
        return self.fuse(torch.cat((low, detail), dim=1))
