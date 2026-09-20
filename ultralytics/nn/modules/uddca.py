import torch
import torch.nn as nn


__all__ = (
    "DualConv",
    "ChannelAttention",
    "DCAConv",
    "CSP_DCAConv",
    "UnderwaterDegradationGate",
    "UDDCAConv",
    "CSP_UDDCAConv",
)


class DualConv(nn.Module):
    """Lightweight dual-branch convolution."""

    def __init__(self, in_channels, out_channels, stride=1, g=4):
        super().__init__()

        self.gc = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, groups=g, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )
        self.pwc = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )

    def forward(self, x):
        return self.gc(x) + self.pwc(x)


class ChannelAttention(nn.Module):
    """SE-style channel attention used in the original DCAConv baseline."""

    def __init__(self, channel, ratio=16):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // ratio),
            nn.ReLU(),
            nn.Linear(channel // ratio, channel),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        weight = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        return x * weight


class DCAConv(nn.Module):
    """Original DCAConv baseline for ablation experiments."""

    def __init__(self, c, g=4):
        super().__init__()

        self.m = nn.Sequential(
            DualConv(c, c, stride=1, g=g),
            DualConv(c, c, stride=1, g=g),
            ChannelAttention(c)
        )

    def forward(self, x):
        return x + self.m(x)


class CSP_DCAConv(nn.Module):
    """CSP wrapper for the original DCAConv baseline."""

    def __init__(self, c1, c2, n=1, g=4, e=0.5):
        super().__init__()

        self.c = int(c2 * e)
        self.cv1 = nn.Sequential(
            nn.Conv2d(c1, 2 * self.c, 1, bias=False),
            nn.BatchNorm2d(2 * self.c),
            nn.SiLU()
        )
        self.cv2 = nn.Sequential(
            nn.Conv2d((2 + n) * self.c, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU()
        )
        self.m = nn.ModuleList(DCAConv(self.c, g=max(4, self.c // 16)) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(block(y[-1]) for block in self.m)
        return self.cv2(torch.cat(y, dim=1))


class UnderwaterDegradationGate(nn.Module):
    """Underwater degradation-aware spatial-channel gate."""

    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden = max(channels // reduction, 8)
        self.local_gate = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.local_gate(x) * self.channel_gate(x)


class UDDCAConv(nn.Module):
    """
    Underwater Degradation-aware Dynamic Channel Aggregation Convolution.

    This module keeps the effective DCAConv backbone:
        DualConv x 2 -> ChannelAttention -> residual

    It introduces an underwater degradation-aware modulation gate.
    The gate is used in a residual-style form instead of pure suppression,
    which helps avoid weakening useful responses of blurred underwater targets.
    """

    def __init__(self, c, g=4, reduction=16):
        super().__init__()

        self.enhance = nn.Sequential(
            DualConv(c, c, stride=1, g=g),
            DualConv(c, c, stride=1, g=g),
            ChannelAttention(c, ratio=reduction),
        )
        self.gate = UnderwaterDegradationGate(c, reduction=reduction)

        # Use a positive initialization instead of zero.
        # This allows the enhancement branch to participate from the beginning.
        self.gamma = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        feat = self.enhance(x)

        # gate is in [0, 1].
        # 0.5 + gate gives a residual-style modulation range of [0.5, 1.5].
        gate = self.gate(feat)
        weight = 0.5 + gate

        return x + self.gamma * weight * feat


class CSP_UDDCAConv(nn.Module):
    """CSP wrapper for UDDCAConv."""

    def __init__(self, c1, c2, n=1, g=4, e=0.5):
        super().__init__()

        self.c = int(c2 * e)
        self.cv1 = nn.Sequential(
            nn.Conv2d(c1, 2 * self.c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(2 * self.c),
            nn.SiLU(),
        )
        self.m = nn.ModuleList(UDDCAConv(self.c, g=max(4, self.c // 16)) for _ in range(n))
        self.cv2 = nn.Sequential(
            nn.Conv2d((2 + n) * self.c, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, dim=1))
        y.extend(block(y[-1]) for block in self.m)
        return self.cv2(torch.cat(y, dim=1))
