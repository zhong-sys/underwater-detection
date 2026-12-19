import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ("UDDCAConvV2", "CSP_UDDCAConvV2")


class DualConvV2(nn.Module):
    """Grouped 3x3 convolution plus pointwise convolution."""

    def __init__(self, c1, c2, stride=1, g=4):
        super().__init__()
        self.gc = nn.Sequential(
            nn.Conv2d(c1, c2, 3, stride, 1, groups=g, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )
        self.pwc = nn.Sequential(
            nn.Conv2d(c1, c2, 1, stride, 0, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.gc(x) + self.pwc(x)


class SmoothedContrastChannelWeight(nn.Module):
    """Generate channel weights from mean and smoothed spatial contrast."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        mean = x.mean(dim=(-2, -1), keepdim=True)

        # Smooth only the statistics path, preserving constant maps at borders.
        smooth = F.avg_pool2d(
            x,
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False,
        )
        contrast = (
            smooth.var(
                dim=(-2, -1),
                keepdim=True,
                unbiased=False,
            )
            .add(1e-5)
            .sqrt()
        )
        return self.mlp(mean + contrast)


class ContrastChannelAttentionV2(nn.Module):
    """Apply channel weights to the unsmoothed feature map."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.weight_gen = SmoothedContrastChannelWeight(
            channels, reduction
        )

    def forward(self, x):
        return x * self.weight_gen(x)


class UnderwaterDegradationGateV2(nn.Module):
    """Generate spatial-channel weights without multiplying input features."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.local_gate = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                3,
                stride=1,
                padding=1,
                groups=channels,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        self.channel_gate = SmoothedContrastChannelWeight(
            channels, reduction
        )

    def forward(self, x):
        return self.local_gate(x) * self.channel_gate(x)


class UDDCAConvV2(nn.Module):
    """DualConv enhancement with smoothed-contrast residual modulation."""

    def __init__(self, c, g=4, reduction=16):
        super().__init__()
        self.enhance = nn.Sequential(
            DualConvV2(c, c, g=g),
            DualConvV2(c, c, g=g),
            ContrastChannelAttentionV2(c, reduction),
        )
        self.gate = UnderwaterDegradationGateV2(c, reduction)
        self.gamma = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        feat = self.enhance(x)
        weight = 0.5 + self.gate(feat)
        return x + self.gamma * weight * feat


class CSP_UDDCAConvV2(nn.Module):
    """CSP wrapper with an explicit group-count argument."""

    def __init__(self, c1, c2, n=1, g=4, e=0.5):
        super().__init__()
        self.c = int(c2 * e)

        self.cv1 = nn.Sequential(
            nn.Conv2d(c1, 2 * self.c, 1, bias=False),
            nn.BatchNorm2d(2 * self.c),
            nn.SiLU(),
        )
        self.m = nn.ModuleList(
            UDDCAConvV2(self.c, g=g) for _ in range(n)
        )
        self.cv2 = nn.Sequential(
            nn.Conv2d((2 + n) * self.c, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, dim=1))
        for block in self.m:
            y.append(block(y[-1]))
        return self.cv2(torch.cat(y, dim=1))