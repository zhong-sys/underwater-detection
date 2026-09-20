# ultralytics/nn/modules/dca_conv_v2.py
"""DCAConv_v2: DualConv + SE channel attention + multi-scale dilated depthwise branch.

This version keeps the effective DCAv2 components used for underwater feature
enhancement while removing the spatial-attention branch to avoid redundant
spatial gating:
    - keep DualConv x2
    - keep SE channel attention
    - keep multi-scale dilated depthwise convolution branch
    - keep residual connection
    - remove SpatialAttention_Simple, sa_proj and beta
"""

import torch
import torch.nn as nn


class ChannelAttention_SE(nn.Module):
    """Squeeze-and-Excitation style channel attention with reduction ratio."""

    def __init__(self, channel, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // ratio),
            nn.ReLU(inplace=True),
            nn.Linear(channel // ratio, channel),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class DualConv(nn.Module):
    """Dual-branch convolution: grouped 3x3 + pointwise 1x1, summed."""

    def __init__(self, in_channels, out_channels, stride=1, g=4):
        super().__init__()
        self.gc = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, groups=g, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )
        self.pwc = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.gc(x) + self.pwc(x)


class DCAConv_v2(nn.Module):
    """Backbone feature enhancement with channel attention and dilated context.

    Architecture:
        output = x + original(x) + gamma * ms_branch(x)

    The multi-scale branch uses depthwise dilated convolutions at dilation
    rates 2 and 3, then fuses them with a 1x1 projection. gamma is initialized
    to 0 so training starts from the residual DualConv+SE path.
    """

    def __init__(self, c, g=4, dilation_rates=(2, 3), se_ratio=16):
        super().__init__()

        self.original = nn.Sequential(
            DualConv(c, c, 1, g),
            DualConv(c, c, 1, g),
            ChannelAttention_SE(c, se_ratio),
        )

        self.dilated_convs = nn.ModuleList(
            [
                nn.Conv2d(c, c, 3, padding=r, dilation=r, groups=c, bias=False)
                for r in dilation_rates
            ]
        )
        self.ms_fuse = nn.Sequential(
            nn.Conv2d(c * len(dilation_rates), c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
        )

        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        original_out = self.original(x)

        ms_features = [conv(x) for conv in self.dilated_convs]
        ms_out = self.ms_fuse(torch.cat(ms_features, dim=1))

        return x + original_out + self.gamma * ms_out
