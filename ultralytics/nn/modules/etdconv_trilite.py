import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ETDConvTriLite(nn.Module):
    """
    Three-branch lightweight edge-texture degradation-aware convolution.

    ETDConv-TriLite keeps the original shortcut information and applies all
    edge/texture/context enhancement only in a small residual branch.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        ratio: int = 4,
        max_mid: int = 128,
        gamma_max: float = 0.30,
        gamma_init: float = 0.05,
    ):
        super().__init__()

        c_mid = max(16, min(max_mid, max(c2 // ratio, 16)))

        self.shortcut = nn.Identity() if c1 == c2 else nn.Sequential(
            nn.Conv2d(c1, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
        )

        self.reduce = nn.Sequential(
            nn.Conv2d(c1, c_mid, 1, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.base = nn.Sequential(
            nn.Conv2d(c_mid, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
        )
        self.base_scale = nn.Parameter(torch.tensor(0.1))

        self.texture_branch = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, padding=1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.edge_branch = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, padding=1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.context_branch = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, padding=2, dilation=2, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.branch_weight = nn.Conv2d(3, 3, 1, bias=True)

        hidden = max(c_mid // 4, 16)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_mid, hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, bias=True),
            nn.Sigmoid(),
        )

        self.degradation_gate = nn.Sequential(
            nn.Conv2d(2, 1, 3, padding=1, bias=True),
            nn.Sigmoid(),
        )

        self.project = nn.Sequential(
            nn.Conv2d(c_mid, c2, 1, bias=False),
            nn.BatchNorm2d(c2),
        )

        self.gamma_max = float(gamma_max)
        init_ratio = min(max(float(gamma_init) / max(self.gamma_max, 1e-6), 1e-4), 1.0 - 1e-4)
        self.gamma_logit = nn.Parameter(torch.tensor(math.log(init_ratio / (1.0 - init_ratio))))

    def forward(self, x):
        shortcut = self.shortcut(x)
        f = self.reduce(x)

        texture = self.texture_branch(f)

        diff = torch.abs(f - F.avg_pool2d(f, kernel_size=3, stride=1, padding=1))
        edge = self.edge_branch(diff)

        context = self.context_branch(f)

        branch_cues = torch.cat(
            [
                torch.mean(texture, dim=1, keepdim=True),
                torch.mean(edge, dim=1, keepdim=True),
                torch.mean(context, dim=1, keepdim=True),
            ],
            dim=1,
        )
        weights = torch.softmax(self.branch_weight(branch_cues), dim=1)

        fused = (
            texture * weights[:, 0:1]
            + edge * weights[:, 1:2]
            + context * weights[:, 2:3]
        )

        channel_weight = self.channel_gate(fused)
        local_variation = torch.mean(torch.abs(f - F.avg_pool2d(f, kernel_size=3, stride=1, padding=1)), dim=1, keepdim=True)
        response = torch.mean(torch.abs(fused), dim=1, keepdim=True)
        degradation_weight = self.degradation_gate(torch.cat([response, local_variation], dim=1))

        enhance = self.project(fused * channel_weight * degradation_weight)
        base = self.base(f)
        gamma = self.gamma_max * torch.sigmoid(self.gamma_logit)

        return shortcut + self.base_scale * base + gamma * enhance
