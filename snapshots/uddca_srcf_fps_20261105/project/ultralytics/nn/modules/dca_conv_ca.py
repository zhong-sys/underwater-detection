# ultralytics/nn/modules/dca_conv_ca.py
"""DCAConv_CA: DCAv2 with CoordAttention (CA) replacing SE channel attention.

CA (Coordinate Attention, CVPR 2021) embeds positional information into channel
attention by factorizing 2D global pooling into two 1D pooling operations along
horizontal and vertical directions. This preserves long-range spatial dependencies
that SE discards, improving localization — especially beneficial for underwater
objects with oriented shapes (elongated fish, tall diver, flat echinus).

Architecture:
    output = x + original(x) + gamma * ms_branch(x)
    where original = DualConv → DualConv → CoordAttention
"""

import torch
import torch.nn as nn


class CoordAttention(nn.Module):
    """Coordinate Attention (Hou et al., CVPR 2021).

    Factorizes channel attention into two 1D feature encodings along horizontal
    and vertical spatial directions, embedding positional coordinates into the
    attention map. No channel reduction bottleneck — uses a shared 1x1 conv
    with reduction ratio to balance efficiency and capacity.

    Args:
        channel: Number of input/output channels.
        reduction: Channel reduction ratio for the shared transform.
    """

    def __init__(self, channel: int, reduction: int = 32):
        super().__init__()
        hidden = max(8, channel // reduction)

        # Shared 1×1 transform on concatenated directional features
        self.shared_conv = nn.Conv2d(channel, hidden, 1, bias=False)
        self.bn = nn.BatchNorm2d(hidden)
        self.act = nn.SiLU()

        # Separate 1×1 projections back to input channel dimension
        # bias init to 1.0 → sigmoid(1.0) ≈ 0.73, so a_h * a_w ≈ 0.53 initially,
        # close to SE's single-sigmoid ~0.5, avoiding early attenuation
        self.conv_h = nn.Conv2d(hidden, channel, 1, bias=True)
        self.conv_w = nn.Conv2d(hidden, channel, 1, bias=True)
        nn.init.constant_(self.conv_h.bias, 1.0)
        nn.init.constant_(self.conv_w.bias, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        # 1D avg pooling along each spatial direction (functional, no module instantiation)
        x_h = x.mean(dim=3, keepdim=True)   # (B, C, H, 1) — pool along width
        x_w = x.mean(dim=2, keepdim=True)   # (B, C, 1, W) — pool along height

        # Permute x_w so we can concat along spatial dim H
        x_w_perm = x_w.permute(0, 1, 3, 2)  # (B, C, W, 1)

        # Concat and shared transform: (B, C, H+W, 1)
        concat = torch.cat([x_h, x_w_perm], dim=2)
        shared = self.act(self.bn(self.shared_conv(concat)))  # (B, hidden, H+W, 1)

        # Split back into H and W branches
        h, w = x_h.shape[2], x_w.shape[3]
        s_h, s_w = torch.split(shared, [h, w], dim=2)  # (B,hidden,H,1), (B,hidden,W,1)
        s_w = s_w.permute(0, 1, 3, 2)                  # (B, hidden, 1, W)

        # Direction-specific projections with sigmoid gating
        a_h = self.conv_h(s_h).sigmoid()  # (B, C, H, 1)
        a_w = self.conv_w(s_w).sigmoid()  # (B, C, 1, W)

        return identity * a_h * a_w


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


class DCAConv_CA(nn.Module):
    """DCAv2 variant: CoordAttention replaces SE channel attention.

    Architecture:
        output = x + original(x) + gamma * ms_branch(x)

    - original: DualConv × 2 + CoordAttention (spatial-aware channel attn)
    - ms_branch: depthwise dilated convs (rates 2,3) → 1×1 fuse
    - gamma: learnable scalar, init to 0 for identity-first training

    Args:
        c: Input/output channels.
        g: Groups for DualConv grouped convolution.
        dilation_rates: Dilation rates for the multi-scale depthwise branch.
        ca_reduction: Reduction ratio for CoordAttention shared transform.
    """

    def __init__(self, c, g=4, dilation_rates=(2, 3), ca_reduction=32):
        super().__init__()

        self.original = nn.Sequential(
            DualConv(c, c, 1, g),
            DualConv(c, c, 1, g),
            CoordAttention(c, reduction=ca_reduction),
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
