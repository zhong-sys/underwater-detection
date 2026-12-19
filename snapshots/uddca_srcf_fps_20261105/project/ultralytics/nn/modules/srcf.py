"""Cross-scale consistency-guided residual fusion modules."""

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = ("SRCF", "SCCF")


class SRCF(nn.Module):
    """Modulate an aligned lateral feature using bounded cross-scale consistency before concatenation."""

    def __init__(self, c_high, c_low, spatial_mean=False):
        super().__init__()

        self.c_high = c_high
        self.c_low = c_low
        # Keep the legacy argument for YAML/checkpoint compatibility. SRCF uses
        # the original spatially varying cosine weight in all active models.
        self.embed_channels = max(min(c_high, c_low) // 4, 16)
        self.out_channels = c_high + c_low

        self.high_proj = nn.Sequential(
            nn.Conv2d(c_high, self.embed_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.embed_channels),
            nn.SiLU(),
        )
        self.low_proj = nn.Sequential(
            nn.Conv2d(c_low, self.embed_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(self.embed_channels),
            nn.SiLU(),
        )
        self.alpha_logit = nn.Parameter(torch.tensor(-1.38629436))

    def forward(self, x):
        high, low = x
        if high.shape[-2:] != low.shape[-2:]:
            raise RuntimeError(
                "SRCF requires spatially aligned inputs, "
                f"but received high={tuple(high.shape[-2:])} and low={tuple(low.shape[-2:])}."
            )

        qh = F.normalize(self.high_proj(high), p=2, dim=1, eps=1e-6)
        ql = F.normalize(self.low_proj(low), p=2, dim=1, eps=1e-6)
        cosine = (qh * ql).sum(dim=1, keepdim=True)
        agreement = (cosine + 1.0) * 0.5

        alpha = 0.5 * torch.sigmoid(self.alpha_logit)
        weight = 1.0 + alpha * cosine
        low_mod = low * weight
        return torch.cat((high, low_mod), dim=1)
class SCCF(nn.Module):
    """Smooth Component Consistency Fusion."""

    def __init__(self, c_high, c_low):
        super().__init__()

        self.c_high = c_high
        self.c_low = c_low
        self.embed_channels = max(min(c_high, c_low) // 4, 16)
        self.out_channels = c_high + c_low

        self.high_proj = nn.Sequential(
            nn.Conv2d(
                c_high,
                self.embed_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.BatchNorm2d(self.embed_channels),
            nn.SiLU(),
        )

        self.low_proj = nn.Sequential(
            nn.Conv2d(
                c_low,
                self.embed_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.BatchNorm2d(self.embed_channels),
            nn.SiLU(),
        )

        # 与原 SRCF 保持相同的初始调制量：
        # alpha = 0.5 * sigmoid(-1.386) ≈ 0.1
        self.alpha_logit = nn.Parameter(
            torch.tensor(-1.38629436)
        )

        # 固定局部平滑，不引入额外可学习滤波器
        self.lowpass = nn.AvgPool2d(
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=False,
        )

    def forward(self, x):
        high, low = x

        # 两路只取平滑分量计算跨尺度一致性
        high_s = self.lowpass(high)
        low_s = self.lowpass(low)

        q_high = F.normalize(
            self.high_proj(high_s),
            p=2,
            dim=1,
            eps=1e-6,
        )

        q_low = F.normalize(
            self.low_proj(low_s),
            p=2,
            dim=1,
            eps=1e-6,
        )

        cosine = (q_high * q_low).sum(
            dim=1,
            keepdim=True,
        )

        alpha = 0.5 * torch.sigmoid(
            self.alpha_logit
        )

        # 只调制 low 的平滑分量。
        # 写成 low + correction，避免 low-low_s 在 AMP 下产生精度损失。
        low_out = low + alpha * cosine * low_s

        # 输出通道数与原 SRCF 完全一致
        return torch.cat((high, low_out), dim=1)
