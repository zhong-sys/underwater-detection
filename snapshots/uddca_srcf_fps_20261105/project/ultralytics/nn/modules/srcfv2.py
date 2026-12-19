import torch
import torch.nn as nn
import torch.nn.functional as F


class SRCFv2(nn.Module):
    """Cross-scale Directional Consistency Residual Fusion.

    - Computes directional cosine alignment across projection subspaces.
    - Uses smooth, non-negative gain (>= 1.0) to preserve low-level features of faint targets.
    """

    def __init__(self, c_high, c_low, groups=4):
        super().__init__()
        self.c_high = c_high
        self.c_low = c_low
        self.groups = groups

        # 投影通道数对齐分组
        base_embed = max(min(c_high, c_low) // 4, 16)
        self.embed_channels = (base_embed // groups) * groups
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

        # 平滑参数化：初始有效 alpha 为 sigmoid(0.0) = 0.5，处处可微
        self.alpha_logit = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        high, low = x
        if high.shape[-2:] != low.shape[-2:]:
            raise RuntimeError(
                f"SRCF requires spatially aligned inputs, got high={tuple(high.shape[-2:])}, low={tuple(low.shape[-2:])}."
            )

        b, _, h, w = high.shape
        qh = self.high_proj(high)
        ql = self.low_proj(low)

        # 1. 在投影子空间中计算方向余弦 [B, G, C//G, H, W]
        qh = qh.view(b, self.groups, -1, h, w)
        ql = ql.view(b, self.groups, -1, h, w)
        qh = F.normalize(qh, p=2, dim=2, eps=1e-6)
        ql = F.normalize(ql, p=2, dim=2, eps=1e-6)

        # 2. 子空间方向余弦: [B, G, H, W]
        cosine = (qh * ql).sum(dim=2)

        # 3. 单向对齐截断：仅在正向对齐时产生增益
        agreement = cosine.clamp_min(0.0)

        # 4. 平滑单向增益：区间严格位于 (1.0, 1.0 + sigmoid(alpha_logit))
        alpha = torch.sigmoid(self.alpha_logit)
        weight = 1.0 + alpha * agreement

        # 5. 直接映射回浅层通道（无冗余 padding）
        weight = weight.repeat_interleave(self.c_low // self.groups, dim=1)

        low_mod = low * weight
        return torch.cat((high, low_mod), dim=1)