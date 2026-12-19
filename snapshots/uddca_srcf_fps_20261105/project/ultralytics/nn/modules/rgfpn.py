import torch
import torch.nn as nn
import torch.nn.functional as F


class RGFPNFuse(nn.Module):
    """
    RGFPNFuseV2: Identity-safe Reliability-Guided Feature Pyramid Fusion.

    改进点：
    1. 初始严格等价于原始 Concat；
    2. high / low 不再用 softmax 强制竞争，而是独立学习可靠性；
    3. low 特征不再默认被压制，避免损伤小目标细节；
    4. 使用残差式 scale，训练更稳定。
    """

    def __init__(self, c_high: int, c_low: int, c_mid: int = 32, max_scale: float = 0.25):
        super().__init__()

        c_mid = min(c_mid, c_high, c_low)
        c_mid = max(c_mid, 16)

        self.high_cue = nn.Sequential(
            nn.Conv2d(c_high, c_mid, 1, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.low_cue = nn.Sequential(
            nn.Conv2d(c_low, c_mid, 1, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # 生成 high / low 的独立可靠性残差，不使用 softmax 竞争
        self.reliability_gen = nn.Sequential(
            nn.Conv2d(4, c_mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 2, kernel_size=1, bias=True),
        )

        # 可学习调节幅度，零初始化，保证初始完全等价 Concat
        self.gamma = nn.Parameter(torch.zeros(1))

        # 限制最大扰动幅度，防止训练早期破坏原始特征
        self.max_scale = max_scale

        # 最后一层零初始化，使初始输出 delta = 0
        nn.init.zeros_(self.reliability_gen[-1].weight)
        nn.init.zeros_(self.reliability_gen[-1].bias)

    def forward(self, x):
        high, low = x

        if high.shape[-2:] != low.shape[-2:]:
            high = F.interpolate(high, size=low.shape[-2:], mode="nearest")

        high_cue = self.high_cue(high)
        low_cue = self.low_cue(low)

        high_mean = torch.mean(high_cue, dim=1, keepdim=True)
        low_mean = torch.mean(low_cue, dim=1, keepdim=True)

        low_smooth = F.avg_pool2d(low_cue, kernel_size=3, stride=1, padding=1)
        low_detail = torch.mean(torch.abs(low_cue - low_smooth), dim=1, keepdim=True)

        disagreement = torch.mean(torch.abs(high_cue - low_cue), dim=1, keepdim=True)

        cues = torch.cat([high_mean, low_mean, low_detail, disagreement], dim=1)

        # delta 范围约束在 [-1, 1]
        delta = torch.tanh(self.reliability_gen(cues))
        delta_high = delta[:, 0:1]
        delta_low = delta[:, 1:2]

        # gamma 初始为 0，所以 scale_high = scale_low = 1
        amp = torch.tanh(self.gamma) * self.max_scale

        scale_high = 1.0 + amp * delta_high
        scale_low = 1.0 + amp * delta_low

        return torch.cat([high * scale_high, low * scale_low], dim=1)