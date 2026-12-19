import torch
import torch.nn as nn
import torch.nn.functional as F


class SGRGCF(nn.Module):
    """
    SG-RGCF: Semantic-Guided Reliability Cross-scale Fusion.

    Lightweight top-down fusion module. It keeps the original concat contract:
    input [high, low], output channels = c_high + c_low.

    Design:
        high feature provides semantic foreground guidance;
        low feature provides local detail cues;
        only semantic-supported details are enhanced,
        while low-level details without semantic support are suppressed.

    Initial state:
        gamma_enhance = 0, gamma_suppress = 0,
        therefore scale_low = 1 and the module is equivalent to Concat.
    """

    def __init__(
        self,
        c_high: int,
        c_low: int,
        c_mid: int = 32,
        max_scale: float = 0.20,
    ):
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

        # Semantic foreground guidance from high-level feature
        self.semantic_gate = nn.Conv2d(c_mid, 1, kernel_size=3, padding=1, bias=True)

        # Background texture/noise estimation from low detail and high-low disagreement
        self.noise_gate = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=True)

        # Zero-initialized residual control.
        # Initial state: scale_low = 1.0, equivalent to original Concat.
        self.gamma_enhance = nn.Parameter(torch.zeros(1))
        self.gamma_suppress = nn.Parameter(torch.zeros(1))

        # Limit adjustment range to avoid over-enhancing low-level background textures.
        self.max_scale = float(max_scale)

        # Stable initialization.
        nn.init.zeros_(self.semantic_gate.weight)
        nn.init.constant_(self.semantic_gate.bias, 1.0)
        nn.init.zeros_(self.noise_gate.weight)
        nn.init.constant_(self.noise_gate.bias, -2.0)

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        high, low = x

        if high.shape[-2:] != low.shape[-2:]:
            high = F.interpolate(high, size=low.shape[-2:], mode="nearest")

        high_cue = self.high_cue(high)
        low_cue = self.low_cue(low)

        # Low-level local detail cue
        low_smooth = F.avg_pool2d(low_cue, kernel_size=3, stride=1, padding=1)
        low_detail = torch.mean(torch.abs(low_cue - low_smooth), dim=1, keepdim=True)

        # Cross-scale disagreement cue
        disagreement = torch.mean(torch.abs(high_cue - low_cue), dim=1, keepdim=True)

        # Semantic foreground gate from high-level feature
        semantic_gate = torch.sigmoid(self.semantic_gate(high_cue))

        # Potential background texture/noise score
        noise_score = torch.sigmoid(self.noise_gate(torch.cat([low_detail, disagreement], dim=1)))

        # Semantic-supported detail enhancement
        enhance = semantic_gate * torch.tanh(low_detail)

        # Details without semantic support are treated as possible background texture
        suppress = noise_score * (1.0 - semantic_gate)

        # Bounded residual modulation:
        # max_scale=0.20 means scale_low is approximately within [0.8, 1.2].
        delta = torch.tanh(self.gamma_enhance * enhance - self.gamma_suppress * suppress)
        scale_low = 1.0 + self.max_scale * delta

        return torch.cat([high, low * scale_low], dim=1)