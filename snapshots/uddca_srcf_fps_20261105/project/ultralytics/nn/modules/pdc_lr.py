# Ultralytics AGPL-3.0 License
"""Low-resolution pixel-affine input correction, as specified for this experiment."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.torch_utils import initialize_weights


class PixelDegradationCorrection(nn.Module):
    """Predict bounded RGB gain/bias maps at 64x64 and correct the original-resolution image.

    Input: RGB floating tensor [B,3,H,W] in [0,1]. Output deliberately has no clamp:
    the affine experiment allows values outside [0,1]. No auxiliary loss or gating.
    """

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.SiLU(),
            nn.Conv2d(16, 16, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.SiLU(),
        )
        self.gain_head = nn.Conv2d(16, 3, 1)
        self.bias_head = nn.Conv2d(16, 3, 1)
        initialize_weights(self)  # Native Conv initialization; project BN eps/momentum and activation settings.
        for head in (self.gain_head, self.bias_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, x):
        small = F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
        feat = self.encoder(small)
        delta_gain_low = 0.3 * torch.tanh(self.gain_head(feat))
        bias_low = 0.1 * torch.tanh(self.bias_head(feat))
        delta_gain = F.interpolate(delta_gain_low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        bias = F.interpolate(bias_low, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return x * (1 + delta_gain) + bias
