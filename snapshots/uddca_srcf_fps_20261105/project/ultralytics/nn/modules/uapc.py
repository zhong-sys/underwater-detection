# Ultralytics AGPL-3.0 License
"""UAPC: user-specified IA-YOLO-inspired global photometric adaptation."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class UAPC(nn.Module):
    """User-specified RGB global photometric adaptation; no UnitModule dependencies."""

    def __init__(self, color=True, gamma=True, contrast=True):
        super().__init__()
        self.color_enabled = bool(color)
        self.gamma_enabled = bool(gamma)
        self.contrast_enabled = bool(contrast)
        self.predictor = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1, bias=True), nn.LeakyReLU(0.1),
            nn.Conv2d(8, 16, 3, stride=2, padding=1, bias=True), nn.LeakyReLU(0.1),
            nn.Conv2d(16, 24, 3, stride=2, padding=1, bias=True), nn.LeakyReLU(0.1),
            nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=True), nn.LeakyReLU(0.1),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 32), nn.LeakyReLU(0.1),
            nn.Linear(32, 5),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)
        self.register_buffer("parameter_sum", torch.zeros(5), persistent=False)
        self.register_buffer("image_count", torch.zeros(()), persistent=False)

    def parameters_for_image(self, image):
        small = F.interpolate(image, size=(128, 128), mode="bilinear", align_corners=False)
        z = self.predictor(small.to(dtype=self.predictor[0].weight.dtype)).float()
        a = 0.3 * torch.tanh(z[:, :3])
        a = a - a.mean(dim=1, keepdim=True)
        gain = a.exp() if self.color_enabled else torch.ones_like(a)
        gamma = (math.log(2) * torch.tanh(z[:, 3:4])).exp() if self.gamma_enabled else torch.ones_like(z[:, 3:4])
        alpha = torch.tanh(z[:, 4:5]) if self.contrast_enabled else torch.zeros_like(z[:, 4:5])
        return gain, gamma, alpha

    @staticmethod
    def correct(image, gain, gamma, alpha, color=True):
        gain = gain[:, :, None, None]
        gamma = gamma[:, :, None, None]
        alpha = alpha[:, :, None, None]
        # Disabling color bypasses both its gain multiplication and its dedicated clamp.
        x = (image * gain).clamp(0, 1) if color else image
        x_gamma = x.clamp_min(1e-6).pow(gamma)
        x_gamma = torch.where(x == 0, torch.zeros_like(x_gamma), x_gamma)
        y = 0.27 * x_gamma[:, 0:1] + 0.67 * x_gamma[:, 1:2] + 0.06 * x_gamma[:, 2:3]
        y_en = 0.5 * (1 - torch.cos(math.pi * y))
        enhanced_contrast = x_gamma * y_en / y.clamp_min(1e-6)
        return (x_gamma + alpha * (enhanced_contrast - x_gamma)).clamp(0, 1)

    def forward(self, image):
        # FP32 photometric equations also protect the 1e-6 denominators under AMP/FP16 eval.
        with torch.autocast(device_type=image.device.type, enabled=False):
            gain, gamma, alpha = self.parameters_for_image(image.float())
            result = self.correct(image.float(), gain, gamma, alpha, color=self.color_enabled)
            if self.training:
                values = torch.cat((gain, gamma, alpha), dim=1)
                self.parameter_sum.add_(values.detach().sum(dim=0).to(self.parameter_sum.dtype))
                self.image_count.add_(image.shape[0])
        return result.to(dtype=image.dtype)

    @torch.no_grad()
    def reset_parameter_stats(self):
        self.parameter_sum.zero_()
        self.image_count.zero_()

    @torch.no_grad()
    def parameter_stats(self):
        values = (self.parameter_sum / self.image_count.clamp_min(1)).float().cpu().tolist()
        return dict(zip(("uapc/g_r", "uapc/g_g", "uapc/g_b", "uapc/gamma", "uapc/alpha"), values))

