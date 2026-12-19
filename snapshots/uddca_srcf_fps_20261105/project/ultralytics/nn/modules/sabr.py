"""Scale-adaptive box regression refinement module."""

import torch
import torch.nn as nn

__all__ = ("SABR",)


class SABR(nn.Module):
    """Identity-initialized spatial refinement for a regression feature map."""

    def __init__(self, c, kernel_size=3, dilation=2):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.dw = nn.Conv2d(
            c,
            c,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            dilation=dilation,
            groups=c,
            bias=False,
        )
        self.norm = nn.BatchNorm2d(c, eps=1e-5, momentum=0.03)
        self.act = nn.SiLU()
        self.pw = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=False)
        self.gate = nn.Conv2d(c, 1, kernel_size=1, stride=1, padding=0, bias=True)

        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, x):
        """Apply a bounded, spatially varying residual without in-place updates."""
        gate = torch.sigmoid(self.gate(x))
        return x + gate * self.pw(self.act(self.norm(self.dw(x))))
