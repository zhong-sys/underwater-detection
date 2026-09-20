"""Standard three-level Adaptive Spatial Feature Fusion for YOLO11."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv
from .head import Detect

__all__ = ("ASFF", "ASFFHead")


class ASFF(nn.Module):
    """ASFF-V5 fusion at one target scale.

    The public YOLO11 ASFF implementations use ``level=0/1/2`` for P5/P4/P3
    respectively. Inputs to this project remain in the Detect order
    ``[P3, P4, P5]``; the level-specific rescaling below follows the standard
    ASFF recipe without changing the prediction branches.
    """

    def __init__(self, level: int, ch: tuple[int, int, int], multiplier: float = 1.0, rfb: bool = False):
        super().__init__()
        if len(ch) != 3:
            raise ValueError(f"ASFF expects three input feature channels [P3, P4, P5], got {ch}.")
        if not 0 <= level <= 2:
            raise ValueError(f"ASFF level must be 0, 1, or 2, got {level}.")
        if multiplier != 1.0:
            raise ValueError("This YOLO11 ASFFHead keeps the standard multiplier=1 configuration.")

        self.level = level
        self.rfb = bool(rfb)
        self.multiplier = float(multiplier)
        self.input_channels = tuple(int(c) for c in ch)
        self.dim = [self.input_channels[2], self.input_channels[1], self.input_channels[0]]  # P5, P4, P3
        self.inter_dim = self.dim[level]
        compress_c = 8 if self.rfb else 16
        self.compress_c = compress_c

        if level == 0:  # P5 target: P4 -> /2, P3 -> max-pool /2 then conv /2
            self.stride_level_1 = Conv(self.input_channels[1], self.inter_dim, 3, 2)
            self.stride_level_2 = Conv(self.input_channels[0], self.inter_dim, 3, 2)
            self.expand = Conv(self.inter_dim, self.input_channels[2], 3, 1)
        elif level == 1:  # P4 target: P5 -> x2, P3 -> /2
            self.compress_level_0 = Conv(self.input_channels[2], self.inter_dim, 1, 1)
            self.stride_level_2 = Conv(self.input_channels[0], self.inter_dim, 3, 2)
            self.expand = Conv(self.inter_dim, self.input_channels[1], 3, 1)
        else:  # P3 target: P5 -> x4, P4 -> x2
            self.compress_level_0 = Conv(self.input_channels[2], self.inter_dim, 1, 1)
            self.compress_level_1 = Conv(self.input_channels[1], self.inter_dim, 1, 1)
            self.expand = Conv(self.inter_dim, self.input_channels[0], 3, 1)

        self.weight_level_0 = Conv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_1 = Conv(self.inter_dim, compress_c, 1, 1)
        self.weight_level_2 = Conv(self.inter_dim, compress_c, 1, 1)
        self.weight_levels = Conv(compress_c * 3, 3, 1, 1)

    def _check_inputs(self, x: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> None:
        if len(x) != 3:
            raise ValueError(f"ASFF expects [P3, P4, P5], got {len(x)} feature maps.")
        p3, p4, p5 = x
        h3, w3 = p3.shape[-2:]
        h4, w4 = p4.shape[-2:]
        h5, w5 = p5.shape[-2:]
        if (h3, w3) != (2 * h4, 2 * w4) or (h4, w4) != (2 * h5, 2 * w5):
            raise RuntimeError(
                "ASFF expects adjacent YOLO feature resolutions P3=2*P4=4*P5, "
                f"got P3={p3.shape[-2:]}, P4={p4.shape[-2:]}, P5={p5.shape[-2:]}."
            )

    def forward(self, x: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        """Fuse P3/P4/P5 features into the resolution of this ASFF level."""
        self._check_inputs(x)
        x_level_0, x_level_1, x_level_2 = x[2], x[1], x[0]  # P5, P4, P3

        if self.level == 0:
            level_0_resized = x_level_0
            level_1_resized = self.stride_level_1(x_level_1)
            level_2_downsampled = F.max_pool2d(x_level_2, kernel_size=3, stride=2, padding=1)
            level_2_resized = self.stride_level_2(level_2_downsampled)
        elif self.level == 1:
            level_0_resized = F.interpolate(
                self.compress_level_0(x_level_0), scale_factor=2, mode="nearest"
            )
            level_1_resized = x_level_1
            level_2_resized = self.stride_level_2(x_level_2)
        else:
            level_0_resized = F.interpolate(
                self.compress_level_0(x_level_0), scale_factor=4, mode="nearest"
            )
            level_1_resized = F.interpolate(
                self.compress_level_1(x_level_1), scale_factor=2, mode="nearest"
            )
            level_2_resized = x_level_2

        target_size = level_0_resized.shape[-2:]
        if level_1_resized.shape[-2:] != target_size or level_2_resized.shape[-2:] != target_size:
            raise RuntimeError(
                f"ASFF level {self.level} rescaling produced inconsistent sizes: "
                f"{level_0_resized.shape[-2:]}, {level_1_resized.shape[-2:]}, {level_2_resized.shape[-2:]}."
            )

        level_0_weight_v = self.weight_level_0(level_0_resized)
        level_1_weight_v = self.weight_level_1(level_1_resized)
        level_2_weight_v = self.weight_level_2(level_2_resized)
        levels_weight = self.weight_levels(torch.cat((level_0_weight_v, level_1_weight_v, level_2_weight_v), dim=1))
        levels_weight = F.softmax(levels_weight, dim=1)

        fused = (
            level_0_resized * levels_weight[:, 0:1]
            + level_1_resized * levels_weight[:, 1:2]
            + level_2_resized * levels_weight[:, 2:3]
        )
        return self.expand(fused)


class ASFFHead(Detect):
    """Current YOLO11 Detect head preceded by standard ASFF-P5/P4/P3 fusion."""

    def __init__(
        self,
        nc: int = 80,
        reg_max: int = 16,
        end2end: bool = False,
        ch: tuple[int, int, int] = (),
        multiplier: float = 1.0,
        rfb: bool = False,
    ):
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        if len(ch) != 3:
            raise ValueError(f"ASFFHead expects three Detect inputs [P3, P4, P5], got {ch}.")
        self.asff = nn.ModuleList(ASFF(level, tuple(ch), multiplier=multiplier, rfb=rfb) for level in range(3))
        self.asff_multiplier = float(multiplier)
        self.asff_rfb = bool(rfb)

    def forward(self, x: list[torch.Tensor]) -> dict[str, torch.Tensor] | torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Fuse all three scales, then execute the unmodified current Detect path."""
        fused = [self.asff[level](x) for level in range(3)]
        # ASFF levels are [P5, P4, P3]; Detect expects [P3, P4, P5].
        return super().forward([fused[2], fused[1], fused[0]])
