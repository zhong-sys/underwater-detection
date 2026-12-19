# ultralytics/nn/modules/dcf.py
"""Dynamic Complementary Fusion (DCF) module.

Integrates DySample learnable upsampling with RCCF complementary cross-scale
fusion into a single neck module.  DySample preserves high-frequency spatial
details that nearest-neighbour interpolation destroys; RCCF then fuses the
richer cross-scale features with the backbone skip connection via a learned
complementary mask.

    P4 (40×40) ──→ DySample ──→ P4_up (80×80, sharp)
                                    │
    P3_skip (80×80) ────────────────┼──→ RCCF(high=P4_up, low=P3_skip)
                                    │
                            └───────┴──→ fused (160ch) ──→ C3k2 ──→ P3_out
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Inlined DySample (LP version with dynamic scope)
# ======================================================================

class _DySample(nn.Module):
    """Inlined DySample so dcf.py is fully self-contained."""

    def __init__(self, in_channels: int, scale: int = 2, groups: int = 4):
        super().__init__()
        self.scale = scale
        self.groups = groups
        out_channels = 2 * groups * scale**2
        self.offset = nn.Conv2d(in_channels, out_channels, 1, bias=True)
        self.scope = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        nn.init.normal_(self.offset.weight, mean=0.0, std=0.001)
        nn.init.constant_(self.offset.bias, 0.0)
        nn.init.constant_(self.scope.weight, 0.0)
        self.register_buffer("init_pos", self._init_pos(), persistent=True)

    def _init_pos(self) -> torch.Tensor:
        h = torch.arange((-self.scale + 1) / 2, (self.scale - 1) / 2 + 1) / self.scale
        try:
            grid_y, grid_x = torch.meshgrid(h, h, indexing="ij")
        except TypeError:
            grid_y, grid_x = torch.meshgrid(h, h)
        return torch.stack((grid_x, grid_y)).transpose(1, 2).repeat(1, self.groups, 1).reshape(1, -1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self, "scope"):
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos
        B, _, H, W = offset.shape
        offset = offset.view(B, 2, -1, H, W)
        coords_h = torch.arange(H, dtype=x.dtype, device=x.device) + 0.5
        coords_w = torch.arange(W, dtype=x.dtype, device=x.device) + 0.5
        try:
            grid_y, grid_x = torch.meshgrid(coords_h, coords_w, indexing="ij")
        except TypeError:
            grid_y, grid_x = torch.meshgrid(coords_h, coords_w)
        coords = torch.stack((grid_x, grid_y), dim=0).unsqueeze(0).unsqueeze(2)
        normalizer = torch.tensor([W, H], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)
        coords = 2.0 * (coords + offset) / normalizer - 1.0
        coords = F.pixel_shuffle(coords.view(B, -1, H, W), self.scale)
        coords = coords.view(B, 2, -1, self.scale * H, self.scale * W).permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
        output = F.grid_sample(
            x.reshape(B * self.groups, -1, H, W), coords, mode="bilinear",
            padding_mode="border", align_corners=False,
        )
        return output.view(B, -1, self.scale * H, self.scale * W)


# ======================================================================
# DCF: DySample upsampling + complementary cross-scale fusion
# ======================================================================

class DCF(nn.Module):
    """Dynamic Complementary Fusion — self-contained, zero external deps.

    DySample (learnable upsampling) preserves spatial details destroyed by
    nearest-neighbour; an inlined RCCF-style complementary mask then fuses
    the sharp upsampled feature with the backbone skip.

    Args:
        c_high: channels of the coarser (to-be-upsampled) feature.
        c_low:  channels of the backbone skip (same spatial size).
        scale:  spatial scale factor (2 for P4→P3).
        max_scale: modulation strength [0, 1].
    """

    def __init__(
        self,
        c_high: int,
        c_low: int,
        scale: int = 2,
        max_scale: float = 0.5,
    ):
        super().__init__()
        self.c_high = c_high
        self.c_low = c_low
        self.max_scale = float(max_scale)

        # Inlined DySample
        self.dysample = _DySample(c_high, scale=scale)

        # RCCF spatial-cue mask (inlined)
        self.cue_conv = nn.Sequential(
            nn.Conv2d(5, 8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(inplace=True),
            nn.Conv2d(8, 1, kernel_size=3, padding=1, bias=True),
        )
        nn.init.zeros_(self.cue_conv[-1].weight)
        nn.init.zeros_(self.cue_conv[-1].bias)

    # ------------------------------------------------------------------
    @staticmethod
    def _spatial_cue(high: torch.Tensor, low: torch.Tensor) -> torch.Tensor:
        high_avg = high.mean(dim=1, keepdim=True)
        high_max = high.amax(dim=1, keepdim=True)
        low_avg = low.mean(dim=1, keepdim=True)
        low_max = low.amax(dim=1, keepdim=True)
        difference = (high_avg - low_avg).abs()
        return torch.cat((high_avg, high_max, low_avg, low_max, difference), dim=1)

    # ------------------------------------------------------------------
    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        high, low = x

        # 1. Learnable upsampling (DySample)
        high_up = self.dysample(high)

        # 2. Complementary fusion (RCCF mask)
        cue = self._spatial_cue(high_up, low)
        mask = self.cue_conv(cue).sigmoid()
        delta = mask - mask.new_tensor(0.5)

        high_out = high_up * (1.0 - self.max_scale * delta)
        low_out = low * (1.0 + self.max_scale * delta)
        return torch.cat((high_out, low_out), dim=1)
