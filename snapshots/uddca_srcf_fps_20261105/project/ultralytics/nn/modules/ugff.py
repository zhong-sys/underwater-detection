# ultralytics/nn/modules/ugff.py
"""Unified Gated Feature Fusion (UGFF) module.

A lightweight neck refinement module that fuses three feature sources at each
FPN level using content-aware spatial gates:

    output = neck * g_neck + skip * g_skip + cross * g_cross

- neck:  FPN neck output at this scale (primary path)
- skip:  backbone skip connection at the same resolution
- cross: feature from the adjacent (coarser) FPN level, upsampled

Gates are predicted by a shared spatial-cue network (mean, max, pairwise
differences) and initialised so the module acts as an identity on the neck
feature at the start of training, then gradually learns where to trust the
skip and cross-scale signals.

Based on the RCCF spatial-cue paradigm, extended to three-source gated fusion.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class UGFF(nn.Module):
    """Unified Gated Feature Fusion for a single FPN level.

    Args:
        c_neck:  channels of the neck feature (primary).
        c_skip:  channels of the backbone skip feature.
        c_cross: channels of the cross-scale feature (adjacent FPN level).
    """

    def __init__(self, c_neck: int, c_skip: int, c_cross: int):
        super().__init__()

        # -------- lightweight channel projection --------
        self.proj_skip = (
            nn.Conv2d(c_skip, c_neck, 1, bias=False)
            if c_skip != c_neck
            else nn.Identity()
        )
        self.proj_cross = (
            nn.Conv2d(c_cross, c_neck, 1, bias=False)
            if c_cross != c_neck
            else nn.Identity()
        )

        # -------- shared spatial-cue extractor --------
        # input: 9-channel cue → 8 hidden → 1-channel gate per source
        # (8 stat channels + 1 skip variance to detect feature ambiguity)
        self.cue_conv = nn.Sequential(
            nn.Conv2d(9, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(),
        )
        self.gate_neck  = nn.Conv2d(8, 1, 1, bias=True)
        self.gate_skip  = nn.Conv2d(8, 1, 1, bias=True)
        self.gate_cross = nn.Conv2d(8, 1, 1, bias=True)

        self._init_weights()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_weights(self):
        """Standard init for weights; bias controls identity-mapping at start."""
        for gate in (self.gate_neck, self.gate_skip, self.gate_cross):
            nn.init.kaiming_uniform_(gate.weight, a=math.sqrt(5))

        # bias: keep neck (≈1), suppress skip & cross (≈0) at start
        nn.init.constant_(self.gate_neck.bias,  1.0)   # sigmoid(1.0) ≈ 0.73
        nn.init.constant_(self.gate_skip.bias,  -2.0)   # sigmoid(-2.0) ≈ 0.12
        nn.init.constant_(self.gate_cross.bias, -2.0)

    # ------------------------------------------------------------------
    # Spatial cue
    # ------------------------------------------------------------------

    @staticmethod
    def _spatial_cue(
        neck: torch.Tensor,
        skip: torch.Tensor,
        cross: torch.Tensor,
    ) -> torch.Tensor:
        """Build a 9-channel spatial-cue tensor independent of feature depth.

        Channels 0-5: per-input (mean, max) statistics.
        Channels 6-7: absolute differences between neck and the other two sources.
        Channel 8: skip spatial variance — low variance signals feature ambiguity
                   (both neck and skip are blurry, not agreeing), prompting the
                   gate to borrow from cross-scale despite small diffs.
        """
        n_mean, n_max = neck.mean(1, keepdim=True), neck.amax(1, keepdim=True)
        s_mean, s_max = skip.mean(1, keepdim=True), skip.amax(1, keepdim=True)
        c_mean, c_max = cross.mean(1, keepdim=True), cross.amax(1, keepdim=True)

        diff_ns = (n_mean - s_mean).abs()
        diff_nc = (n_mean - c_mean).abs()

        # skip variance: low when features are locally uniform (ambiguous/blurry)
        skip_var = skip.var(dim=1, keepdim=True)

        return torch.cat(
            [n_mean, n_max, s_mean, s_max, c_mean, c_max, diff_ns, diff_nc, skip_var], dim=1
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor:
        neck, skip, cross = x
        # spatial alignment: upsample cross-scale to match neck if needed
        if cross.shape[-2:] != neck.shape[-2:]:
            cross = F.interpolate(cross, size=neck.shape[-2:], mode="nearest")

        # channel alignment
        skip  = self.proj_skip(skip)
        cross = self.proj_cross(cross)

        # shared cue → per-source spatial gates
        cue  = self._spatial_cue(neck, skip, cross)
        feat = self.cue_conv(cue)

        g_neck  = self.gate_neck(feat).sigmoid()
        g_skip  = self.gate_skip(feat).sigmoid()
        g_cross = self.gate_cross(feat).sigmoid()

        return neck * g_neck + skip * g_skip + cross * g_cross


# ------------------------------------------------------------------
# Parameter count helper
# ------------------------------------------------------------------

def _count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
