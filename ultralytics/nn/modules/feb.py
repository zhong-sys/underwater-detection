"""Frequency-Enhanced Bottleneck (FEB) and C3k2_FEB module.

C3k2_FEB replaces the standard Bottleneck inside YOLO11's C3K2 with
FEBottleneck -- a dual-path block that augments the original spatial
convolution path with a lightweight Haar-DWT frequency-domain branch.

Motivation:
    Underwater images suffer from frequency-domain degradation:
      - Low-frequency colour cast (wavelength-dependent absorption)
      - High-frequency blur (scattering, turbidity)
    Standard 3x3 convs operate purely in the spatial domain and lack
    explicit frequency-awareness.

    FEBottleneck decomposes features via Haar DWT into four orthogonal
    sub-bands (LL, LH, HL, HH), processes them with a shared 1x1 conv,
    reconstructs via IDWT, and adds the result as an alpha-gated residual
    to the standard spatial path.

    At alpha=0 (initial), FEBottleneck = Bottleneck -- no pretrain disruption.

Key properties:
    - DWT/IDWT: fixed orthogonal transform, zero learnable parameters.
    - freq_conv: shared 1x1 Conv across all 4 sub-bands (~c² params).
    - alpha: learnable scalar, init=0 (safe cold start).
    - C3k2_FEB inherits C2f CSP framework -- drop-in YAML replacement.

Reference:
    SF-YOLO (2025) -- spatial-frequency dual-domain fusion replaces C3K2.
    F3M (2025)    -- frequency-domain feature fusion, +3.5% mAP50.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .block import C2f, Bottleneck, Conv
from .wfae import _dwt_haar, _idwt_haar


# ---------------------------------------------------------------------------
# FEBottleneck
# ---------------------------------------------------------------------------

class FEBottleneck(nn.Module):
    """Frequency-Enhanced Bottleneck.

    Standard Bottleneck (3x3→3x3 convs) augmented with a lightweight
    Haar-DWT frequency-domain branch.  The frequency branch decomposes
    the input into 4 wavelet sub-bands, processes each with a shared
    1×1 Conv, and reconstructs via IDWT.  A learnable alpha (init=0)
    gates the frequency residual for safe cold-start training.

    Architecture:
        x ─┬─ Bottleneck(x) ─────────── spatial_out ─┐
           │                                           ├─ + ─→ out
           └─ DWT→[LL,LH,HL,HH]→shared 1×1→IDWT ─ freq_out ─┘
                                  └── α × freq_out

    Args:
        c1: Input channels.
        c2: Output channels (must equal c1 when used inside C3K2).
        shortcut: Whether to add residual connection x + out.
        g: Groups for conv2 in the spatial path.
        k: Kernel sizes (k1, k2) for spatial convs.
        e: Expansion ratio for hidden channels.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        shortcut: bool = True,
        g: int = 1,
        k: tuple[int, int] = (3, 3),
        e: float = 0.5,
    ):
        super().__init__()
        c_ = int(c2 * e)  # hidden channels (default 0.5 → channel bottleneck)

        # --- Spatial path (standard Bottleneck) ---
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

        # --- Frequency path (lightweight DWT enhancement) ---
        # Shared 1×1 conv applied to each of the 4 DWT sub-bands.
        # Operates at full c2 channels (frequency domain needs full bandwidth).
        # At H/2 × W/2 resolution → 4× cheaper than full-res conv.
        self.freq_conv = Conv(c2, c2, 1, 1, act=False)
        self.alpha = nn.Parameter(torch.zeros(1))  # init=0 → identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: [B, C_in, H, W] input tensor.

        Returns:
            [B, C_out, H, W] output tensor.
        """
        # Spatial path
        spatial = self.cv2(self.cv1(x))

        # Frequency path: DWT on *spatial* (not x) so freq_out and spatial
        # are in the same representational space — no destructive interference.
        LL, LH, HL, HH = _dwt_haar(spatial)
        LL_p = self.freq_conv(LL)
        LH_p = self.freq_conv(LH)
        HL_p = self.freq_conv(HL)
        HH_p = self.freq_conv(HH)
        freq = _idwt_haar(LL_p, LH_p, HL_p, HH_p)

        # Gated fusion
        out = spatial + self.alpha * freq

        if self.add:
            out = x + out

        return out


# ---------------------------------------------------------------------------
# C3k2_FEB -- C3K2 with Frequency-Enhanced Bottleneck
# ---------------------------------------------------------------------------

class C3k2_FEB(C2f):
    """C3K2 variant with Frequency-Enhanced Bottleneck.

    Inherits C2f's CSP framework (cv1 split → n blocks → concat → cv2)
    and replaces the internal Bottleneck blocks with FEBottleneck.

    The ``c3k`` and ``attn`` parameters from standard C3k2 are accepted
    for YAML compatibility but **ignored** -- FEBottleneck is always used.

    Args:
        c1: Input channels.
        c2: Output channels.
        n: Number of FEBottleneck blocks.
        c3k: Ignored (accepted for YAML compatibility).
        e: Channel expansion ratio for hidden channels.
        attn: Ignored (accepted for YAML compatibility).
        g: Groups for convolutions.
        shortcut: Whether FEBottleneck uses internal shortcut.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        c3k: bool = False,
        e: float = 0.5,
        attn: bool = False,
        g: int = 1,
        shortcut: bool = True,
    ):
        super().__init__(c1, c2, n, shortcut, g, e)
        # Replace inner blocks with FEBottleneck
        self.m = nn.ModuleList(
            FEBottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )
