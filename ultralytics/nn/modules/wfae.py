"""Wavelet Frequency-Aware Enhancement (WFAE) module.

Motivation:
    DCAv2's channel attention (SE) and dilated convolution branch can suppress
    high-frequency spatial details — edges, textures, fine boundaries — that are
    critical for small underwater objects (starfish, echinus, jellyfish).  These
    details are not recoverable by the standard FPN concat.

    WFAE decomposes the backbone P3 feature via Discrete Haar Wavelet Transform
    into four orthogonal sub-bands:
        LL  — low-freq structure (preserved as-is, carries DCAv2 semantics)
        LH  — horizontal high-freq (vertical edges)
        HL  — vertical high-freq (horizontal edges)
        HH  — diagonal high-freq (corners, texture)

    A shared lightweight channel attention selectively enhances the three HF
    sub-bands, then IDWT reconstructs an HF-augmented feature.  A learnable
    alpha (init=0) gates the enhancement residual, ensuring a safe cold start.

Architecture:
    x → DWT → [LL, LH, HL, HH]
                    │
              LH, HL, HH → shared CA → LH', HL', HH'
                    │
              [LL, LH', HL', HH'] → IDWT → enhanced
                    │
              output = x + alpha * enhanced
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Haar DWT / IDWT (fixed, no learnable parameters)
# ---------------------------------------------------------------------------

def _dwt_haar(x: torch.Tensor):
    """Haar DWT along spatial dims.  Returns (LL, LH, HL, HH), each at H/2 x W/2."""
    B, C, H, W = x.shape
    # Low-pass / high-pass along width
    x_even = x[..., ::2]   # [B,C,H,W/2]
    x_odd  = x[..., 1::2]
    L = (x_even + x_odd) * 0.5
    H_diff = (x_even - x_odd) * 0.5
    # Low-pass / high-pass along height
    LL = (L[..., ::2, :] + L[..., 1::2, :]) * 0.5         # [B,C,H/2,W/2]
    LH = (L[..., ::2, :] - L[..., 1::2, :]) * 0.5
    HL = (H_diff[..., ::2, :] + H_diff[..., 1::2, :]) * 0.5
    HH = (H_diff[..., ::2, :] - H_diff[..., 1::2, :]) * 0.5
    return LL, LH, HL, HH


def _idwt_haar(LL: torch.Tensor, LH: torch.Tensor, HL: torch.Tensor, HH: torch.Tensor):
    """Inverse Haar DWT.  All sub-bands at H/2 x W/2 → H x W."""
    B, C, H_half, W_half = LL.shape
    H, W = H_half * 2, W_half * 2

    # Reconstruct along height
    L_even = LL + LH    # [B,C,H/2,W/2]
    L_odd  = LL - LH
    H_even = HL + HH
    H_odd  = HL - HH

    # Interleave along height
    L = torch.empty(B, C, H, W_half, device=LL.device, dtype=LL.dtype)
    L[:, :, 0::2, :] = L_even
    L[:, :, 1::2, :] = L_odd

    H_diff = torch.empty(B, C, H, W_half, device=LL.device, dtype=LL.dtype)
    H_diff[:, :, 0::2, :] = H_even
    H_diff[:, :, 1::2, :] = H_odd

    # Reconstruct along width: x_even + x_odd, x_even - x_odd
    x = torch.empty(B, C, H, W, device=LL.device, dtype=LL.dtype)
    x[:, :, :, 0::2] = L + H_diff
    x[:, :, :, 1::2] = L - H_diff
    return x


# ---------------------------------------------------------------------------
# Shared HF channel attention
# ---------------------------------------------------------------------------

class _HFAttention(nn.Module):
    """Tiny shared SE across LH, HL, HH sub-bands."""

    def __init__(self, channels: int, ratio: int = 8):
        super().__init__()
        bottleneck = max(1, channels // ratio)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, bottleneck, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(bottleneck, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, _, _ = x.shape
        w = self.fc(x).view(B, C, 1, 1)
        return x * w


# ---------------------------------------------------------------------------
# WFAE
# ---------------------------------------------------------------------------

class WFAE(nn.Module):
    """Wavelet Frequency-Aware Enhancement.

    Decomposes the backbone P3 skip feature via Haar DWT, applies shared channel
    attention to the three high-frequency sub-bands, reconstructs via IDWT, and
    adds the result as a gated residual.

    Args:
        channels: number of input channels.
        alpha_init: initial value of the residual gate (0 = safe cold start).
    """

    def __init__(self, channels: int, alpha_init: float = 0.0):
        super().__init__()
        self.hf_attn = _HFAttention(channels)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        LL, LH, HL, HH = _dwt_haar(x)

        # Enhance HF sub-bands with shared channel attention
        LH = self.hf_attn(LH)
        HL = self.hf_attn(HL)
        HH = self.hf_attn(HH)

        enhanced = _idwt_haar(LL, LH, HL, HH)
        return x + self.alpha * enhanced
