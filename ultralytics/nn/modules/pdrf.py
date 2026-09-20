"""Path-Difference Residual Fusion Lite for top-down FPN connections."""

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class PDRFLite(nn.Module):
    """Fuse aligned top-down and lateral features with a gated path-difference residual.

    The output channel layout is kept identical to ``Concat([H, L])`` so the
    following YOLO C3k2 block needs no structural change.
    """

    def __init__(self, c_h: int, c_l: int, embed_ch: int = 16, beta_init: float = 0.1, eps: float = 1e-6):
        super().__init__()
        if embed_ch < 1:
            raise ValueError(f"embed_ch must be positive, got {embed_ch}.")

        self.eps = float(eps)
        self.embed_h = nn.Sequential(
            nn.Conv2d(c_h, embed_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_ch),
        )
        self.embed_l = nn.Sequential(
            nn.Conv2d(c_l, embed_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_ch),
        )
        self.gate_conv = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=True)
        self.residual_proj = nn.Conv2d(embed_ch, c_h, kernel_size=1, bias=False)
        self.beta = nn.Parameter(torch.tensor(float(beta_init)))

        # Keep the initial output exactly equal to Concat([H, L]) while leaving
        # the gate conventionally initialized so it can train from the outset.
        nn.init.zeros_(self.residual_proj.weight)

    def forward(self, xs: Sequence[torch.Tensor]) -> torch.Tensor:
        """Return ``cat([H + gated residual(L-H), L], dim=1)`` for ``xs=[H, L]``."""
        if len(xs) != 2:
            raise ValueError(f"PDRFLite expects exactly two inputs [H, L], got {len(xs)}.")
        h, l = xs
        if h.shape[-2:] != l.shape[-2:]:
            raise ValueError(
                f"PDRFLite requires matching spatial sizes, got H={tuple(h.shape[-2:])} and L={tuple(l.shape[-2:])}."
            )

        e_h = self.embed_h(h)
        e_l = self.embed_l(l)
        norm_e_h = F.normalize(e_h, p=2, dim=1, eps=self.eps)
        norm_e_l = F.normalize(e_l, p=2, dim=1, eps=self.eps)
        agreement = (norm_e_h * norm_e_l).sum(dim=1, keepdim=True)
        conflict = (1.0 - agreement.clamp(-1.0, 1.0)) / 2.0
        delta = e_l - e_h
        magnitude = torch.tanh(delta.abs().mean(dim=1, keepdim=True))
        gate = torch.tanh(self.gate_conv(torch.cat([conflict, magnitude], dim=1)))
        residual = self.residual_proj(delta)
        h_hat = h + self.beta * gate * residual
        return torch.cat([h_hat, l], dim=1)
