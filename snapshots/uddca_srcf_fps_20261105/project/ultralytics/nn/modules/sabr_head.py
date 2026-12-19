"""Detection head with regression-only SABR refinement."""

import torch
import torch.nn as nn

from .head import Detect
from .sabr import SABR

__all__ = ("DetectSABR",)


class DetectSABR(Detect):
    """Apply one independent SABR block to each Detect regression branch."""

    def __init__(
        self,
        nc: int = 80,
        reg_max=16,
        end2end=False,
        ch: tuple = (),
        sabr_levels=None,
        sabr_position="input",
        sabr_dilation=2,
    ):
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        if sabr_levels is not None:
            sabr_levels = tuple(int(level) for level in sabr_levels)
            if any(level < 0 or level >= len(ch) for level in sabr_levels):
                raise ValueError(f"SABR level indices must be in [0, {len(ch) - 1}], got {sabr_levels}.")
        if sabr_position not in {"input", "after_reg"}:
            raise ValueError(f"Unsupported SABR position {sabr_position!r}; expected 'input' or 'after_reg'.")
        sabr_dilation = int(sabr_dilation)
        if sabr_dilation < 1:
            raise ValueError(f"SABR dilation must be >= 1, got {sabr_dilation}.")
        self.sabr_levels = sabr_levels
        self.sabr_position = sabr_position
        self.sabr_dilation = sabr_dilation
        reg_channels = max((16, ch[0] // 4, self.reg_max * 4))
        self.sabr = nn.ModuleList(
            SABR(
                reg_channels if sabr_position == "after_reg" else c,
                kernel_size=3,
                dilation=sabr_dilation,
            )
            if sabr_levels is None or i in sabr_levels
            else nn.Identity()
            for i, c in enumerate(ch)
        )

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module = None, cls_head: torch.nn.Module = None
    ) -> dict[str, torch.Tensor]:
        """Build predictions with SABR on regression features and untouched classification features."""
        if box_head is None or cls_head is None:
            return dict()

        batch_size = x[0].shape[0]
        sabr_position = getattr(self, "sabr_position", "input")
        if sabr_position == "after_reg":
            boxes = torch.cat(
                [
                    box_head[i][-1](self.sabr[i](box_head[i][:-1](x[i]))).view(
                        batch_size, 4 * self.reg_max, -1
                    )
                    for i in range(self.nl)
                ],
                dim=-1,
            )
        else:
            boxes = torch.cat(
                [box_head[i](self.sabr[i](x[i])).view(batch_size, 4 * self.reg_max, -1) for i in range(self.nl)],
                dim=-1,
            )
        scores = torch.cat([cls_head[i](x[i]).view(batch_size, self.nc, -1) for i in range(self.nl)], dim=-1)
        return dict(boxes=boxes, scores=scores, feats=x)
