"""Distribution-Guided Quality Head based on existing DFL regression logits."""

import torch
import torch.nn as nn

from .head import Detect


class DGQH(nn.Module):
    """Predict localization quality from detached DFL distribution sharpness."""

    def __init__(self, reg_max: int = 16, topk: int = 4, hidden: int = 32):
        super().__init__()
        if reg_max <= 1:
            raise ValueError(f"DGQH requires reg_max > 1, got {reg_max}.")
        if not 1 <= topk <= reg_max:
            raise ValueError(f"DGQH topk must be in [1, {reg_max}], got {topk}.")

        self.reg_max = reg_max
        self.topk = topk
        self.feature_dim = 4 * topk
        self.predictor = nn.Sequential(
            nn.Linear(self.feature_dim, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(self, pred_dist: torch.Tensor) -> torch.Tensor:
        """Return quality logits with shape (B, N, 1) from DFL logits shaped (B, 4*reg_max, N)."""
        if pred_dist.ndim != 3:
            raise ValueError(f"DGQH expects pred_dist shape (B, C, N), got {tuple(pred_dist.shape)}.")
        expected_channels = 4 * self.reg_max
        if pred_dist.shape[1] != expected_channels:
            raise ValueError(
                f"DGQH expected {expected_channels} DFL channels for reg_max={self.reg_max}, "
                f"got {pred_dist.shape[1]}."
            )

        b, _, n = pred_dist.shape
        distributions = pred_dist.detach().permute(0, 2, 1).reshape(b, n, 4, self.reg_max).softmax(dim=-1)
        topk_probabilities = distributions.topk(self.topk, dim=-1, sorted=True).values
        quality_features = topk_probabilities.reshape(b, n, self.feature_dim)
        return self.predictor(quality_features)


class Detect_DGQH(Detect):
    """YOLO Detect head with DFL-distribution quality prediction and score calibration."""

    uses_dgqh = True

    def __init__(self, nc: int = 80, reg_max=16, end2end=False, ch: tuple = ()):
        if end2end:
            raise ValueError("Detect_DGQH does not support end2end mode in its first implementation.")
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        self.dgqh = DGQH(reg_max=reg_max, topk=4, hidden=32)

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module = None, cls_head: torch.nn.Module = None
    ) -> dict[str, torch.Tensor]:
        """Run the original branches and append quality without changing boxes or scores."""
        preds = super().forward_head(x, box_head=box_head, cls_head=cls_head)
        if preds:
            preds["quality"] = self.dgqh(preds["boxes"])
        return preds

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode boxes unchanged and calibrate class probabilities with distribution quality."""
        dbox = self._get_decode_boxes(x)
        cls_prob = x["scores"].sigmoid()
        quality_prob = x["quality"].sigmoid().transpose(1, 2)
        calibrated_scores = cls_prob * quality_prob.pow(0.5)
        return torch.cat((dbox, calibrated_scores), dim=1)
