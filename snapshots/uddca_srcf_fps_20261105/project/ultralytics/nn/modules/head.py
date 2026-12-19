# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Model head modules."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_

from ultralytics.utils import NOT_MACOS14
from ultralytics.utils.tal import dist2bbox, dist2rbox, make_anchors
from ultralytics.utils.torch_utils import TORCH_1_11, fuse_conv_and_bn, smart_inference_mode

from .block import C3k2, DFL, SAVPE, BNContrastiveHead, ContrastiveHead, Proto, Proto26, RealNVP, Residual, SwiGLUFFN
from .conv import Conv, DWConv
from .transformer import MLP, DeformableTransformerDecoder, DeformableTransformerDecoderLayer
from .utils import bias_init_with_prob, linear_init

__all__ = (
    "OBB",
    "Classify",
    "Detect",
    "S1SharedRegDetect",
    "SRCFContextDetect",
    "SBRHDetect",
    "Pose",
    "RTDETRDecoder",
    "Segment",
    "SemanticSegment",
    "ResidualTaskAwarePooling",
    "ResidualTaskAwarePoolingV2",
    "TaskDecompDetect",
    "TaskDecompDetectRWPool",
    "TaskDecompDetectRWPoolV2",
    "LocalTaskDecomposition",
    "TaskFeatureBlock",
    "TaskDecompDetectV2",
    "TaskDecompDetectV21",
    "TaskDecompDetectP3Cls",
    "YOLOEDetect",
    "YOLOESegment",
    "v10Detect",
)


class Detect(nn.Module):
    """YOLO Detect head for object detection models.

    This class implements the detection head used in YOLO models for predicting bounding boxes and class probabilities.
    It supports both training and inference modes, with optional end-to-end detection capabilities.

    Attributes:
        dynamic (bool): Force grid reconstruction.
        export (bool): Export mode flag.
        format (str): Export format.
        end2end (bool): End-to-end detection mode.
        max_det (int): Maximum detections per image.
        shape (tuple): Input shape.
        anchors (torch.Tensor): Anchor points.
        strides (torch.Tensor): Feature map strides.
        legacy (bool): Backward compatibility for v3/v5/v8/v9/v11 models.
        xyxy (bool): Output format, xyxy or xywh.
        nc (int): Number of classes.
        nl (int): Number of detection layers.
        reg_max (int): DFL channels.
        no (int): Number of outputs per anchor.
        stride (torch.Tensor): Strides computed during build.
        cv2 (nn.ModuleList): Convolution layers for box regression.
        cv3 (nn.ModuleList): Convolution layers for classification.
        dfl (nn.Module): Distribution Focal Loss layer.
        one2one_cv2 (nn.ModuleList): One-to-one convolution layers for box regression.
        one2one_cv3 (nn.ModuleList): One-to-one convolution layers for classification.

    Methods:
        forward: Perform forward pass and return predictions.
        bias_init: Initialize detection head biases.
        decode_bboxes: Decode bounding boxes from predictions.
        postprocess: Post-process model predictions.

    Examples:
        Create a detection head for 80 classes
        >>> detect = Detect(nc=80, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = detect(x)
    """

    dynamic = False  # force grid reconstruction
    export = False  # export mode
    format = None  # export format
    max_det = 300  # max_det
    agnostic_nms = False
    shape = None
    anchors = torch.empty(0)  # init
    strides = torch.empty(0)  # init
    legacy = False  # backward compatibility for v3/v5/v8/v9 models
    xyxy = False  # xyxy or xywh output

    def __init__(self, nc: int = 80, reg_max=16, end2end=False, ch: tuple = (), p3_reg_width=None):
        """Initialize the YOLO detection layer with specified number of classes and channels.

        Args:
            nc (int): Number of classes.
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
            p3_reg_width (int | None): Optional first-scale regression width; None preserves the original head.
        """
        super().__init__()
        self.nc = nc  # number of classes
        self.nl = len(ch)  # number of detection layers
        self.reg_max = reg_max  # DFL channels (ch[0] // 16 to scale 4/8/12/16/20 for n/s/m/l/x)
        self.no = nc + self.reg_max * 4  # number of outputs per anchor
        self.stride = torch.zeros(self.nl)  # strides computed during build
        c2, c3 = max((16, ch[0] // 4, self.reg_max * 4)), max(ch[0], min(self.nc, 100))  # channels
        if p3_reg_width is not None and (not isinstance(p3_reg_width, int) or p3_reg_width <= 0):
            raise ValueError("p3_reg_width must be a positive integer or None")
        reg_widths = [c2 if i or p3_reg_width is None else p3_reg_width for i in range(self.nl)]
        self.cv2 = nn.ModuleList(
            nn.Sequential(
                Conv(x, w, 3),
                Conv(w, w, 3),
                nn.Conv2d(w, 4 * self.reg_max, 1),
            )
            for x, w in zip(ch, reg_widths)
        )
        self.cv3 = (
            nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, self.nc, 1)) for x in ch)
            if self.legacy
            else nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, self.nc, 1),
                )
                for x in ch
            )
        )
        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

        if end2end:
            self.one2one_cv2 = copy.deepcopy(self.cv2)
            self.one2one_cv3 = copy.deepcopy(self.cv3)

    @property
    def one2many(self):
        """Returns the one-to-many head components, here for v3/v5/v8/v9/v11 backward compatibility."""
        return dict(box_head=self.cv2, cls_head=self.cv3)

    @property
    def one2one(self):
        """Returns the one-to-one head components."""
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3)

    @property
    def end2end(self):
        """Checks if the model has one2one for v3/v5/v8/v9/v11 backward compatibility."""
        return getattr(self, "_end2end", True) and hasattr(self, "one2one")

    @end2end.setter
    def end2end(self, value):
        """Override the end-to-end detection mode."""
        self._end2end = value

    def forward_head(
        self,
        x: list[torch.Tensor],
        box_head: torch.nn.Module = None,
        cls_head: torch.nn.Module = None,
        return_cls_features: bool = False,
    ) -> dict[str, Any]:
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        if box_head is None or cls_head is None:  # for fused inference
            return dict()
        bs = x[0].shape[0]  # batch size
        boxes = torch.cat([box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
        if return_cls_features:
            cls_features = [cls_head[i][:-1](x[i]) for i in range(self.nl)]
            scores = torch.cat(
                [cls_head[i][-1](cls_features[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1
            )
            return dict(boxes=boxes, scores=scores, feats=x, cls_features=cls_features)
        scores = torch.cat([cls_head[i](x[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
        return dict(boxes=boxes, scores=scores, feats=x)

    def forward(
        self, x: list[torch.Tensor]
    ) -> dict[str, torch.Tensor] | torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Concatenates and returns predicted bounding boxes and class probabilities."""
        preds = self.forward_head(x, **self.one2many)
        if self.end2end:
            x_detach = [xi.detach() for xi in x]
            one2one = self.forward_head(x_detach, **self.one2one)
            preds = {"one2many": preds, "one2one": one2one}
        if self.training:
            return preds
        y = self._inference(preds["one2one"] if self.end2end else preds)
        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))
        return y if self.export else (y, preds)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode predicted bounding boxes and class probabilities based on multiple-level feature maps.

        Args:
            x (dict[str, torch.Tensor]): Dictionary of predictions from detection layers.

        Returns:
            (torch.Tensor): Concatenated tensor of decoded bounding boxes and class probabilities.
        """
        # Inference path
        dbox = self._get_decode_boxes(x)
        return torch.cat((dbox, x["scores"].sigmoid()), 1)

    def _get_decode_boxes(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Get decoded boxes based on anchors and strides."""
        shape = x["feats"][0].shape  # BCHW
        if self.dynamic or self.shape != shape:
            self.anchors, self.strides = (a.transpose(0, 1) for a in make_anchors(x["feats"], self.stride, 0.5))
            self.shape = shape

        dbox = self.decode_bboxes(self.dfl(x["boxes"]), self.anchors.unsqueeze(0)) * self.strides
        return dbox

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        for i, (a, b) in enumerate(zip(self.one2many["box_head"], self.one2many["cls_head"])):  # from
            a[-1].bias.data[:] = 2.0  # box
            b[-1].bias.data[: self.nc] = math.log(
                5 / self.nc / (640 / self.stride[i]) ** 2
            )  # cls (.01 objects, 80 classes, 640 img)
        if self.end2end:
            for i, (a, b) in enumerate(zip(self.one2one["box_head"], self.one2one["cls_head"])):  # from
                a[-1].bias.data[:] = 2.0  # box
                b[-1].bias.data[: self.nc] = math.log(
                    5 / self.nc / (640 / self.stride[i]) ** 2
                )  # cls (.01 objects, 80 classes, 640 img)

    def decode_bboxes(self, bboxes: torch.Tensor, anchors: torch.Tensor, xywh: bool = True) -> torch.Tensor:
        """Decode bounding boxes from predictions."""
        return dist2bbox(
            bboxes,
            anchors,
            xywh=xywh and not self.end2end and not self.xyxy,
            dim=1,
        )

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        """Post-processes YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc) with last dimension
                format [x1, y1, x2, y2, class_probs].

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6) and last
                dimension format [x1, y1, x2, y2, max_class_prob, class_index].
        """
        boxes, scores = preds.split([4, self.nc], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        return torch.cat([boxes, scores, conf], dim=-1)

    def get_topk_index(self, scores: torch.Tensor, max_det: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get top-k indices from scores.

        Args:
            scores (torch.Tensor): Scores tensor with shape (batch_size, num_anchors, num_classes).
            max_det (int): Maximum detections per image.

        Returns:
            (torch.Tensor, torch.Tensor, torch.Tensor): Top scores, class indices, and filtered indices.
        """
        batch_size, anchors, nc = scores.shape  # i.e. shape(16,8400,84)
        # Use max_det directly during export for TensorRT compatibility (requires k to be constant),
        # otherwise use min(max_det, anchors) for safety with small inputs during Python inference
        k = max_det if self.export else min(max_det, anchors)
        if self.agnostic_nms:
            scores, labels = scores.max(dim=-1, keepdim=True)
            scores, indices = scores.topk(k, dim=1)
            labels = labels.gather(1, indices)
            return scores, labels, indices
        ori_index = scores.max(dim=-1)[0].topk(k)[1].unsqueeze(-1)
        scores = scores.gather(dim=1, index=ori_index.repeat(1, 1, nc))
        scores, index = scores.flatten(1).topk(k)
        idx = ori_index[torch.arange(batch_size)[..., None], index // nc]  # original index
        return scores[..., None], (index % nc)[..., None].float(), idx

    def fuse(self) -> None:
        """Remove the one2many head for inference optimization."""
        self.cv2 = self.cv3 = None


class _SharedRegConvBN(nn.Module):
    """Keep a shared regression convolution separate from each scale's BatchNorm during model fusion."""

    def __init__(self, conv: nn.Conv2d, bn: nn.BatchNorm2d, act: nn.Module):
        super().__init__()
        self.conv = conv
        self.bn = bn
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class S1SharedRegDetect(Detect):
    """Share only the second regression 3x3 convolution across P3/P4/P5."""

    def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple = ()):
        if end2end or len(ch) != 3:
            raise ValueError("S1SharedRegDetect requires three detection scales and end2end=False.")
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)

        self.s1_shared_reg_conv2 = True
        shared_conv = self.cv2[0][1].conv
        for branch in self.cv2:
            block = branch[1]
            branch[1] = _SharedRegConvBN(shared_conv, block.bn, block.act)


class SBRHDetect(Detect):
    """Detect head with a zero-initialized P3 boundary-guided regression residual."""

    def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple = ()):
        """Initialize SBRH with either the P3 regression feature or the backbone P2 feature as boundary source."""
        if len(ch) not in (3, 4):
            raise ValueError(f"SBRHDetect expects [P3, P4, P5] or [P3, P4, P5, P2], got {ch}.")

        self.sbrh_boundary_source = "p2" if len(ch) == 4 else "p3"
        detect_ch = tuple(ch[:3])
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=detect_ch)

        p3_reg_channels = max((16, detect_ch[0] // 4, self.reg_max * 4))
        boundary_channels = ch[3] if self.sbrh_boundary_source == "p2" else p3_reg_channels
        self.sbrh_p3_reg_channels = p3_reg_channels
        self.sbrh_boundary_proj = Conv(boundary_channels, 32, 1)
        self.sbrh_candidate_proj = nn.Conv2d(p3_reg_channels, 16, 1, bias=False)
        self.sbrh_delta_head = nn.Sequential(
            Conv(48, 32, 1),
            nn.Conv2d(32, 4 * self.reg_max, 1, bias=True),
        )
        nn.init.zeros_(self.sbrh_delta_head[-1].weight)
        nn.init.zeros_(self.sbrh_delta_head[-1].bias)

    @staticmethod
    def _edge_grids(
        coarse_boxes: torch.Tensor, source_hw: tuple[int, int], output_hw: tuple[int, int]
    ) -> list[torch.Tensor]:
        """Create five-point left/top/right/bottom grids in align_corners=False coordinates."""
        source_h, source_w = source_hw
        output_h, output_w = output_hw
        boxes = coarse_boxes.detach().float()
        x1, y1, x2, y2 = boxes.unbind(-1)
        x_scale = source_w / output_w
        y_scale = source_h / output_h
        x1, x2 = x1 * x_scale, x2 * x_scale
        y1, y2 = y1 * y_scale, y2 * y_scale

        alpha = torch.linspace(0.0, 1.0, 5, device=boxes.device, dtype=torch.float32).view(1, 1, 1, 5)
        left_x = x1.unsqueeze(-1).expand(-1, -1, -1, 5)
        left_y = y1.unsqueeze(-1) + alpha * (y2 - y1).unsqueeze(-1)
        top_x = x1.unsqueeze(-1) + alpha * (x2 - x1).unsqueeze(-1)
        top_y = y1.unsqueeze(-1).expand(-1, -1, -1, 5)
        right_x = x2.unsqueeze(-1).expand(-1, -1, -1, 5)
        right_y = left_y
        bottom_x = top_x
        bottom_y = y2.unsqueeze(-1).expand(-1, -1, -1, 5)

        def normalize(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            grid = torch.stack((2.0 * x / source_w - 1.0, 2.0 * y / source_h - 1.0), dim=-1)
            return grid.reshape(grid.shape[0], output_h * output_w, 5, 2)

        return [
            normalize(left_x, left_y),
            normalize(top_x, top_y),
            normalize(right_x, right_y),
            normalize(bottom_x, bottom_y),
        ]

    def _boundary_features(self, boundary_map: torch.Tensor, coarse_boxes: torch.Tensor) -> torch.Tensor:
        """Sample and max-pool the four signed boundary feature groups."""
        output_hw = coarse_boxes.shape[1:3]
        grids = self._edge_grids(coarse_boxes, boundary_map.shape[-2:], output_hw)
        original_dtype = boundary_map.dtype
        boundary_map_fp32 = boundary_map.float()
        pooled = [
            F.grid_sample(
                feature_group,
                grid.float(),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            .amax(-1)
            .to(original_dtype)
            for feature_group, grid in zip(boundary_map_fp32.split(8, dim=1), grids)
        ]
        return torch.cat(pooled, dim=1).reshape(boundary_map.shape[0], 32, *output_hw)

    def _decode_coarse_p3(self, p3_reg_feature: torch.Tensor, z0: torch.Tensor) -> torch.Tensor:
        """Decode detached P3 coarse boxes in P3 feature-map coordinates using the Detect DFL rule."""
        anchors, _ = make_anchors([p3_reg_feature], p3_reg_feature.new_ones(1), 0.5)
        with torch.no_grad():
            distances = self.dfl(z0.detach().flatten(2))
            coarse = self.decode_bboxes(distances, anchors.transpose(0, 1), xywh=False)
        batch_size, _, height, width = z0.shape
        return coarse.transpose(1, 2).reshape(batch_size, height, width, 4)

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module = None, cls_head: torch.nn.Module = None
    ) -> dict[str, torch.Tensor]:
        """Produce original predictions plus the P3 refined regression logits."""
        if box_head is None or cls_head is None:  # preserve fused inference behavior
            return dict()
        expected = self.nl + (self.sbrh_boundary_source == "p2")
        if len(x) != expected:
            raise ValueError(f"SBRHDetect({self.sbrh_boundary_source}) expects {expected} inputs, got {len(x)}.")

        det_feats = x[: self.nl]
        batch_size = det_feats[0].shape[0]
        p3_reg_feature = box_head[0][:-1](det_feats[0])
        z0_p3 = box_head[0][-1](p3_reg_feature)
        z0_levels = [z0_p3] + [box_head[i](det_feats[i]) for i in range(1, self.nl)]
        scores = torch.cat([cls_head[i](det_feats[i]).view(batch_size, self.nc, -1) for i in range(self.nl)], dim=-1)

        boundary_source = p3_reg_feature if self.sbrh_boundary_source == "p3" else x[self.nl]
        boundary_map = self.sbrh_boundary_proj(boundary_source)
        candidate_map = self.sbrh_candidate_proj(p3_reg_feature)
        coarse_boxes = self._decode_coarse_p3(p3_reg_feature, z0_p3)
        boundary_features = self._boundary_features(boundary_map, coarse_boxes)
        delta = self.sbrh_delta_head(torch.cat((boundary_features, candidate_map), dim=1))
        z1_p3 = z0_p3 + delta

        boxes0 = torch.cat([level.view(batch_size, 4 * self.reg_max, -1) for level in z0_levels], dim=-1)
        boxes1 = torch.cat(
            [z1_p3.view(batch_size, 4 * self.reg_max, -1)]
            + [level.view(batch_size, 4 * self.reg_max, -1) for level in z0_levels[1:]],
            dim=-1,
        )
        return {"boxes": boxes1, "boxes0": boxes0, "scores": scores, "feats": det_feats}


class SRCFContextDetect(Detect):
    """Detect head with a lightweight SRCF-conditioned P3/P4 classification adapter."""

    def __init__(
        self,
        nc: int = 80,
        reg_max: int = 16,
        end2end: bool = False,
        ch: tuple = (),
        detach_adapter_inputs: bool = False,
    ):
        if len(ch) != 4:
            raise ValueError(f"SRCFContextDetect expects [P3, P4, P5, P4_context], got {ch}.")

        detect_ch = tuple(ch[:3])
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=detect_ch)
        self.context_channels = ch[3]
        self.context_dim = 16
        self.detach_adapter_inputs = bool(detach_adapter_inputs)

        self.context_proj = nn.Sequential(nn.Conv2d(ch[3], self.context_dim, 1), nn.SiLU())
        self.local_proj = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, self.context_dim, 1), nn.SiLU()) for c in detect_ch[:2]
        )
        self.local_conv3 = nn.ModuleList(
            nn.Conv2d(self.context_dim, self.context_dim, 3, padding=1, groups=self.context_dim)
            for _ in detect_ch[:2]
        )
        self.local_conv5 = nn.ModuleList(
            nn.Conv2d(self.context_dim, self.context_dim, 5, padding=2, groups=self.context_dim)
            for _ in detect_ch[:2]
        )
        self.context_gates = nn.ModuleList(nn.Conv2d(2 * self.context_dim, 2, 1) for _ in detect_ch[:2])
        self.context_out = nn.ModuleList(nn.Conv2d(self.context_dim, c, 1) for c in detect_ch[:2])

        for gate in self.context_gates:
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
        for output in self.context_out:
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    def _adapt_classification(self, feature: torch.Tensor, context: torch.Tensor, level: int) -> torch.Tensor:
        detach_inputs = getattr(self, "detach_adapter_inputs", False)
        adapter_feature = feature.detach() if detach_inputs else feature
        adapter_context = context.detach() if detach_inputs else context
        local = self.local_proj[level](adapter_feature)
        local_3 = self.local_conv3[level](local)
        local_5 = self.local_conv5[level](local)
        gate = self.context_gates[level](torch.cat((local, adapter_context), dim=1)).softmax(dim=1)
        residual = self.context_out[level](gate[:, 0:1] * local_3 + gate[:, 1:2] * local_5)
        return feature + residual

    def forward_head(
        self,
        x: list[torch.Tensor],
        box_head: torch.nn.Module = None,
        cls_head: torch.nn.Module = None,
        return_cls_features: bool = False,
    ) -> dict[str, Any]:
        """Use the fourth feature only as P3/P4 classification context."""
        if box_head is None or cls_head is None:
            return dict()
        if len(x) != self.nl + 1:
            raise ValueError(f"SRCFContextDetect expects {self.nl + 1} inputs, got {len(x)}.")

        det_feats = x[: self.nl]
        detach_inputs = getattr(self, "detach_adapter_inputs", False)
        context_source = x[self.nl].detach() if detach_inputs else x[self.nl]
        context = self.context_proj(context_source)
        context_p3 = F.interpolate(context, size=det_feats[0].shape[-2:], mode="nearest")
        cls_feats = list(det_feats)
        cls_feats[0] = self._adapt_classification(det_feats[0], context_p3, 0)
        cls_feats[1] = self._adapt_classification(det_feats[1], context, 1)

        batch_size = det_feats[0].shape[0]
        boxes = torch.cat(
            [box_head[i](det_feats[i]).view(batch_size, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1
        )
        if return_cls_features:
            cls_features = [cls_head[i][:-1](cls_feats[i]) for i in range(self.nl)]
            scores = torch.cat(
                [cls_head[i][-1](cls_features[i]).view(batch_size, self.nc, -1) for i in range(self.nl)], dim=-1
            )
            return dict(boxes=boxes, scores=scores, feats=det_feats, cls_features=cls_features)
        scores = torch.cat([cls_head[i](cls_feats[i]).view(batch_size, self.nc, -1) for i in range(self.nl)], dim=-1)
        return dict(boxes=boxes, scores=scores, feats=det_feats)


class ResidualTaskAwarePooling(nn.Module):
    """Build a task descriptor by residual mixing of global-average and learned weighted spatial statistics."""

    def __init__(self, channels: int, rho_logit_init: float = -4.0):
        super().__init__()
        self.channels = int(channels)
        self.score_conv = nn.Conv2d(self.channels, 1, 1, bias=True)
        self.rho_logit = nn.Parameter(torch.tensor(float(rho_logit_init)))

        # Uniform spatial scores make z_att equal z_gap at initialization.
        nn.init.zeros_(self.score_conv.weight)
        nn.init.zeros_(self.score_conv.bias)

    def forward(self, x: torch.Tensor, return_details: bool = False):
        """Return a [B, C, 1, 1] descriptor; optionally expose tensors for diagnostics."""
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(
                f"ResidualTaskAwarePooling expects [B, {self.channels}, H, W], got {tuple(x.shape)}."
            )

        features = x.flatten(2)
        z_gap = features.mean(dim=-1)
        scores = self.score_conv(x).flatten(2)
        attention = scores.softmax(dim=-1)
        z_att = (features * attention).sum(dim=-1)
        rho = self._rho_logit_parameter().sigmoid().to(z_gap.dtype)
        descriptor = z_gap + rho * (z_att - z_gap)
        descriptor = descriptor.unsqueeze(-1).unsqueeze(-1)

        if not return_details:
            return descriptor
        return descriptor, {
            "attention": attention,
            "z_gap": z_gap,
            "z_att": z_att,
            "rho": rho,
        }

    def _rho_logit_parameter(self) -> torch.Tensor:
        """Return the learnable residual-mixing logit."""
        return self.rho_logit


class ResidualTaskAwarePoolingV2(ResidualTaskAwarePooling):
    """RWPool with a stronger initial residual path and a no-decay scalar rho bias."""

    def __init__(self, channels: int, rho_init: float = 0.1):
        if not 0.0 < rho_init < 1.0:
            raise ValueError(f"rho_init must be in (0, 1), got {rho_init}.")
        rho_logit_init = math.log(rho_init / (1.0 - rho_init))
        super().__init__(channels, rho_logit_init=rho_logit_init)

        # Ultralytics places parameters containing "bias" in its no-weight-decay group. The value is a scalar
        # logit bias controlling the GAP-to-attention residual mix, so this naming is also semantically accurate.
        rho_logit_bias = self._parameters.pop("rho_logit")
        self.register_parameter("rho_logit_bias", rho_logit_bias)

    def _rho_logit_parameter(self) -> torch.Tensor:
        """Return the no-decay v2 residual-mixing logit bias."""
        return self.rho_logit_bias


class _TaskDescriptorGate(nn.Module):
    """Generate an identity-initialized bounded channel weight from a task descriptor."""

    def __init__(
        self, channels: int, reduction: int = 8, strength: float = 0.25, expand_init_std: float = 0.0
    ):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.channels = int(channels)
        self.reduce = nn.Conv2d(channels, hidden, 1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.expand = nn.Conv2d(hidden, channels, 1, bias=True)
        self.strength = float(strength)

        if expand_init_std < 0.0:
            raise ValueError(f"expand_init_std must be non-negative, got {expand_init_std}.")
        if expand_init_std == 0.0:
            nn.init.zeros_(self.expand.weight)
        else:
            # A tiny nonzero projection keeps the task weight near identity while opening the descriptor gradient.
            nn.init.normal_(self.expand.weight, mean=0.0, std=expand_init_std)
        nn.init.zeros_(self.expand.bias)

    def forward(self, descriptor: torch.Tensor) -> torch.Tensor:
        if descriptor.ndim == 2:
            descriptor = descriptor.unsqueeze(-1).unsqueeze(-1)
        if descriptor.ndim != 4 or descriptor.shape[1] != self.channels or descriptor.shape[-2:] != (1, 1):
            raise ValueError(
                f"Task descriptor must have shape [B, {self.channels}, 1, 1], got {tuple(descriptor.shape)}."
            )
        gate = torch.sigmoid(self.expand(self.act(self.reduce(descriptor))))
        return 1.0 + self.strength * (2.0 * gate - 1.0)


class _TaskChannelGate(nn.Module):
    """Original H1 task gate using a global-average descriptor."""

    def __init__(self, channels: int, reduction: int = 8, strength: float = 0.25):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.reduce = nn.Conv2d(channels, hidden, 1, bias=True)
        self.act = nn.SiLU(inplace=True)
        self.expand = nn.Conv2d(hidden, channels, 1, bias=True)
        self.strength = float(strength)

        # sigmoid(0) = 0.5, so the bounded residual weight starts exactly at 1.
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.expand(self.act(self.reduce(self.pool(x)))))
        return 1.0 + self.strength * (2.0 * gate - 1.0)


class TaskDecompDetect(Detect):
    """Scale-preserved Detect head with independent classification and regression channel calibration."""

    def __init__(
        self,
        nc: int = 80,
        reg_max: int = 16,
        end2end: bool = False,
        ch: tuple = (),
        reduction: int = 8,
        strength: float = 0.25,
    ):
        if len(ch) != 3:
            raise ValueError(f"TaskDecompDetect expects three inputs [P3, P4, P5], got {ch}.")
        if reduction != 8:
            raise ValueError(f"Experiment H1 fixes task-gate reduction=8, got {reduction}.")
        if strength != 0.25:
            raise ValueError(f"Experiment H1 fixes bounded modulation strength=0.25, got {strength}.")

        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        self.cls_gates = nn.ModuleList(_TaskChannelGate(c, reduction, strength) for c in ch)
        self.reg_gates = nn.ModuleList(_TaskChannelGate(c, reduction, strength) for c in ch)
        self.task_gate_reduction = reduction
        self.task_gate_strength = strength
        self.record_task_stats = False
        self.last_task_stats = None

    def decompose_features(
        self, x: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Return task-specific features and their per-scale channel weights without cross-scale interaction."""
        if len(x) != self.nl:
            raise ValueError(f"TaskDecompDetect expects {self.nl} feature maps, got {len(x)}.")

        cls_weights = [gate(feature) for gate, feature in zip(self.cls_gates, x)]
        reg_weights = [gate(feature) for gate, feature in zip(self.reg_gates, x)]
        cls_features = [feature * weight for feature, weight in zip(x, cls_weights)]
        reg_features = [feature * weight for feature, weight in zip(x, reg_weights)]
        return cls_features, reg_features, cls_weights, reg_weights

    @torch.no_grad()
    def _record_task_weight_stats(
        self, cls_weights: list[torch.Tensor], reg_weights: list[torch.Tensor]
    ) -> None:
        """Cache detached tensor statistics when explicitly enabled by a training callback."""
        self.last_task_stats = tuple(
            {
                "cls_mean": cls_weight.mean(),
                "cls_std": cls_weight.std(unbiased=False),
                "reg_mean": reg_weight.mean(),
                "reg_std": reg_weight.std(unbiased=False),
                "mean_abs_difference": (cls_weight - reg_weight).abs().mean(),
            }
            for cls_weight, reg_weight in zip(cls_weights, reg_weights)
        )

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module = None, cls_head: torch.nn.Module = None
    ) -> dict[str, torch.Tensor]:
        """Apply task decomposition before the unchanged YOLO11 regression and classification branches."""
        if box_head is None or cls_head is None:  # preserve fused end-to-end inference behavior
            return dict()

        cls_features, reg_features, cls_weights, reg_weights = self.decompose_features(x)
        if self.record_task_stats:
            self._record_task_weight_stats(cls_weights, reg_weights)
        bs = x[0].shape[0]
        boxes = torch.cat(
            [box_head[i](reg_features[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1
        )
        scores = torch.cat([cls_head[i](cls_features[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
        return dict(boxes=boxes, scores=scores, feats=x)


class TaskDecompDetectRWPool(TaskDecompDetect):
    """H1 task decomposition using independent residual weighted descriptor pooling for every task and scale."""

    def __init__(
        self,
        nc: int = 80,
        reg_max: int = 16,
        end2end: bool = False,
        ch: tuple = (),
        reduction: int = 8,
        strength: float = 0.25,
    ):
        super().__init__(
            nc=nc,
            reg_max=reg_max,
            end2end=end2end,
            ch=ch,
            reduction=reduction,
            strength=strength,
        )
        # Replace only the original GAP descriptor gates; cv2/cv3 and all Detect behavior stay inherited unchanged.
        self.cls_gates = nn.ModuleList(_TaskDescriptorGate(c, reduction, strength) for c in ch)
        self.reg_gates = nn.ModuleList(_TaskDescriptorGate(c, reduction, strength) for c in ch)
        self.cls_pools = nn.ModuleList(ResidualTaskAwarePooling(c) for c in ch)
        self.reg_pools = nn.ModuleList(ResidualTaskAwarePooling(c) for c in ch)
        self.last_pool_stats = None

    @staticmethod
    @torch.no_grad()
    def _summarize_pool(details: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Summarize pooling behavior without adding a training gradient path."""
        attention = details["attention"].detach().float()
        positions = attention.shape[-1]
        entropy = -(attention * attention.clamp_min(1e-12).log()).sum(dim=-1)
        normalizer = math.log(positions) if positions > 1 else 1.0
        return {
            "rho": details["rho"].detach().float(),
            "normalized_entropy": (entropy / normalizer).mean(),
            "mean_max_attention": attention.max(dim=-1).values.mean(),
            "attention_sum_max_error": (attention.sum(dim=-1) - 1.0).abs().max(),
            "z_att_gap_max_abs": (details["z_att"].detach() - details["z_gap"].detach()).abs().max().float(),
        }

    def _pool_features(
        self, pools: nn.ModuleList, x: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]] | None]:
        """Pool one task's scale-preserved features and optionally collect diagnostic tensors."""
        if not self.record_task_stats:
            return [pool(feature) for pool, feature in zip(pools, x)], None
        outputs = [pool(feature, return_details=True) for pool, feature in zip(pools, x)]
        descriptors, details = zip(*outputs)
        return list(descriptors), list(details)

    def decompose_features(
        self, x: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Build task-specific descriptors without directly applying a spatial mask to feature maps."""
        if len(x) != self.nl:
            raise ValueError(f"TaskDecompDetectRWPool expects {self.nl} feature maps, got {len(x)}.")

        cls_descriptors, cls_details = self._pool_features(self.cls_pools, x)
        reg_descriptors, reg_details = self._pool_features(self.reg_pools, x)
        cls_weights = [gate(descriptor) for gate, descriptor in zip(self.cls_gates, cls_descriptors)]
        reg_weights = [gate(descriptor) for gate, descriptor in zip(self.reg_gates, reg_descriptors)]
        cls_features = [feature * weight for feature, weight in zip(x, cls_weights)]
        reg_features = [feature * weight for feature, weight in zip(x, reg_weights)]

        if self.record_task_stats:
            self.last_pool_stats = tuple(
                {
                    "cls": self._summarize_pool(cls_detail),
                    "reg": self._summarize_pool(reg_detail),
                }
                for cls_detail, reg_detail in zip(cls_details, reg_details)
            )
        return cls_features, reg_features, cls_weights, reg_weights


class TaskDecompDetectRWPoolV2(TaskDecompDetectRWPool):
    """RWPool-v2 with immediately trainable descriptors and an initial no-decay residual strength of 0.1."""

    def __init__(
        self,
        nc: int = 80,
        reg_max: int = 16,
        end2end: bool = False,
        ch: tuple = (),
        reduction: int = 8,
        strength: float = 0.25,
    ):
        super().__init__(
            nc=nc,
            reg_max=reg_max,
            end2end=end2end,
            ch=ch,
            reduction=reduction,
            strength=strength,
        )
        self.cls_gates = nn.ModuleList(
            _TaskDescriptorGate(c, reduction, strength, expand_init_std=0.01) for c in ch
        )
        self.reg_gates = nn.ModuleList(
            _TaskDescriptorGate(c, reduction, strength, expand_init_std=0.01) for c in ch
        )
        self.cls_pools = nn.ModuleList(ResidualTaskAwarePoolingV2(c, rho_init=0.1) for c in ch)
        self.reg_pools = nn.ModuleList(ResidualTaskAwarePoolingV2(c, rho_init=0.1) for c in ch)
        self.task_gate_expand_init_std = 0.01
        self.pool_rho_init = 0.1


class LocalTaskDecomposition(nn.Module):
    """Construct a task feature by dynamically mixing two local feature bases."""

    def __init__(self, channels: int, la_down_rate: int = 16):
        super().__init__()
        self.channels = int(channels)
        self.la_down_rate = int(la_down_rate)
        if self.channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}.")
        if self.la_down_rate != 16:
            raise ValueError(f"Experiment H2 fixes la_down_rate=16, got {la_down_rate}.")

        hidden = max(2 * self.channels // self.la_down_rate, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.weight_generator = nn.Sequential(
            nn.Conv2d(2 * self.channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2, 1),
        )
        self.proj1 = nn.Conv2d(self.channels, self.channels, 1, bias=False)
        self.proj2 = nn.Conv2d(self.channels, self.channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(self.channels)
        self.act = nn.SiLU(inplace=True)

    def forward(
        self,
        feat_stack: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | list[torch.Tensor],
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Mix two bases from ``[B, 2C, H, W]`` and optionally return the task weights."""
        if isinstance(feat_stack, (tuple, list)):
            if len(feat_stack) != 2:
                raise ValueError(f"LocalTaskDecomposition expects two local bases, got {len(feat_stack)}.")
            basis1, basis2 = feat_stack
            if basis1.ndim != 4 or basis2.ndim != 4:
                raise ValueError("LocalTaskDecomposition local bases must be 4D tensors.")
            if basis1.shape[1] != self.channels or basis2.shape[1] != self.channels:
                raise ValueError(
                    f"LocalTaskDecomposition expects bases with {self.channels} channels, "
                    f"got {basis1.shape[1]} and {basis2.shape[1]}."
                )
            feat_stack = torch.cat((basis1, basis2), dim=1)
        elif not isinstance(feat_stack, torch.Tensor) or feat_stack.ndim != 4:
            raise ValueError("LocalTaskDecomposition expects a [B, 2C, H, W] tensor or two local bases.")
        elif feat_stack.shape[1] != 2 * self.channels:
            raise ValueError(
                f"LocalTaskDecomposition expects [B, {2 * self.channels}, H, W], got {tuple(feat_stack.shape)}."
            )
        else:
            basis1, basis2 = feat_stack.chunk(2, dim=1)

        if feat_stack.shape[1] != 2 * self.channels:
            raise ValueError(
                f"LocalTaskDecomposition expects [B, {2 * self.channels}, H, W], got {tuple(feat_stack.shape)}."
            )
        task_weight = torch.sigmoid(self.weight_generator(self.pool(feat_stack)))
        task_feature = self.bn(
            task_weight[:, 0:1] * self.proj1(basis1) + task_weight[:, 1:2] * self.proj2(basis2)
        )
        task_feature = self.act(task_feature)
        return (task_feature, task_weight) if return_weights else task_feature


class TaskFeatureBlock(nn.Module):
    """Build scale-local bases and independent classification/regression task features."""

    def __init__(self, channels: int):
        super().__init__()
        self.channels = int(channels)
        if self.channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}.")

        self.local_conv1 = Conv(self.channels, self.channels, 3, 1)
        self.local_conv2 = Conv(self.channels, self.channels, 3, 1)
        self.td_cls = LocalTaskDecomposition(self.channels)
        self.td_reg = LocalTaskDecomposition(self.channels)

        spatial_hidden = max(self.channels // 2, 16)
        self.cls_spatial = nn.Sequential(
            nn.Conv2d(2 * self.channels, spatial_hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(spatial_hidden, 1, 3, padding=1),
        )
        nn.init.normal_(self.cls_spatial[-1].weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.cls_spatial[-1].bias)

    def forward(
        self, x: torch.Tensor, return_stats: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Return classification and regression features for one scale."""
        basis1 = self.local_conv1(x)
        basis2 = self.local_conv2(basis1)
        feat_stack = torch.cat((basis1, basis2), dim=1)

        cls_feature, cls_omega = self.td_cls(feat_stack, return_weights=True)
        reg_feature, reg_omega = self.td_reg(feat_stack, return_weights=True)
        spatial_logit = self.cls_spatial(feat_stack)
        spatial_weight = 0.5 + torch.sigmoid(spatial_logit)
        cls_feature = cls_feature * spatial_weight

        if not return_stats:
            return cls_feature, reg_feature
        return cls_feature, reg_feature, {
            "cls_omega": cls_omega,
            "reg_omega": reg_omega,
            "spatial_weight": spatial_weight,
        }


class TaskDecompDetectV2(Detect):
    """H2 Detect head with scale-local bases, task decomposition, and CLS-only spatial calibration."""

    def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple = ()):
        if len(ch) != 3:
            raise ValueError(f"TaskDecompDetectV2 expects three inputs [P3, P4, P5], got {ch}.")
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        self.task_blocks = nn.ModuleList(TaskFeatureBlock(c) for c in ch)
        self.la_down_rate = 16
        self.record_task_stats = False
        self.last_task_stats = None

    @staticmethod
    def _summary(value: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return detached scalar diagnostics for one task statistic tensor."""
        value = value.detach()
        return {
            "mean": value.mean(),
            "std": value.std(unbiased=False),
            "min": value.min(),
            "max": value.max(),
        }

    @torch.no_grad()
    def _record_task_stats(self, details: list[dict[str, torch.Tensor]]) -> None:
        """Cache per-scale omega and classification spatial-weight diagnostics when enabled."""
        self.last_task_stats = tuple(
            {
                "cls_omega1": self._summary(detail["cls_omega"][:, 0:1]),
                "cls_omega2": self._summary(detail["cls_omega"][:, 1:2]),
                "reg_omega1": self._summary(detail["reg_omega"][:, 0:1]),
                "reg_omega2": self._summary(detail["reg_omega"][:, 1:2]),
                "mean_abs_difference": (detail["cls_omega"] - detail["reg_omega"]).abs().mean().detach(),
                "spatial_weight": self._summary(detail["spatial_weight"]),
            }
            for detail in details
        )

    def decompose_features(
        self, x: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[dict[str, torch.Tensor]] | None]:
        """Generate independent task features for P3/P4/P5 without cross-scale interaction."""
        if len(x) != self.nl:
            raise ValueError(f"TaskDecompDetectV2 expects {self.nl} feature maps, got {len(x)}.")
        outputs = [block(feature, return_stats=self.record_task_stats) for block, feature in zip(self.task_blocks, x)]
        if self.record_task_stats:
            cls_features, reg_features, details = zip(*outputs)
            return list(cls_features), list(reg_features), list(details)
        cls_features, reg_features = zip(*outputs)
        return list(cls_features), list(reg_features), None

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module = None, cls_head: torch.nn.Module = None
    ) -> dict[str, torch.Tensor]:
        """Apply H2 task decomposition before the unchanged YOLO regression/classification branches."""
        if box_head is None or cls_head is None:  # preserve fused inference behavior
            return dict()

        cls_features, reg_features, details = self.decompose_features(x)
        if details is not None:
            self._record_task_stats(details)
        bs = x[0].shape[0]
        boxes = torch.cat(
            [box_head[i](reg_features[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1
        )
        scores = torch.cat([cls_head[i](cls_features[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
        return dict(boxes=boxes, scores=scores, feats=x)


class _NormalizedBoundedTaskDecomposition(nn.Module):
    """Mix two local bases with positive sample-dependent weights normalized to sum to two."""

    def __init__(self, channels: int, la_down_rate: int = 16):
        super().__init__()
        if la_down_rate != 16:
            raise ValueError(f"Experiment H2.1 fixes la_down_rate=16, got {la_down_rate}.")
        hidden = max(2 * channels // la_down_rate, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.weight_generator = nn.Sequential(
            nn.Conv2d(2 * channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2, 1),
        )
        self.proj1 = nn.Conv2d(channels, channels, 1, bias=False)
        self.proj2 = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

        # Equal unit weights at initialization prevent both bases from collapsing while keeping their total scale fixed.
        nn.init.zeros_(self.weight_generator[-1].weight)
        nn.init.zeros_(self.weight_generator[-1].bias)

    def forward(
        self, basis1: torch.Tensor, basis2: torch.Tensor, return_weights: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Return the mixed task feature and optionally the normalized bounded basis weights."""
        stacked = torch.cat((basis1, basis2), dim=1)
        logits = self.weight_generator(self.pool(stacked))
        bounded = 1.0 + 0.5 * torch.tanh(logits)
        omega = 2.0 * bounded / (bounded.sum(dim=1, keepdim=True) + 1e-6)
        feature = omega[:, 0:1] * self.proj1(basis1) + omega[:, 1:2] * self.proj2(basis2)
        feature = self.act(self.bn(feature))
        return (feature, omega) if return_weights else feature


class _TaskFeatureBlockV21(nn.Module):
    """H2.1 task block with a shared first basis and task-specific depthwise second bases."""

    def __init__(self, channels: int):
        super().__init__()
        self.shared_b1 = Conv(channels, channels, 3, 1)
        self.b2_cls = DWConv(channels, channels, 3, 1)
        self.b2_reg = DWConv(channels, channels, 3, 1)
        self.td_cls = _NormalizedBoundedTaskDecomposition(channels)
        self.td_reg = _NormalizedBoundedTaskDecomposition(channels)

        spatial_hidden = max(channels // 2, 16)
        self.cls_spatial = nn.Sequential(
            nn.Conv2d(2 * channels, spatial_hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(spatial_hidden, 1, 3, padding=1),
        )
        nn.init.normal_(self.cls_spatial[-1].weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.cls_spatial[-1].bias)

    def forward(
        self, feature: torch.Tensor, return_stats: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Return independent classification/regression features for one scale."""
        basis1 = self.shared_b1(feature)
        basis2_cls = self.b2_cls(basis1)
        basis2_reg = self.b2_reg(basis1)
        cls_feature, cls_omega = self.td_cls(basis1, basis2_cls, return_weights=True)
        reg_feature, reg_omega = self.td_reg(basis1, basis2_reg, return_weights=True)

        cls_stacked = torch.cat((basis1, basis2_cls), dim=1)
        spatial_weight = 0.5 + torch.sigmoid(self.cls_spatial(cls_stacked))
        cls_feature = cls_feature * spatial_weight

        if not return_stats:
            return cls_feature, reg_feature
        return cls_feature, reg_feature, {
            "cls_omega": cls_omega,
            "reg_omega": reg_omega,
            "spatial_weight": spatial_weight,
        }


class TaskDecompDetectV21(Detect):
    """H2.1 Detect head applying normalized partial-sharing task decomposition only to P3/P4."""

    def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple = ()):
        if len(ch) != 3:
            raise ValueError(f"TaskDecompDetectV21 expects three inputs [P3, P4, P5], got {ch}.")
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        # P5 intentionally has no H2.1 module and follows the original Detect path exactly.
        self.task_blocks = nn.ModuleList(_TaskFeatureBlockV21(c) for c in ch[:2])
        self.la_down_rate = 16
        self.record_task_stats = False
        self.last_task_stats = None

    @staticmethod
    def _summary(value: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return detached scalar statistics."""
        value = value.detach()
        return {
            "mean": value.mean(),
            "std": value.std(unbiased=False),
            "min": value.min(),
            "max": value.max(),
        }

    @torch.no_grad()
    def _record_task_stats(self, details: list[dict[str, torch.Tensor]]) -> None:
        """Cache H2.1 omega and classification spatial diagnostics for P3/P4."""
        self.last_task_stats = tuple(
            {
                "cls_omega1": self._summary(detail["cls_omega"][:, 0:1]),
                "cls_omega2": self._summary(detail["cls_omega"][:, 1:2]),
                "reg_omega1": self._summary(detail["reg_omega"][:, 0:1]),
                "reg_omega2": self._summary(detail["reg_omega"][:, 1:2]),
                "cls_omega_sum_error": (detail["cls_omega"].sum(dim=1) - 2.0).abs().max().detach(),
                "reg_omega_sum_error": (detail["reg_omega"].sum(dim=1) - 2.0).abs().max().detach(),
                "cls_mean_abs_basis_difference": (
                    detail["cls_omega"][:, 0:1] - detail["cls_omega"][:, 1:2]
                ).abs().mean().detach(),
                "reg_mean_abs_basis_difference": (
                    detail["reg_omega"][:, 0:1] - detail["reg_omega"][:, 1:2]
                ).abs().mean().detach(),
                "mean_abs_cls_reg_omega_difference": (
                    detail["cls_omega"] - detail["reg_omega"]
                ).abs().mean().detach(),
                "spatial_weight": self._summary(detail["spatial_weight"]),
            }
            for detail in details
        )

    def decompose_features(
        self, x: list[torch.Tensor]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[dict[str, torch.Tensor]] | None]:
        """Apply H2.1 to P3/P4 and pass P5 through unchanged."""
        if len(x) != self.nl:
            raise ValueError(f"TaskDecompDetectV21 expects {self.nl} feature maps, got {len(x)}.")
        outputs = [
            block(feature, return_stats=self.record_task_stats) for block, feature in zip(self.task_blocks, x[:2])
        ]
        if self.record_task_stats:
            cls_features, reg_features, details = zip(*outputs)
            return [*cls_features, x[2]], [*reg_features, x[2]], list(details)
        cls_features, reg_features = zip(*outputs)
        return [*cls_features, x[2]], [*reg_features, x[2]], None

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module = None, cls_head: torch.nn.Module = None
    ) -> dict[str, torch.Tensor]:
        """Run H2.1 P3/P4 features and the untouched P5 feature through the original prediction branches."""
        if box_head is None or cls_head is None:
            return dict()
        cls_features, reg_features, details = self.decompose_features(x)
        if details is not None:
            self._record_task_stats(details)
        bs = x[0].shape[0]
        boxes = torch.cat(
            [box_head[i](reg_features[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1
        )
        scores = torch.cat([cls_head[i](cls_features[i]).view(bs, self.nc, -1) for i in range(self.nl)], dim=-1)
        return dict(boxes=boxes, scores=scores, feats=x)


class _TaskFeatureBlockP3Cls(nn.Module):
    """P3-only classification task decomposition used by H3."""

    def __init__(self, channels: int):
        super().__init__()
        self.shared_b1 = Conv(channels, channels, 3, 1)
        self.b2_cls = DWConv(channels, channels, 3, 1)
        self.td_cls = _NormalizedBoundedTaskDecomposition(channels)

        spatial_hidden = max(channels // 2, 16)
        self.cls_spatial = nn.Sequential(
            nn.Conv2d(2 * channels, spatial_hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(spatial_hidden, 1, 3, padding=1),
        )
        nn.init.zeros_(self.cls_spatial[-1].weight)
        nn.init.zeros_(self.cls_spatial[-1].bias)

    def forward(
        self, feature: torch.Tensor, return_stats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Build only the classification feature for one P3 input."""
        basis1 = self.shared_b1(feature)
        basis2_cls = self.b2_cls(basis1)
        cls_feature, cls_omega = self.td_cls(basis1, basis2_cls, return_weights=True)

        cls_stacked = torch.cat((basis1, basis2_cls), dim=1)
        spatial_logits = self.cls_spatial(cls_stacked)
        spatial_weight = 1.0 + 0.25 * torch.tanh(spatial_logits)
        spatial_weight = spatial_weight / (
            spatial_weight.mean(dim=(2, 3), keepdim=True) + 1e-6
        )
        cls_feature = cls_feature * spatial_weight

        if not return_stats:
            return cls_feature
        return cls_feature, {
            "cls_omega": cls_omega,
            "spatial_weight": spatial_weight,
        }


class TaskDecompDetectP3Cls(Detect):
    """H3 Detect head: P3 classification-only task decomposition."""

    def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple = ()):
        if len(ch) != 3:
            raise ValueError(f"TaskDecompDetectP3Cls expects three inputs [P3, P4, P5], got {ch}.")
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        # Only P3 classification is changed. P3 regression and all P4/P5 paths stay original.
        self.p3_cls_block = _TaskFeatureBlockP3Cls(ch[0])
        self.record_task_stats = False
        self.last_task_stats = None
        self._last_spatial_weight = None

    @staticmethod
    def _summary(value: torch.Tensor) -> dict[str, torch.Tensor]:
        value = value.detach()
        return {
            "mean": value.mean(),
            "std": value.std(unbiased=False),
            "min": value.min(),
            "max": value.max(),
        }

    @torch.no_grad()
    def _record_task_stats(self, detail: dict[str, torch.Tensor]) -> None:
        """Cache P3 classification omega and spatial calibration diagnostics."""
        omega = detail["cls_omega"]
        self._last_spatial_weight = detail["spatial_weight"].detach()
        self.last_task_stats = {
            "cls_omega1": self._summary(omega[:, 0:1]),
            "cls_omega2": self._summary(omega[:, 1:2]),
            "cls_omega_sum_error": (omega.sum(dim=1) - 2.0).abs().max().detach(),
            "cls_mean_abs_basis_difference": (omega[:, 0:1] - omega[:, 1:2]).abs().mean().detach(),
            "spatial_weight": self._summary(detail["spatial_weight"]),
        }

    @torch.no_grad()
    def update_region_stats(self, batch: dict[str, torch.Tensor]) -> None:
        """Add optional GT/background P3 spatial-weight statistics to ``last_task_stats``.

        ``batch`` uses normalized ``xywh`` boxes, as in the detection loss. This method is diagnostic-only and
        does not participate in the loss or gradient computation. DUO class ids are 0=holothurian and 2=scallop.
        It is called by ``DetectionModel.loss`` only when ``record_task_stats`` is enabled.
        """
        if self._last_spatial_weight is None or self.last_task_stats is None:
            return
        if "batch_idx" not in batch or "bboxes" not in batch or "cls" not in batch:
            return

        weight = self._last_spatial_weight[:, 0].float()
        batch_size, feat_h, feat_w = weight.shape
        device = weight.device
        batch_idx = batch["batch_idx"].to(device=device).long().view(-1)
        bboxes = batch["bboxes"].to(device=device, dtype=torch.float32).view(-1, 4)
        classes = batch["cls"].to(device=device).long().view(-1)

        inside = torch.zeros((batch_size, feat_h, feat_w), dtype=torch.bool, device=device)
        scallop = torch.zeros_like(inside)
        holothurian = torch.zeros_like(inside)
        for target_idx in range(bboxes.shape[0]):
            image_idx = int(batch_idx[target_idx].item())
            if image_idx < 0 or image_idx >= batch_size:
                continue
            x, y, w, h = bboxes[target_idx]
            x1 = int(torch.floor((x - w / 2) * feat_w).clamp(0, feat_w - 1).item())
            y1 = int(torch.floor((y - h / 2) * feat_h).clamp(0, feat_h - 1).item())
            x2 = int(torch.ceil((x + w / 2) * feat_w).clamp(1, feat_w).item())
            y2 = int(torch.ceil((y + h / 2) * feat_h).clamp(1, feat_h).item())
            if x2 <= x1 or y2 <= y1:
                continue
            inside[image_idx, y1:y2, x1:x2] = True
            if classes[target_idx] == 2:
                scallop[image_idx, y1:y2, x1:x2] = True
            elif classes[target_idx] == 0:
                holothurian[image_idx, y1:y2, x1:x2] = True

        def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            selected = values[mask]
            return selected.mean() if selected.numel() else values.new_tensor(float("nan"))

        self.last_task_stats.update(
            {
                "gt_region_mean_weight": _masked_mean(weight, inside),
                "bg_region_mean_weight": _masked_mean(weight, ~inside),
                "scallop_gt_region_mean_weight": _masked_mean(weight, scallop),
                "holothurian_gt_region_mean_weight": _masked_mean(weight, holothurian),
            }
        )

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module = None, cls_head: torch.nn.Module = None
    ) -> dict[str, torch.Tensor]:
        """Apply H3 only to P3 classification before the unchanged prediction branches."""
        if box_head is None or cls_head is None:  # preserve fused inference behavior
            return dict()
        if len(x) != self.nl:
            raise ValueError(f"TaskDecompDetectP3Cls expects {self.nl} feature maps, got {len(x)}.")

        if self.record_task_stats:
            cls_p3, detail = self.p3_cls_block(x[0], return_stats=True)
            self._record_task_stats(detail)
        else:
            self._last_spatial_weight = None
            cls_p3 = self.p3_cls_block(x[0])

        bs = x[0].shape[0]
        boxes = torch.cat(
            [box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1
        )
        scores = torch.cat(
            [
                cls_head[0](cls_p3).view(bs, self.nc, -1),
                cls_head[1](x[1]).view(bs, self.nc, -1),
                cls_head[2](x[2]).view(bs, self.nc, -1),
            ],
            dim=-1,
        )
        return dict(boxes=boxes, scores=scores, feats=x)


class Segment(Detect):
    """YOLO Segment head for segmentation models.

    This class extends the Detect head to include mask prediction capabilities for instance segmentation tasks.

    Attributes:
        nm (int): Number of masks.
        npr (int): Number of protos.
        proto (Proto): Prototype generation module.
        cv4 (nn.ModuleList): Convolution layers for mask coefficients.

    Methods:
        forward: Return model outputs and mask coefficients.

    Examples:
        Create a segmentation head
        >>> segment = Segment(nc=80, nm=32, npr=256, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = segment(x)
    """

    def __init__(self, nc: int = 80, nm: int = 32, npr: int = 256, reg_max=16, end2end=False, ch: tuple = ()):
        """Initialize the YOLO model attributes such as the number of masks, prototypes, and the convolution layers.

        Args:
            nc (int): Number of classes.
            nm (int): Number of masks.
            npr (int): Number of protos.
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, reg_max, end2end, ch)
        self.nm = nm  # number of masks
        self.npr = npr  # number of protos
        self.proto = Proto(ch[0], self.npr, self.nm)  # protos

        c4 = max(ch[0] // 4, self.nm)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nm, 1)) for x in ch)
        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)

    @property
    def one2many(self):
        """Returns the one-to-many head components, here for backward compatibility."""
        return dict(box_head=self.cv2, cls_head=self.cv3, mask_head=self.cv4)

    @property
    def one2one(self):
        """Returns the one-to-one head components."""
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3, mask_head=self.one2one_cv4)

    def forward(self, x: list[torch.Tensor]) -> tuple | list[torch.Tensor] | dict[str, torch.Tensor]:
        """Return model outputs and mask coefficients if training, otherwise return outputs and mask coefficients."""
        outputs = super().forward(x)
        preds = outputs[1] if isinstance(outputs, tuple) else outputs
        proto = self.proto(x[0])  # mask protos
        if isinstance(preds, dict):  # training and validating during training
            if self.end2end:
                preds["one2many"]["proto"] = proto
                preds["one2one"]["proto"] = proto.detach()
            else:
                preds["proto"] = proto
        if self.training:
            return preds
        return (outputs, proto) if self.export else ((outputs[0], proto), preds)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode predicted bounding boxes and class probabilities, concatenated with mask coefficients."""
        preds = super()._inference(x)
        return torch.cat([preds, x["mask_coefficient"]], dim=1)

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module, cls_head: torch.nn.Module, mask_head: torch.nn.Module
    ) -> dict[str, torch.Tensor]:
        """Concatenates and returns predicted bounding boxes, class probabilities, and mask coefficients."""
        preds = super().forward_head(x, box_head, cls_head)
        if mask_head is not None:
            bs = x[0].shape[0]  # batch size
            preds["mask_coefficient"] = torch.cat([mask_head[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2)
        return preds

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        """Post-process YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc + nm) with last dimension
                format [x1, y1, x2, y2, class_probs, mask_coefficient].

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6 + nm) and last
                dimension format [x1, y1, x2, y2, max_class_prob, class_index, mask_coefficient].
        """
        boxes, scores, mask_coefficient = preds.split([4, self.nc, self.nm], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        mask_coefficient = mask_coefficient.gather(dim=1, index=idx.repeat(1, 1, self.nm))
        return torch.cat([boxes, scores, conf, mask_coefficient], dim=-1)

    def fuse(self) -> None:
        """Remove the one2many head for inference optimization."""
        self.cv2 = self.cv3 = self.cv4 = None


class Segment26(Segment):
    """YOLO26 Segment head for segmentation models.

    This class extends the Segment head with Proto26 for mask prediction in instance segmentation tasks.

    Attributes:
        nm (int): Number of masks.
        npr (int): Number of protos.
        proto (Proto26): Prototype generation module.
        cv4 (nn.ModuleList): Convolution layers for mask coefficients.

    Methods:
        forward: Return model outputs and mask coefficients.

    Examples:
        Create a segmentation head
        >>> segment = Segment26(nc=80, nm=32, npr=256, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = segment(x)
    """

    def __init__(self, nc: int = 80, nm: int = 32, npr: int = 256, reg_max=16, end2end=False, ch: tuple = ()):
        """Initialize the YOLO model attributes such as the number of masks, prototypes, and the convolution layers.

        Args:
            nc (int): Number of classes.
            nm (int): Number of masks.
            npr (int): Number of protos.
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, nm, npr, reg_max, end2end, ch)
        self.proto = Proto26(ch, self.npr, self.nm, nc)  # protos

    def forward(self, x: list[torch.Tensor]) -> tuple | list[torch.Tensor] | dict[str, torch.Tensor]:
        """Return model outputs and mask coefficients if training, otherwise return outputs and mask coefficients."""
        outputs = Detect.forward(self, x)
        preds = outputs[1] if isinstance(outputs, tuple) else outputs
        proto = self.proto(x)  # mask protos
        if isinstance(preds, dict):  # training and validating during training
            if self.end2end:
                preds["one2many"]["proto"] = proto
                preds["one2one"]["proto"] = (
                    tuple(p.detach() for p in proto) if isinstance(proto, tuple) else proto.detach()
                )
            else:
                preds["proto"] = proto
        if self.training:
            return preds
        return (outputs, proto) if self.export else ((outputs[0], proto), preds)

    def fuse(self) -> None:
        """Remove the one2many head and extra part of proto module for inference optimization."""
        super().fuse()
        if hasattr(self.proto, "fuse"):
            self.proto.fuse()


class OBB(Detect):
    """YOLO OBB detection head for detection with rotation models.

    This class extends the Detect head to include oriented bounding box prediction with rotation angles.

    Attributes:
        ne (int): Number of extra parameters.
        cv4 (nn.ModuleList): Convolution layers for angle prediction.
        angle (torch.Tensor): Predicted rotation angles.

    Methods:
        forward: Concatenate and return predicted bounding boxes and class probabilities.
        decode_bboxes: Decode rotated bounding boxes.

    Examples:
        Create an OBB detection head
        >>> obb = OBB(nc=80, ne=1, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = obb(x)
    """

    def __init__(self, nc: int = 80, ne: int = 1, reg_max=16, end2end=False, ch: tuple = ()):
        """Initialize OBB with number of classes `nc` and layer channels `ch`.

        Args:
            nc (int): Number of classes.
            ne (int): Number of extra parameters.
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, reg_max, end2end, ch)
        self.ne = ne  # number of extra parameters

        c4 = max(ch[0] // 4, self.ne)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.ne, 1)) for x in ch)
        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)

    @property
    def one2many(self):
        """Returns the one-to-many head components, here for backward compatibility."""
        return dict(box_head=self.cv2, cls_head=self.cv3, angle_head=self.cv4)

    @property
    def one2one(self):
        """Returns the one-to-one head components."""
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3, angle_head=self.one2one_cv4)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode predicted bounding boxes and class probabilities, concatenated with rotation angles."""
        # For decode_bboxes convenience
        self.angle = x["angle"]
        preds = super()._inference(x)
        return torch.cat([preds, x["angle"]], dim=1)

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module, cls_head: torch.nn.Module, angle_head: torch.nn.Module
    ) -> dict[str, torch.Tensor]:
        """Concatenates and returns predicted bounding boxes, class probabilities, and angles."""
        preds = super().forward_head(x, box_head, cls_head)
        if angle_head is not None:
            bs = x[0].shape[0]  # batch size
            angle = torch.cat(
                [angle_head[i](x[i]).view(bs, self.ne, -1) for i in range(self.nl)], 2
            )  # OBB theta logits
            angle = (angle.sigmoid() - 0.25) * math.pi  # [-pi/4, 3pi/4]
            preds["angle"] = angle
        return preds

    def decode_bboxes(self, bboxes: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """Decode rotated bounding boxes."""
        return dist2rbox(bboxes, self.angle, anchors, dim=1)

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        """Post-process YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc + ne) with last dimension
                format [x, y, w, h, class_probs, angle].

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 7) and last
                dimension format [x, y, w, h, max_class_prob, class_index, angle].
        """
        boxes, scores, angle = preds.split([4, self.nc, self.ne], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        angle = angle.gather(dim=1, index=idx.repeat(1, 1, self.ne))
        return torch.cat([boxes, scores, conf, angle], dim=-1)

    def fuse(self) -> None:
        """Remove the one2many head for inference optimization."""
        self.cv2 = self.cv3 = self.cv4 = None


class OBB26(OBB):
    """YOLO26 OBB detection head for detection with rotation models. This class extends the OBB head with modified angle
    processing that outputs raw angle predictions without sigmoid transformation, compared to the original
    OBB class.

    Attributes:
        ne (int): Number of extra parameters.
        cv4 (nn.ModuleList): Convolution layers for angle prediction.
        angle (torch.Tensor): Predicted rotation angles.

    Methods:
        forward_head: Concatenate and return predicted bounding boxes, class probabilities, and raw angles.

    Examples:
        Create an OBB26 detection head
        >>> obb26 = OBB26(nc=80, ne=1, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = obb26(x)
    """

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module, cls_head: torch.nn.Module, angle_head: torch.nn.Module
    ) -> dict[str, torch.Tensor]:
        """Concatenates and returns predicted bounding boxes, class probabilities, and raw angles."""
        preds = Detect.forward_head(self, x, box_head, cls_head)
        if angle_head is not None:
            bs = x[0].shape[0]  # batch size
            angle = torch.cat(
                [angle_head[i](x[i]).view(bs, self.ne, -1) for i in range(self.nl)], 2
            )  # OBB theta logits (raw output without sigmoid transformation)
            preds["angle"] = angle
        return preds


class Pose(Detect):
    """YOLO Pose head for keypoints models.

    This class extends the Detect head to include keypoint prediction capabilities for pose estimation tasks.

    Attributes:
        kpt_shape (tuple): Number of keypoints and dimensions (2 for x,y or 3 for x,y,visible).
        nk (int): Total number of keypoint values.
        cv4 (nn.ModuleList): Convolution layers for keypoint prediction.

    Methods:
        forward: Perform forward pass through YOLO model and return predictions.
        kpts_decode: Decode keypoints from predictions.

    Examples:
        Create a pose detection head
        >>> pose = Pose(nc=80, kpt_shape=(17, 3), ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = pose(x)
    """

    def __init__(self, nc: int = 80, kpt_shape: tuple = (17, 3), reg_max=16, end2end=False, ch: tuple = ()):
        """Initialize YOLO network with default parameters and Convolutional Layers.

        Args:
            nc (int): Number of classes.
            kpt_shape (tuple): Number of keypoints, number of dims (2 for x,y or 3 for x,y,visible).
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, reg_max, end2end, ch)
        self.kpt_shape = kpt_shape  # number of keypoints, number of dims (2 for x,y or 3 for x,y,visible)
        self.nk = kpt_shape[0] * kpt_shape[1]  # number of keypoints total

        c4 = max(ch[0] // 4, self.nk)
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3), nn.Conv2d(c4, self.nk, 1)) for x in ch)
        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)

    @property
    def one2many(self):
        """Returns the one-to-many head components, here for backward compatibility."""
        return dict(box_head=self.cv2, cls_head=self.cv3, pose_head=self.cv4)

    @property
    def one2one(self):
        """Returns the one-to-one head components."""
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3, pose_head=self.one2one_cv4)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode predicted bounding boxes and class probabilities, concatenated with keypoints."""
        preds = super()._inference(x)
        return torch.cat([preds, self.kpts_decode(x["kpts"])], dim=1)

    def forward_head(
        self, x: list[torch.Tensor], box_head: torch.nn.Module, cls_head: torch.nn.Module, pose_head: torch.nn.Module
    ) -> dict[str, torch.Tensor]:
        """Concatenates and returns predicted bounding boxes, class probabilities, and keypoints."""
        preds = super().forward_head(x, box_head, cls_head)
        if pose_head is not None:
            bs = x[0].shape[0]  # batch size
            preds["kpts"] = torch.cat([pose_head[i](x[i]).view(bs, self.nk, -1) for i in range(self.nl)], 2)
        return preds

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        """Post-process YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc + nk) with last dimension
                format [x1, y1, x2, y2, class_probs, keypoints].

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6 + self.nk) and
                last dimension format [x1, y1, x2, y2, max_class_prob, class_index, keypoints].
        """
        boxes, scores, kpts = preds.split([4, self.nc, self.nk], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        kpts = kpts.gather(dim=1, index=idx.repeat(1, 1, self.nk))
        return torch.cat([boxes, scores, conf, kpts], dim=-1)

    def fuse(self) -> None:
        """Remove the one2many head for inference optimization."""
        self.cv2 = self.cv3 = self.cv4 = None

    def kpts_decode(self, kpts: torch.Tensor) -> torch.Tensor:
        """Decode keypoints from predictions."""
        ndim = self.kpt_shape[1]
        bs = kpts.shape[0]
        if self.export:
            y = kpts.view(bs, *self.kpt_shape, -1)
            a = (y[:, :, :2] * 2.0 + (self.anchors - 0.5)) * self.strides
            if ndim == 3:
                a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
            return a.view(bs, self.nk, -1)
        else:
            y = kpts.clone()
            if ndim == 3:
                if NOT_MACOS14:
                    y[:, 2::ndim].sigmoid_()
                else:  # Apple macOS14 MPS bug https://github.com/ultralytics/ultralytics/pull/21878
                    y[:, 2::ndim] = y[:, 2::ndim].sigmoid()
            y[:, 0::ndim] = (y[:, 0::ndim] * 2.0 + (self.anchors[0] - 0.5)) * self.strides
            y[:, 1::ndim] = (y[:, 1::ndim] * 2.0 + (self.anchors[1] - 0.5)) * self.strides
            return y


class Pose26(Pose):
    """YOLO26 Pose head for keypoints models.

    This class extends the Pose head with normalizing flow for keypoint prediction in pose estimation tasks.

    Attributes:
        kpt_shape (tuple): Number of keypoints and dimensions (2 for x,y or 3 for x,y,visible).
        nk (int): Total number of keypoint values.
        cv4 (nn.ModuleList): Convolution layers for keypoint prediction.

    Methods:
        forward: Perform forward pass through YOLO model and return predictions.
        kpts_decode: Decode keypoints from predictions.

    Examples:
        Create a pose detection head
        >>> pose = Pose26(nc=80, kpt_shape=(17, 3), ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = pose(x)
    """

    def __init__(self, nc: int = 80, kpt_shape: tuple = (17, 3), reg_max=16, end2end=False, ch: tuple = ()):
        """Initialize YOLO network with default parameters and Convolutional Layers.

        Args:
            nc (int): Number of classes.
            kpt_shape (tuple): Number of keypoints, number of dims (2 for x,y or 3 for x,y,visible).
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, kpt_shape, reg_max, end2end, ch)
        self.flow_model = RealNVP()

        c4 = max(ch[0] // 4, kpt_shape[0] * (kpt_shape[1] + 2))
        self.cv4 = nn.ModuleList(nn.Sequential(Conv(x, c4, 3), Conv(c4, c4, 3)) for x in ch)

        self.cv4_kpts = nn.ModuleList(nn.Conv2d(c4, self.nk, 1) for _ in ch)
        self.nk_sigma = kpt_shape[0] * 2  # sigma_x, sigma_y for each keypoint
        self.cv4_sigma = nn.ModuleList(nn.Conv2d(c4, self.nk_sigma, 1) for _ in ch)

        if end2end:
            self.one2one_cv4 = copy.deepcopy(self.cv4)
            self.one2one_cv4_kpts = copy.deepcopy(self.cv4_kpts)
            self.one2one_cv4_sigma = copy.deepcopy(self.cv4_sigma)

    @property
    def one2many(self):
        """Returns the one-to-many head components, here for backward compatibility."""
        return dict(
            box_head=self.cv2,
            cls_head=self.cv3,
            pose_head=self.cv4,
            kpts_head=self.cv4_kpts,
            kpts_sigma_head=self.cv4_sigma,
        )

    @property
    def one2one(self):
        """Returns the one-to-one head components."""
        return dict(
            box_head=self.one2one_cv2,
            cls_head=self.one2one_cv3,
            pose_head=self.one2one_cv4,
            kpts_head=self.one2one_cv4_kpts,
            kpts_sigma_head=self.one2one_cv4_sigma,
        )

    def forward_head(
        self,
        x: list[torch.Tensor],
        box_head: torch.nn.Module,
        cls_head: torch.nn.Module,
        pose_head: torch.nn.Module,
        kpts_head: torch.nn.Module,
        kpts_sigma_head: torch.nn.Module,
    ) -> dict[str, torch.Tensor]:
        """Concatenates and returns predicted bounding boxes, class probabilities, and keypoints."""
        preds = Detect.forward_head(self, x, box_head, cls_head)
        if pose_head is not None:
            bs = x[0].shape[0]  # batch size
            features = [pose_head[i](x[i]) for i in range(self.nl)]
            preds["kpts"] = torch.cat([kpts_head[i](features[i]).view(bs, self.nk, -1) for i in range(self.nl)], 2)
            if self.training:
                preds["kpts_sigma"] = torch.cat(
                    [kpts_sigma_head[i](features[i]).view(bs, self.nk_sigma, -1) for i in range(self.nl)], 2
                )
        return preds

    def fuse(self) -> None:
        """Remove the one2many head for inference optimization."""
        super().fuse()
        self.cv4_kpts = self.cv4_sigma = self.flow_model = self.one2one_cv4_sigma = None

    def kpts_decode(self, kpts: torch.Tensor) -> torch.Tensor:
        """Decode keypoints from predictions."""
        ndim = self.kpt_shape[1]
        bs = kpts.shape[0]
        if self.export:
            y = kpts.view(bs, *self.kpt_shape, -1)
            # NCNN fix
            a = (y[:, :, :2] + self.anchors) * self.strides
            if ndim == 3:
                a = torch.cat((a, y[:, :, 2:3].sigmoid()), 2)
            return a.view(bs, self.nk, -1)
        else:
            y = kpts.clone()
            if ndim == 3:
                if NOT_MACOS14:
                    y[:, 2::ndim].sigmoid_()
                else:  # Apple macOS14 MPS bug https://github.com/ultralytics/ultralytics/pull/21878
                    y[:, 2::ndim] = y[:, 2::ndim].sigmoid()
            y[:, 0::ndim] = (y[:, 0::ndim] + self.anchors[0]) * self.strides
            y[:, 1::ndim] = (y[:, 1::ndim] + self.anchors[1]) * self.strides
            return y


class Classify(nn.Module):
    """YOLO classification head, i.e. x(b,c1,20,20) to x(b,c2).

    This class implements a classification head that transforms feature maps into class predictions.

    Attributes:
        export (bool): Export mode flag.
        conv (Conv): Convolutional layer for feature transformation.
        pool (nn.AdaptiveAvgPool2d): Global average pooling layer.
        drop (nn.Dropout): Dropout layer for regularization.
        linear (nn.Linear): Linear layer for final classification.

    Methods:
        forward: Perform forward pass on input feature maps.

    Examples:
        Create a classification head
        >>> classify = Classify(c1=1024, c2=1000)
        >>> x = torch.randn(1, 1024, 20, 20)
        >>> output = classify(x)
    """

    export = False  # export mode

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p: int | None = None, g: int = 1):
        """Initialize YOLO classification head to transform input tensor from (b,c1,20,20) to (b,c2) shape.

        Args:
            c1 (int): Number of input channels.
            c2 (int): Number of output classes.
            k (int): Kernel size.
            s (int): Stride.
            p (int, optional): Padding.
            g (int): Groups.
        """
        super().__init__()
        c_ = 1280  # efficientnet_b0 size
        self.conv = Conv(c1, c_, k, s, p, g)
        self.pool = nn.AdaptiveAvgPool2d(1)  # to x(b,c_,1,1)
        self.drop = nn.Dropout(p=0.0, inplace=True)
        self.linear = nn.Linear(c_, c2)  # to x(b,c2)

    def forward(self, x: list[torch.Tensor] | torch.Tensor) -> torch.Tensor | tuple:
        """Perform forward pass on input feature maps."""
        if isinstance(x, list):
            x = torch.cat(x, 1)
        x = self.linear(self.drop(self.pool(self.conv(x)).flatten(1)))
        if self.training:
            return x
        y = x.softmax(1)  # get final output
        return y if self.export else (y, x)


class WorldDetect(Detect):
    """Head for integrating YOLO detection models with semantic understanding from text embeddings.

    This class extends the standard Detect head to incorporate text embeddings for enhanced semantic understanding in
    object detection tasks.

    Attributes:
        cv3 (nn.ModuleList): Convolution layers for embedding features.
        cv4 (nn.ModuleList): Contrastive head layers for text-vision alignment.

    Methods:
        forward: Concatenate and return predicted bounding boxes and class probabilities.
        bias_init: Initialize detection head biases.

    Examples:
        Create a WorldDetect head
        >>> world_detect = WorldDetect(nc=80, embed=512, with_bn=False, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> text = torch.randn(1, 80, 512)
        >>> outputs = world_detect(x, text)
    """

    def __init__(
        self,
        nc: int = 80,
        embed: int = 512,
        with_bn: bool = False,
        reg_max: int = 16,
        end2end: bool = False,
        ch: tuple = (),
    ):
        """Initialize YOLO detection layer with nc classes and layer channels ch.

        Args:
            nc (int): Number of classes.
            embed (int): Embedding dimension.
            with_bn (bool): Whether to use batch normalization in contrastive head.
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, reg_max=reg_max, end2end=end2end, ch=ch)
        c3 = max(ch[0], min(self.nc, 100))
        self.cv3 = nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, embed, 1)) for x in ch)
        self.cv4 = nn.ModuleList(BNContrastiveHead(embed) if with_bn else ContrastiveHead() for _ in ch)

    def forward(self, x: list[torch.Tensor], text: torch.Tensor) -> dict[str, torch.Tensor] | tuple:
        """Concatenate and return predicted bounding boxes and class probabilities."""
        feats = [xi.clone() for xi in x]  # save original features for anchor generation
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv4[i](self.cv3[i](x[i]), text)), 1)
        self.no = self.nc + self.reg_max * 4  # self.nc could be changed when inference with different texts
        bs = x[0].shape[0]
        x_cat = torch.cat([xi.view(bs, self.no, -1) for xi in x], 2)
        boxes, scores = x_cat.split((self.reg_max * 4, self.nc), 1)
        preds = dict(boxes=boxes, scores=scores, feats=feats)
        if self.training:
            return preds
        y = self._inference(preds)
        return y if self.export else (y, preds)

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        m = self  # self.model[-1]  # Detect() module
        # cf = torch.bincount(torch.tensor(np.concatenate(dataset.labels, 0)[:, 0]).long(), minlength=nc) + 1
        # ncf = math.log(0.6 / (m.nc - 0.999999)) if cf is None else torch.log(cf / cf.sum())  # nominal class frequency
        for a, b, s in zip(m.cv2, m.cv3, m.stride):  # from
            a[-1].bias.data[:] = 1.0  # box
            # b[-1].bias.data[:] = math.log(5 / m.nc / (640 / s) ** 2)  # cls (.01 objects, 80 classes, 640 img)


class LRPCHead(nn.Module):
    """Lightweight Region Proposal and Classification Head for efficient object detection.

    This head combines region proposal filtering with classification to enable efficient detection with dynamic
    vocabulary support.

    Attributes:
        vocab (nn.Module): Vocabulary/classification layer.
        pf (nn.Module): Proposal filter module.
        loc (nn.Module): Localization module.
        enabled (bool): Whether the head is enabled.

    Methods:
        conv2linear: Convert a 1x1 convolutional layer to a linear layer.
        forward: Process classification and localization features to generate detection proposals.

    Examples:
        Create an LRPC head
        >>> vocab = nn.Conv2d(256, 80, 1)
        >>> pf = nn.Conv2d(256, 1, 1)
        >>> loc = nn.Conv2d(256, 4, 1)
        >>> head = LRPCHead(vocab, pf, loc, enabled=True)
    """

    def __init__(self, vocab: nn.Module, pf: nn.Module, loc: nn.Module, enabled: bool = True):
        """Initialize LRPCHead with vocabulary, proposal filter, and localization components.

        Args:
            vocab (nn.Module): Vocabulary/classification module.
            pf (nn.Module): Proposal filter module.
            loc (nn.Module): Localization module.
            enabled (bool): Whether to enable the head functionality.
        """
        super().__init__()
        self.vocab = self.conv2linear(vocab) if enabled else vocab
        self.pf = pf
        self.loc = loc
        self.enabled = enabled

    @staticmethod
    def conv2linear(conv: nn.Conv2d) -> nn.Linear:
        """Convert a 1x1 convolutional layer to a linear layer."""
        assert isinstance(conv, nn.Conv2d) and conv.kernel_size == (1, 1)
        linear = nn.Linear(conv.in_channels, conv.out_channels)
        linear.weight.data = conv.weight.view(conv.out_channels, -1).data
        linear.bias.data = conv.bias.data
        return linear

    def forward(self, cls_feat: torch.Tensor, loc_feat: torch.Tensor, conf: float) -> tuple[tuple, torch.Tensor]:
        """Process classification and localization features to generate detection proposals."""
        if self.enabled:
            pf_score = self.pf(cls_feat)[0, 0].flatten(0)
            mask = pf_score.sigmoid() > conf
            cls_feat = cls_feat.flatten(2).transpose(-1, -2)
            cls_feat = self.vocab(cls_feat[:, mask] if conf else cls_feat * mask.unsqueeze(-1).int())
            return self.loc(loc_feat), cls_feat.transpose(-1, -2), mask
        else:
            cls_feat = self.vocab(cls_feat)
            loc_feat = self.loc(loc_feat)
            return (
                loc_feat,
                cls_feat.flatten(2),
                torch.ones(cls_feat.shape[2] * cls_feat.shape[3], device=cls_feat.device, dtype=torch.bool),
            )


class YOLOEDetect(Detect):
    """Head for integrating YOLO detection models with semantic understanding from text embeddings.

    This class extends the standard Detect head to support text-guided detection with enhanced semantic understanding
    through text embeddings and visual prompt embeddings.

    Attributes:
        is_fused (bool): Whether the model is fused for inference.
        cv3 (nn.ModuleList): Convolution layers for embedding features.
        cv4 (nn.ModuleList): Contrastive head layers for text-vision alignment.
        reprta (Residual): Residual block for text prompt embeddings.
        savpe (SAVPE): Spatial-aware visual prompt embeddings module.
        embed (int): Embedding dimension.

    Methods:
        fuse: Fuse text features with model weights for efficient inference.
        get_tpe: Get text prompt embeddings with normalization.
        get_vpe: Get visual prompt embeddings with spatial awareness.
        forward_lrpc: Process features with fused text embeddings for prompt-free model.
        forward: Process features with class prompt embeddings to generate detections.
        bias_init: Initialize biases for detection heads.

    Examples:
        Create a YOLOEDetect head
        >>> yoloe_detect = YOLOEDetect(nc=80, embed=512, with_bn=True, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> cls_pe = torch.randn(1, 80, 512)
        >>> outputs = yoloe_detect(x, cls_pe)
    """

    is_fused = False

    def __init__(
        self, nc: int = 80, embed: int = 512, with_bn: bool = False, reg_max=16, end2end=False, ch: tuple = ()
    ):
        """Initialize YOLO detection layer with nc classes and layer channels ch.

        Args:
            nc (int): Number of classes.
            embed (int): Embedding dimension.
            with_bn (bool): Whether to use batch normalization in contrastive head.
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, reg_max, end2end, ch)
        c3 = max(ch[0], min(self.nc, 100))
        assert c3 <= embed
        assert with_bn
        self.cv3 = (
            nn.ModuleList(nn.Sequential(Conv(x, c3, 3), Conv(c3, c3, 3), nn.Conv2d(c3, embed, 1)) for x in ch)
            if self.legacy
            else nn.ModuleList(
                nn.Sequential(
                    nn.Sequential(DWConv(x, x, 3), Conv(x, c3, 1)),
                    nn.Sequential(DWConv(c3, c3, 3), Conv(c3, c3, 1)),
                    nn.Conv2d(c3, embed, 1),
                )
                for x in ch
            )
        )
        self.cv4 = nn.ModuleList(BNContrastiveHead(embed) if with_bn else ContrastiveHead() for _ in ch)
        if end2end:
            self.one2one_cv3 = copy.deepcopy(self.cv3)  # overwrite with new cv3
            self.one2one_cv4 = copy.deepcopy(self.cv4)

        self.reprta = Residual(SwiGLUFFN(embed, embed))
        self.savpe = SAVPE(ch, c3, embed)
        self.embed = embed

    @smart_inference_mode()
    def fuse(self, txt_feats: torch.Tensor = None):
        """Fuse text features with model weights for efficient inference."""
        if txt_feats is None:  # means eliminate one2many branch
            self.cv2 = self.cv3 = self.cv4 = None
            return
        if self.is_fused:
            return

        assert not self.training
        txt_feats = txt_feats.to(torch.float32).squeeze(0)
        if self.cv3 and self.cv4:
            self._fuse_tp(txt_feats, self.cv3, self.cv4)
        if self.end2end:
            self._fuse_tp(txt_feats, self.one2one_cv3, self.one2one_cv4)
        del self.reprta
        self.reprta = nn.Identity()
        self.is_fused = True

    def _fuse_tp(self, txt_feats: torch.Tensor, cls_head: torch.nn.Module, bn_head: torch.nn.Module) -> None:
        """Fuse text prompt embeddings with model weights for efficient inference."""
        for cls_h, bn_h in zip(cls_head, bn_head):
            assert isinstance(cls_h, nn.Sequential)
            assert isinstance(bn_h, BNContrastiveHead)
            conv = cls_h[-1]
            assert isinstance(conv, nn.Conv2d)
            logit_scale = bn_h.logit_scale
            bias = bn_h.bias
            norm = bn_h.norm

            t = txt_feats * logit_scale.exp()
            conv: nn.Conv2d = fuse_conv_and_bn(conv, norm)

            w = conv.weight.data.squeeze(-1).squeeze(-1)
            b = conv.bias.data

            w = t @ w
            b1 = (t @ b.reshape(-1).unsqueeze(-1)).squeeze(-1)
            b2 = torch.ones_like(b1) * bias

            conv = (
                nn.Conv2d(
                    conv.in_channels,
                    w.shape[0],
                    kernel_size=1,
                )
                .requires_grad_(False)
                .to(conv.weight.device)
            )

            conv.weight.data.copy_(w.unsqueeze(-1).unsqueeze(-1))
            conv.bias.data.copy_(b1 + b2)
            cls_h[-1] = conv

            bn_h.fuse()

    def get_tpe(self, tpe: torch.Tensor | None) -> torch.Tensor | None:
        """Get text prompt embeddings with normalization."""
        return None if tpe is None else F.normalize(self.reprta(tpe), dim=-1, p=2)

    def get_vpe(self, x: list[torch.Tensor], vpe: torch.Tensor) -> torch.Tensor:
        """Get visual prompt embeddings with spatial awareness."""
        if vpe.shape[1] == 0:  # no visual prompt embeddings
            return torch.zeros(x[0].shape[0], 0, self.embed, device=x[0].device)
        if vpe.ndim == 4:  # (B, N, H, W)
            vpe = self.savpe(x, vpe)
        assert vpe.ndim == 3  # (B, N, D)
        return vpe

    def forward(self, x: list[torch.Tensor]) -> torch.Tensor | tuple:
        """Process features with class prompt embeddings to generate detections."""
        if hasattr(self, "lrpc"):  # for prompt-free inference
            return self.forward_lrpc(x[:3])
        return super().forward(x)

    def forward_lrpc(self, x: list[torch.Tensor]) -> torch.Tensor | tuple:
        """Process features with fused text embeddings to generate detections for prompt-free model."""
        boxes, scores, index = [], [], []
        bs = x[0].shape[0]
        cv2 = self.cv2 if not self.end2end else self.one2one_cv2
        cv3 = self.cv3 if not self.end2end else self.one2one_cv3
        for i in range(self.nl):
            cls_feat = cv3[i](x[i])
            loc_feat = cv2[i](x[i])
            assert isinstance(self.lrpc[i], LRPCHead)
            box, score, idx = self.lrpc[i](
                cls_feat,
                loc_feat,
                0 if self.export and not self.dynamic else getattr(self, "conf", 0.001),
            )
            boxes.append(box.view(bs, self.reg_max * 4, -1))
            scores.append(score)
            index.append(idx)
        preds = dict(boxes=torch.cat(boxes, 2), scores=torch.cat(scores, 2), feats=x, index=torch.cat(index))
        y = self._inference(preds)
        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))
        return y if self.export else (y, preds)

    def _get_decode_boxes(self, x):
        """Decode predicted bounding boxes for inference."""
        dbox = super()._get_decode_boxes(x)
        if hasattr(self, "lrpc"):
            dbox = dbox if self.export and not self.dynamic else dbox[..., x["index"]]
        return dbox

    @property
    def one2many(self):
        """Returns the one-to-many head components, here for v3/v5/v8/v9/v11 backward compatibility."""
        return dict(box_head=self.cv2, cls_head=self.cv3, contrastive_head=self.cv4)

    @property
    def one2one(self):
        """Returns the one-to-one head components."""
        return dict(box_head=self.one2one_cv2, cls_head=self.one2one_cv3, contrastive_head=self.one2one_cv4)

    def forward_head(self, x, box_head, cls_head, contrastive_head):
        """Concatenates and returns predicted bounding boxes, class probabilities, and contrastive scores."""
        assert len(x) == 4, f"Expected 4 features including 3 feature maps and 1 text embeddings, but got {len(x)}."
        if box_head is None or cls_head is None:  # for fused inference
            return dict()
        bs = x[0].shape[0]  # batch size
        boxes = torch.cat([box_head[i](x[i]).view(bs, 4 * self.reg_max, -1) for i in range(self.nl)], dim=-1)
        self.nc = x[-1].shape[1]
        scores = torch.cat(
            [contrastive_head[i](cls_head[i](x[i]), x[-1]).reshape(bs, self.nc, -1) for i in range(self.nl)], dim=-1
        )
        self.no = self.nc + self.reg_max * 4  # self.nc could be changed when inference with different texts
        return dict(boxes=boxes, scores=scores, feats=x[:3])

    def bias_init(self):
        """Initialize Detect() biases, WARNING: requires stride availability."""
        for i, (a, b, c) in enumerate(
            zip(self.one2many["box_head"], self.one2many["cls_head"], self.one2many["contrastive_head"])
        ):
            a[-1].bias.data[:] = 2.0  # box
            b[-1].bias.data[:] = 0.0
            c.bias.data[:] = math.log(5 / self.nc / (640 / self.stride[i]) ** 2)
        if self.end2end:
            for i, (a, b, c) in enumerate(
                zip(self.one2one["box_head"], self.one2one["cls_head"], self.one2one["contrastive_head"])
            ):
                a[-1].bias.data[:] = 2.0  # box
                b[-1].bias.data[:] = 0.0
                c.bias.data[:] = math.log(5 / self.nc / (640 / self.stride[i]) ** 2)


class YOLOESegment(YOLOEDetect):
    """YOLO segmentation head with text embedding capabilities.

    This class extends YOLOEDetect to include mask prediction capabilities for instance segmentation tasks with
    text-guided semantic understanding.

    Attributes:
        nm (int): Number of masks.
        npr (int): Number of protos.
        proto (Proto): Prototype generation module.
        cv5 (nn.ModuleList): Convolution layers for mask coefficients.

    Methods:
        forward: Return model outputs and mask coefficients.

    Examples:
        Create a YOLOESegment head
        >>> yoloe_segment = YOLOESegment(nc=80, nm=32, npr=256, embed=512, with_bn=True, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> text = torch.randn(1, 80, 512)
        >>> outputs = yoloe_segment(x, text)
    """

    def __init__(
        self,
        nc: int = 80,
        nm: int = 32,
        npr: int = 256,
        embed: int = 512,
        with_bn: bool = False,
        reg_max=16,
        end2end=False,
        ch: tuple = (),
    ):
        """Initialize YOLOESegment with class count, mask parameters, and embedding dimensions.

        Args:
            nc (int): Number of classes.
            nm (int): Number of masks.
            npr (int): Number of protos.
            embed (int): Embedding dimension.
            with_bn (bool): Whether to use batch normalization in contrastive head.
            reg_max (int): Maximum number of DFL channels.
            end2end (bool): Whether to use end-to-end NMS-free detection.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, embed, with_bn, reg_max, end2end, ch)
        self.nm = nm
        self.npr = npr
        self.proto = Proto(ch[0], self.npr, self.nm)

        c5 = max(ch[0] // 4, self.nm)
        self.cv5 = nn.ModuleList(nn.Sequential(Conv(x, c5, 3), Conv(c5, c5, 3), nn.Conv2d(c5, self.nm, 1)) for x in ch)
        if end2end:
            self.one2one_cv5 = copy.deepcopy(self.cv5)

    @property
    def one2many(self):
        """Returns the one-to-many head components, here for v3/v5/v8/v9/v11 backward compatibility."""
        return dict(box_head=self.cv2, cls_head=self.cv3, mask_head=self.cv5, contrastive_head=self.cv4)

    @property
    def one2one(self):
        """Returns the one-to-one head components."""
        return dict(
            box_head=self.one2one_cv2,
            cls_head=self.one2one_cv3,
            mask_head=self.one2one_cv5,
            contrastive_head=self.one2one_cv4,
        )

    def forward_lrpc(self, x: list[torch.Tensor]) -> torch.Tensor | tuple:
        """Process features with fused text embeddings to generate detections for prompt-free model."""
        boxes, scores, index = [], [], []
        bs = x[0].shape[0]
        cv2 = self.cv2 if not self.end2end else self.one2one_cv2
        cv3 = self.cv3 if not self.end2end else self.one2one_cv3
        cv5 = self.cv5 if not self.end2end else self.one2one_cv5
        for i in range(self.nl):
            cls_feat = cv3[i](x[i])
            loc_feat = cv2[i](x[i])
            assert isinstance(self.lrpc[i], LRPCHead)
            box, score, idx = self.lrpc[i](
                cls_feat,
                loc_feat,
                0 if self.export and not self.dynamic else getattr(self, "conf", 0.001),
            )
            boxes.append(box.view(bs, self.reg_max * 4, -1))
            scores.append(score)
            index.append(idx)
        mc = torch.cat([cv5[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2)
        index = torch.cat(index)
        preds = dict(
            boxes=torch.cat(boxes, 2),
            scores=torch.cat(scores, 2),
            feats=x,
            index=index,
            mask_coefficient=mc * index.int() if self.export and not self.dynamic else mc[..., index],
        )
        y = self._inference(preds)
        if self.end2end:
            y = self.postprocess(y.permute(0, 2, 1))
        return y if self.export else (y, preds)

    def forward(self, x: list[torch.Tensor]) -> tuple | list[torch.Tensor] | dict[str, torch.Tensor]:
        """Return model outputs and mask coefficients if training, otherwise return outputs and mask coefficients."""
        outputs = super().forward(x)
        preds = outputs[1] if isinstance(outputs, tuple) else outputs
        proto = self.proto(x[0])  # mask protos
        if isinstance(preds, dict):  # training and validating during training
            if self.end2end:
                preds["one2many"]["proto"] = proto
                preds["one2one"]["proto"] = proto.detach()
            else:
                preds["proto"] = proto
        if self.training:
            return preds
        return (outputs, proto) if self.export else ((outputs[0], proto), preds)

    def _inference(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Decode predicted bounding boxes and class probabilities, concatenated with mask coefficients."""
        preds = super()._inference(x)
        return torch.cat([preds, x["mask_coefficient"]], dim=1)

    def forward_head(
        self,
        x: list[torch.Tensor],
        box_head: torch.nn.Module,
        cls_head: torch.nn.Module,
        mask_head: torch.nn.Module,
        contrastive_head: torch.nn.Module,
    ) -> dict[str, torch.Tensor]:
        """Concatenates and returns predicted bounding boxes, class probabilities, and mask coefficients."""
        preds = super().forward_head(x, box_head, cls_head, contrastive_head)
        if mask_head is not None:
            bs = x[0].shape[0]  # batch size
            preds["mask_coefficient"] = torch.cat([mask_head[i](x[i]).view(bs, self.nm, -1) for i in range(self.nl)], 2)
        return preds

    def postprocess(self, preds: torch.Tensor) -> torch.Tensor:
        """Post-process YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc + nm) with last dimension
                format [x1, y1, x2, y2, class_probs, mask_coefficient].

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6 + nm) and last
                dimension format [x1, y1, x2, y2, max_class_prob, class_index, mask_coefficient].
        """
        boxes, scores, mask_coefficient = preds.split([4, self.nc, self.nm], dim=-1)
        scores, conf, idx = self.get_topk_index(scores, self.max_det)
        boxes = boxes.gather(dim=1, index=idx.repeat(1, 1, 4))
        mask_coefficient = mask_coefficient.gather(dim=1, index=idx.repeat(1, 1, self.nm))
        return torch.cat([boxes, scores, conf, mask_coefficient], dim=-1)

    def fuse(self, txt_feats: torch.Tensor = None):
        """Fuse text features with model weights for efficient inference."""
        super().fuse(txt_feats)
        if txt_feats is None:  # means eliminate one2many branch
            self.cv5 = None
            if hasattr(self.proto, "fuse"):
                self.proto.fuse()
            return


class YOLOESegment26(YOLOESegment):
    """YOLOE-style segmentation head module using Proto26 for mask generation.

    This class extends the YOLOESegment functionality to include segmentation capabilities by integrating a Proto26
    generation module and convolutional layers to predict mask coefficients.

    Args:
        nc (int): Number of classes. Defaults to 80.
        nm (int): Number of masks. Defaults to 32.
        npr (int): Number of prototype channels. Defaults to 256.
        embed (int): Embedding dimensionality. Defaults to 512.
        with_bn (bool): Whether to use Batch Normalization. Defaults to False.
        reg_max (int): Maximum number of DFL channels. Defaults to 16.
        end2end (bool): Whether to use end-to-end detection mode. Defaults to False.
        ch (tuple[int, ...]): Input channels for each scale.

    Attributes:
        nm (int): Number of segmentation masks.
        npr (int): Number of prototype channels.
        proto (Proto26): Prototype generation module for segmentation.
        cv5 (nn.ModuleList): Convolutional layers for generating mask coefficients from features.
        one2one_cv5 (nn.ModuleList, optional): Deep copy of cv5 for end-to-end detection branches.
    """

    def __init__(
        self,
        nc: int = 80,
        nm: int = 32,
        npr: int = 256,
        embed: int = 512,
        with_bn: bool = False,
        reg_max=16,
        end2end=False,
        ch: tuple = (),
    ):
        """Initialize YOLOESegment26 with class count, mask parameters, and embedding dimensions."""
        YOLOEDetect.__init__(self, nc, embed, with_bn, reg_max, end2end, ch)
        self.nm = nm
        self.npr = npr
        self.proto = Proto26(ch, self.npr, self.nm, nc)  # protos

        c5 = max(ch[0] // 4, self.nm)
        self.cv5 = nn.ModuleList(nn.Sequential(Conv(x, c5, 3), Conv(c5, c5, 3), nn.Conv2d(c5, self.nm, 1)) for x in ch)
        if end2end:
            self.one2one_cv5 = copy.deepcopy(self.cv5)

    def forward(self, x: list[torch.Tensor]) -> tuple | list[torch.Tensor] | dict[str, torch.Tensor]:
        """Return model outputs and mask coefficients if training, otherwise return outputs and mask coefficients."""
        outputs = YOLOEDetect.forward(self, x)
        preds = outputs[1] if isinstance(outputs, tuple) else outputs
        proto = self.proto([xi.detach() for xi in x], return_semantic=False)  # mask protos

        if isinstance(preds, dict):  # training and validating during training
            if self.end2end and not hasattr(self, "lrpc"):  # not prompt-free
                preds["one2many"]["proto"] = proto
                preds["one2one"]["proto"] = proto.detach()
            else:
                preds["proto"] = proto
        if self.training:
            return preds
        return (outputs, proto) if self.export else ((outputs[0], proto), preds)


class RTDETRDecoder(nn.Module):
    """Real-Time Deformable Transformer Decoder (RTDETRDecoder) module for object detection.

    This decoder module utilizes Transformer architecture along with deformable convolutions to predict bounding boxes
    and class labels for objects in an image. It integrates features from multiple layers and runs through a series of
    Transformer decoder layers to output the final predictions.

    Attributes:
        export (bool): Export mode flag.
        hidden_dim (int): Dimension of hidden layers.
        nhead (int): Number of heads in multi-head attention.
        nl (int): Number of feature levels.
        nc (int): Number of classes.
        num_queries (int): Number of query points.
        num_decoder_layers (int): Number of decoder layers.
        input_proj (nn.ModuleList): Input projection layers for backbone features.
        decoder (DeformableTransformerDecoder): Transformer decoder module.
        denoising_class_embed (nn.Embedding): Class embeddings for denoising.
        num_denoising (int): Number of denoising queries.
        label_noise_ratio (float): Label noise ratio for training.
        box_noise_scale (float): Box noise scale for training.
        learnt_init_query (bool): Whether to learn initial query embeddings.
        tgt_embed (nn.Embedding): Target embeddings for queries.
        query_pos_head (MLP): Query position head.
        enc_output (nn.Sequential): Encoder output layers.
        enc_score_head (nn.Linear): Encoder score prediction head.
        enc_bbox_head (MLP): Encoder bbox prediction head.
        dec_score_head (nn.ModuleList): Decoder score prediction heads.
        dec_bbox_head (nn.ModuleList): Decoder bbox prediction heads.

    Methods:
        forward: Run forward pass and return bounding box and classification scores.

    Examples:
        Create an RTDETRDecoder
        >>> decoder = RTDETRDecoder(nc=80, ch=(512, 1024, 2048), hd=256, nq=300)
        >>> x = [torch.randn(1, 512, 64, 64), torch.randn(1, 1024, 32, 32), torch.randn(1, 2048, 16, 16)]
        >>> outputs = decoder(x)
    """

    export = False  # export mode
    shapes = []
    anchors = torch.empty(0)
    valid_mask = torch.empty(0)
    dynamic = False

    def __init__(
        self,
        nc: int = 80,
        ch: tuple = (512, 1024, 2048),
        hd: int = 256,  # hidden dim
        nq: int = 300,  # num queries
        ndp: int = 4,  # num decoder points
        nh: int = 8,  # num head
        ndl: int = 6,  # num decoder layers
        d_ffn: int = 1024,  # dim of feedforward
        dropout: float = 0.0,
        act: nn.Module = nn.ReLU(),
        eval_idx: int = -1,
        # Training args
        nd: int = 100,  # num denoising
        label_noise_ratio: float = 0.5,
        box_noise_scale: float = 1.0,
        learnt_init_query: bool = False,
    ):
        """Initialize the RTDETRDecoder module with the given parameters.

        Args:
            nc (int): Number of classes.
            ch (tuple): Channels in the backbone feature maps.
            hd (int): Dimension of hidden layers.
            nq (int): Number of query points.
            ndp (int): Number of decoder points.
            nh (int): Number of heads in multi-head attention.
            ndl (int): Number of decoder layers.
            d_ffn (int): Dimension of the feed-forward networks.
            dropout (float): Dropout rate.
            act (nn.Module): Activation function.
            eval_idx (int): Evaluation index.
            nd (int): Number of denoising.
            label_noise_ratio (float): Label noise ratio.
            box_noise_scale (float): Box noise scale.
            learnt_init_query (bool): Whether to learn initial query embeddings.
        """
        super().__init__()
        self.hidden_dim = hd
        self.nhead = nh
        self.nl = len(ch)  # num level
        self.nc = nc
        self.num_queries = nq
        self.num_decoder_layers = ndl

        # Backbone feature projection
        self.input_proj = nn.ModuleList(nn.Sequential(nn.Conv2d(x, hd, 1, bias=False), nn.BatchNorm2d(hd)) for x in ch)
        # NOTE: simplified version but it's not consistent with .pt weights.
        # self.input_proj = nn.ModuleList(Conv(x, hd, act=False) for x in ch)

        # Transformer module
        decoder_layer = DeformableTransformerDecoderLayer(hd, nh, d_ffn, dropout, act, self.nl, ndp)
        self.decoder = DeformableTransformerDecoder(hd, decoder_layer, ndl, eval_idx)

        # Denoising part
        self.denoising_class_embed = nn.Embedding(nc, hd)
        self.num_denoising = nd
        self.label_noise_ratio = label_noise_ratio
        self.box_noise_scale = box_noise_scale

        # Decoder embedding
        self.learnt_init_query = learnt_init_query
        if learnt_init_query:
            self.tgt_embed = nn.Embedding(nq, hd)
        self.query_pos_head = MLP(4, 2 * hd, hd, num_layers=2)

        # Encoder head
        self.enc_output = nn.Sequential(nn.Linear(hd, hd), nn.LayerNorm(hd))
        self.enc_score_head = nn.Linear(hd, nc)
        self.enc_bbox_head = MLP(hd, hd, 4, num_layers=3)

        # Decoder head
        self.dec_score_head = nn.ModuleList([nn.Linear(hd, nc) for _ in range(ndl)])
        self.dec_bbox_head = nn.ModuleList([MLP(hd, hd, 4, num_layers=3) for _ in range(ndl)])

        self._reset_parameters()

    def forward(self, x: list[torch.Tensor], batch: dict | None = None) -> tuple | torch.Tensor:
        """Run the forward pass of the module, returning bounding box and classification scores for the input.

        Args:
            x (list[torch.Tensor]): List of feature maps from the backbone.
            batch (dict, optional): Batch information for training.

        Returns:
            outputs (tuple | torch.Tensor): During training, returns a tuple of bounding boxes, scores, and other
                metadata. During inference, returns a tensor of shape (bs, num_queries, 6) containing bounding boxes,
                confidence scores, and class labels.
        """
        from ultralytics.models.utils.ops import get_cdn_group

        # Input projection and embedding
        feats, shapes = self._get_encoder_input(x)

        # Prepare denoising training
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(
            batch,
            self.nc,
            self.num_queries,
            self.denoising_class_embed.weight,
            self.num_denoising,
            self.label_noise_ratio,
            self.box_noise_scale,
            self.training,
        )

        embed, refer_bbox, enc_bboxes, enc_scores = self._get_decoder_input(feats, shapes, dn_embed, dn_bbox)

        # Decoder
        dec_bboxes, dec_scores = self.decoder(
            embed,
            refer_bbox,
            feats,
            shapes,
            self.dec_bbox_head,
            self.dec_score_head,
            self.query_pos_head,
            attn_mask=attn_mask,
        )
        if self.training and dn_meta is None:
            # Touch denoising_class_embed so DDP sees it as used when batch has zero GTs.
            dec_bboxes = dec_bboxes + 0 * self.denoising_class_embed.weight.sum()
        x = dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta
        if self.training:
            return x
        # (bs, num_queries, 4), (bs, num_queries, nc)
        y = self.postprocess(dec_bboxes.squeeze(0), dec_scores.squeeze(0).sigmoid())
        return y if self.export else (y, x)

    def postprocess(self, boxes: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Post-process predictions to select top-k detections.

        Args:
            boxes (torch.Tensor): Predicted bounding boxes with shape (batch_size, num_queries, 4) in xywh format.
            scores (torch.Tensor): Class scores with shape (batch_size, num_queries, nc).

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, num_queries, 6) and last dimension format [cx,
                cy, w, h, max_class_prob, class_index].
        """
        scores, index = scores.flatten(1).topk(self.num_queries)
        # CoreML MIL lacks integer floor-div and mod lowering: use torch.div(rounding_mode="floor") and (index - q*nc).
        query_idx = torch.div(index, self.nc, rounding_mode="floor")
        boxes = boxes.gather(dim=1, index=query_idx.unsqueeze(-1).expand(-1, -1, 4).long())
        return torch.cat([boxes, scores[..., None], (index - query_idx * self.nc)[..., None].float()], dim=-1)

    @staticmethod
    def _generate_anchors(
        shapes: list[list[int]],
        grid_size: float = 0.05,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
        eps: float = 1e-2,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate anchor bounding boxes for given shapes with specific grid size and validate them.

        Args:
            shapes (list): List of feature map shapes.
            grid_size (float, optional): Base size of grid cells.
            dtype (torch.dtype, optional): Data type for tensors.
            device (str, optional): Device to create tensors on.
            eps (float, optional): Small value for numerical stability.

        Returns:
            anchors (torch.Tensor): Generated anchor boxes.
            valid_mask (torch.Tensor): Valid mask for anchors.
        """
        anchors = []
        for i, (h, w) in enumerate(shapes):
            sy = torch.arange(end=h, dtype=dtype, device=device)
            sx = torch.arange(end=w, dtype=dtype, device=device)
            grid_y, grid_x = torch.meshgrid(sy, sx, indexing="ij") if TORCH_1_11 else torch.meshgrid(sy, sx)
            grid_xy = torch.stack([grid_x, grid_y], -1)  # (h, w, 2)

            valid_WH = torch.tensor([w, h], dtype=dtype, device=device)
            grid_xy = (grid_xy.unsqueeze(0) + 0.5) / valid_WH  # (1, h, w, 2)
            wh = torch.ones_like(grid_xy, dtype=dtype, device=device) * grid_size * (2.0**i)
            anchors.append(torch.cat([grid_xy, wh], -1).view(-1, h * w, 4))  # (1, h*w, 4)

        anchors = torch.cat(anchors, 1)  # (1, h*w*nl, 4)
        valid_mask = ((anchors > eps) & (anchors < 1 - eps)).all(-1, keepdim=True)  # 1, h*w*nl, 1
        anchors = torch.log(anchors / (1 - anchors))
        anchors = anchors.masked_fill(~valid_mask, float("inf"))
        return anchors, valid_mask

    def _get_encoder_input(self, x: list[torch.Tensor]) -> tuple[torch.Tensor, list[list[int]]]:
        """Process and return encoder inputs by getting projection features from input and concatenating them.

        Args:
            x (list[torch.Tensor]): List of feature maps from the backbone.

        Returns:
            feats (torch.Tensor): Processed features.
            shapes (list): List of feature map shapes.
        """
        # Get projection features
        x = [self.input_proj[i](feat) for i, feat in enumerate(x)]
        # Get encoder inputs
        feats = []
        shapes = []
        for feat in x:
            h, w = feat.shape[2:]
            # [b, c, h, w] -> [b, h*w, c]
            feats.append(feat.flatten(2).permute(0, 2, 1))
            # [nl, 2]
            shapes.append([h, w])

        # [b, h*w, c]
        feats = torch.cat(feats, 1)
        return feats, shapes

    def _get_decoder_input(
        self,
        feats: torch.Tensor,
        shapes: list[list[int]],
        dn_embed: torch.Tensor | None = None,
        dn_bbox: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate and prepare the input required for the decoder from the provided features and shapes.

        Args:
            feats (torch.Tensor): Processed features from encoder.
            shapes (list): List of feature map shapes.
            dn_embed (torch.Tensor, optional): Denoising embeddings.
            dn_bbox (torch.Tensor, optional): Denoising bounding boxes.

        Returns:
            embeddings (torch.Tensor): Query embeddings for decoder.
            refer_bbox (torch.Tensor): Reference bounding boxes.
            enc_bboxes (torch.Tensor): Encoded bounding boxes.
            enc_scores (torch.Tensor): Encoded scores.
        """
        bs = feats.shape[0]
        if self.dynamic or self.shapes != shapes:
            self.anchors, self.valid_mask = self._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
            self.shapes = shapes

        # Prepare input for decoder
        features = self.enc_output(self.valid_mask * feats)  # bs, h*w, 256
        enc_outputs_scores = self.enc_score_head(features)  # (bs, h*w, nc)

        # Query selection
        # (bs*num_queries,)
        topk_ind = torch.topk(enc_outputs_scores.max(-1).values, self.num_queries, dim=1).indices.view(-1)
        # (bs*num_queries,)
        batch_ind = torch.arange(end=bs, dtype=topk_ind.dtype).unsqueeze(-1).repeat(1, self.num_queries).view(-1)

        # (bs, num_queries, 256)
        top_k_features = features[batch_ind, topk_ind].view(bs, self.num_queries, -1)
        # (bs, num_queries, 4)
        top_k_anchors = self.anchors[:, topk_ind].view(bs, self.num_queries, -1)

        # Dynamic anchors + static content
        refer_bbox = self.enc_bbox_head(top_k_features) + top_k_anchors

        enc_bboxes = refer_bbox.sigmoid()
        if dn_bbox is not None:
            refer_bbox = torch.cat([dn_bbox, refer_bbox], 1)
        enc_scores = enc_outputs_scores[batch_ind, topk_ind].view(bs, self.num_queries, -1)

        embeddings = self.tgt_embed.weight.unsqueeze(0).repeat(bs, 1, 1) if self.learnt_init_query else top_k_features
        if self.training:
            refer_bbox = refer_bbox.detach()
            if not self.learnt_init_query:
                embeddings = embeddings.detach()
        if dn_embed is not None:
            embeddings = torch.cat([dn_embed, embeddings], 1)

        return embeddings, refer_bbox, enc_bboxes, enc_scores

    def _reset_parameters(self):
        """Initialize or reset the parameters of the model's various components with predefined weights and biases."""
        # Class and bbox head init
        bias_cls = bias_init_with_prob(0.01) / 80 * self.nc
        # NOTE: the weight initialization in `linear_init` would cause NaN when training with custom datasets.
        # linear_init(self.enc_score_head)
        constant_(self.enc_score_head.bias, bias_cls)
        constant_(self.enc_bbox_head.layers[-1].weight, 0.0)
        constant_(self.enc_bbox_head.layers[-1].bias, 0.0)
        for cls_, reg_ in zip(self.dec_score_head, self.dec_bbox_head):
            # linear_init(cls_)
            constant_(cls_.bias, bias_cls)
            constant_(reg_.layers[-1].weight, 0.0)
            constant_(reg_.layers[-1].bias, 0.0)

        linear_init(self.enc_output[0])
        xavier_uniform_(self.enc_output[0].weight)
        if self.learnt_init_query:
            xavier_uniform_(self.tgt_embed.weight)
        xavier_uniform_(self.query_pos_head.layers[0].weight)
        xavier_uniform_(self.query_pos_head.layers[1].weight)
        for layer in self.input_proj:
            xavier_uniform_(layer[0].weight)


class v10Detect(Detect):
    """v10 Detection head from https://arxiv.org/pdf/2405.14458.

    This class implements the YOLOv10 detection head with dual-assignment training and consistent dual predictions for
    improved efficiency and performance.

    Attributes:
        end2end (bool): End-to-end detection mode.
        max_det (int): Maximum number of detections.
        cv3 (nn.ModuleList): Light classification head layers.
        one2one_cv3 (nn.ModuleList): One-to-one classification head layers.

    Methods:
        __init__: Initialize the v10Detect object with specified number of classes and input channels.
        forward: Perform forward pass of the v10Detect module.
        bias_init: Initialize biases of the Detect module.
        fuse: Remove the one2many head for inference optimization.

    Examples:
        Create a v10Detect head
        >>> v10_detect = v10Detect(nc=80, ch=(256, 512, 1024))
        >>> x = [torch.randn(1, 256, 80, 80), torch.randn(1, 512, 40, 40), torch.randn(1, 1024, 20, 20)]
        >>> outputs = v10_detect(x)
    """

    end2end = True

    def __init__(self, nc: int = 80, ch: tuple = ()):
        """Initialize the v10Detect object with the specified number of classes and input channels.

        Args:
            nc (int): Number of classes.
            ch (tuple): Tuple of channel sizes from backbone feature maps.
        """
        super().__init__(nc, end2end=True, ch=ch)
        c3 = max(ch[0], min(self.nc, 100))  # channels
        # Light cls head
        self.cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(Conv(x, x, 3, g=x), Conv(x, c3, 1)),
                nn.Sequential(Conv(c3, c3, 3, g=c3), Conv(c3, c3, 1)),
                nn.Conv2d(c3, self.nc, 1),
            )
            for x in ch
        )
        self.one2one_cv3 = copy.deepcopy(self.cv3)

    def fuse(self):
        """Remove the one2many head for inference optimization."""
        self.cv2 = self.cv3 = None


class SemanticSegment(nn.Module):
    """YOLO semantic segmentation head for per-pixel classification.

    This head produces dense per-pixel class predictions. Unlike instance segmentation, no bounding boxes or instance
    masks are produced.

    Attributes:
        nc (int): Number of semantic classes.
        nl (int): Number of input feature levels.
        stride (torch.Tensor): Feature map strides.
        export (bool): Export mode flag.
        format (str): Export format.
        classifier (nn.Sequential): Final convolutional classifier head.
        aux_head (nn.Sequential | None): Auxiliary classifier on P4 for deep supervision.
    """

    export = False  # export mode
    format = None  # export format

    def __init__(self, nc=19, ch=()):
        """Initialize the semantic segmentation head.

        Args:
            nc (int): Number of semantic classes.
            ch (tuple): Tuple of channel sizes from neck feature maps (P3, P4).
        """
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.stride = torch.zeros(self.nl)

        c_mid = ch[0]  # use P3 channel width as intermediate dimension
        # Final classifier
        self.classifier = nn.Sequential(Conv(c_mid, c_mid, 3), nn.Conv2d(c_mid, nc, 1))
        # Auxiliary head on P4 (index 1) for training
        self.aux_head = nn.Sequential(Conv(ch[1], c_mid, 3), nn.Conv2d(c_mid, nc, 1)) if len(ch) > 1 else None

    def forward(self, x):
        """Forward pass: fuse multi-scale features and predict per-pixel classes.

        Args:
            x (list[torch.Tensor]): List of feature maps [P3, P4].

        Returns:
            (torch.Tensor): Logits of shape [B, nc, H/8, W/8] during training, inference, and CoreML export. Other
                export formats return upsampled logits of shape [B, nc, H, W].
        """
        # Classify
        logits = self.classifier(x[0])  # [B, nc, H/8, W/8]
        if self.training:
            if self.aux_head is not None:
                return logits, self.aux_head(x[1])  # main + aux (P4)
            return logits
        if self.export and self.format != "coreml":  # coreml does not support interpolate
            return F.interpolate(logits, scale_factor=8, mode="bilinear", align_corners=False)
        return logits
