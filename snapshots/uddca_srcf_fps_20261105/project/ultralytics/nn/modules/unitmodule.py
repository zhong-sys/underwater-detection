# Portions copyright (c) 2023 LEFTeyex, MIT license (configs/unitmodule/UnitModule-LICENSE.txt).
# Port of commit 039c015324930326b9ba19cf73b9ae884bea9193.
"""Official UnitModule equations/architecture without MMDetection/MMCV dependencies.

The internal image order is BGR, range [0,1], as in the official YOLO data
preprocessor. The detector wrapper converts RGB to/from BGR exactly once.
unit_pred_scale=0.25 is a separate adaptation: predict parameters on a small
image, upsample only spatial parameters, and restore the original input.
"""
from typing import Optional, Tuple, Union
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchvision.ops import RoIPool


def build_norm_layer(cfg, channels):
    if cfg != dict(type="GN", num_groups=8):
        raise ValueError("This reproduction fixes official GN(8) configuration.")
    return "gn", nn.GroupNorm(8, channels)


def build_activation_layer(cfg):
    if cfg != dict(type="ReLU"):
        raise ValueError("This reproduction fixes official ReLU configuration.")
    return nn.ReLU(inplace=True)


class _ConvModule(nn.Module):
    """MMCV 2.0 ConvModule subset, including its default MSRA initialization."""
    def __init__(self, inc, outc, kernel, stride=1, padding=0,
                 padding_mode="zeros", groups=1, norm_cfg=None, act_cfg=None):
        super().__init__()
        self.conv = nn.Conv2d(inc, outc, kernel, stride, padding,
                              groups=groups, bias=norm_cfg is None,
                              padding_mode=padding_mode)
        nn.init.kaiming_normal_(self.conv.weight, mode="fan_out", nonlinearity="relu")
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
        self.norm = build_norm_layer(norm_cfg, outc)[1] if norm_cfg else nn.Identity()
        self.act = build_activation_layer(act_cfg) if act_cfg else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


def _build(cfg):
    cfg = dict(cfg)
    return globals()[cfg.pop("type")](**cfg)


class AssistingColorCastLoss(nn.Module):
    def __init__(self, channels: int, loss_weight: float = 1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.loss_fn = nn.MSELoss(reduction='mean')

        self.roi_pooling = RoIPool((7, 7), 1)
        self.down_conv = nn.Conv2d(channels, 3, 1, 1)
        self.acc_head = nn.Sequential(
            nn.Linear(49, 32),
            nn.Linear(32, 16),
            nn.Linear(16, 1))

    def forward(self, feature: Tensor, a: Tensor) -> Tensor:
        device = feature.device
        b, _, h, w = feature.shape
        a = a.squeeze(-1).squeeze(-1)  # (b, 3)
        boxes = [torch.tensor(
            [[0, 0, h - 1, w - 1]],
            dtype=torch.float32).to(device) for _ in range(b)]

        feature = self.roi_pooling(feature, boxes)
        feature = self.down_conv(feature).view(b, 3, -1)
        color_cast = self.acc_head(feature).squeeze(-1)  # (b, 3)

        loss = self.loss_fn(color_cast, a)
        return self.loss_weight * loss


class ColorCastLoss(nn.Module):
    def __init__(self, loss_weight: float = 1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.loss_fn = nn.MSELoss(reduction='mean')

    def forward(self, x: Tensor) -> Tensor:
        x = torch.mean(x, dim=(-2, -1))
        # from color channel (0, 1, 2) corresponding to (1, 2, 0)
        loss = self.loss_fn(x, x[:, [1, 2, 0]])
        return self.loss_weight * loss


class SaturatedPixelLoss(nn.Module):
    def __init__(self, loss_weight: float = 1.0):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        zero = a.new_zeros(1)
        one = a.new_ones(1)

        loss_max = (torch.max(a, one) + torch.max(b, one) - 2 * one).nanmean()
        loss_min = -(torch.min(a, zero) + torch.min(b, zero)).nanmean()
        loss = loss_max + loss_min
        return self.loss_weight * loss


class TotalVariationLoss(nn.Module):
    def __init__(self, loss_weight: float = 1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.loss_fn = nn.MSELoss(reduction='mean')

    def forward(self, x: Tensor) -> Tensor:
        _, _, h, w, = x.shape
        h_tv = self.loss_fn(x[:, :, 1:, :], x[:, :, :h - 1, :])
        w_tv = self.loss_fn(x[:, :, :, 1:], x[:, :, :, :w - 1])
        loss = h_tv + w_tv
        return self.loss_weight * loss


class TransmissionLoss(nn.Module):
    def __init__(self, loss_weight: float = 1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.loss_fn = nn.MSELoss(reduction='mean')

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        loss = self.loss_fn(a, b)
        return self.loss_weight * loss


class LargeKernelLayer(nn.Module):
    def __init__(self,
                 channels: int,
                 large_kernel: int,
                 small_kernel: int,
                 padding_mode: str = 'reflect',
                 norm_cfg: Optional[dict] = None,
                 act_cfg: Optional[dict] = None,
                 init_cfg: Optional[dict] = None):
        super().__init__()
        if norm_cfg is None:
            norm_cfg = dict(type='GN', num_groups=8)
        if act_cfg is None:
            act_cfg = dict(type='ReLU')

        common_kwargs = dict(padding_mode=padding_mode,
                             groups=channels,
                             norm_cfg=norm_cfg,
                             act_cfg=None)

        self.dw_large = _ConvModule(channels, channels, large_kernel,
                                       padding=large_kernel // 2, **common_kwargs)
        self.dw_small = _ConvModule(channels, channels, small_kernel,
                                       padding=small_kernel // 2, **common_kwargs)
        self.act = build_activation_layer(act_cfg)

    def forward(self, x) -> Tensor:
        x_large = self.dw_large(x)
        x_small = self.dw_small(x)
        return self.act(x_large + x_small)


class LKBlock(nn.Module):
    def __init__(self,
                 channels: int,
                 large_kernel: int,
                 small_kernel: int,
                 dw_ratio: float = 1.0,
                 padding_mode: str = 'reflect',
                 norm_cfg: Optional[dict] = None,
                 act_cfg: Optional[dict] = None,
                 init_cfg: Optional[dict] = None):
        super().__init__()
        if norm_cfg is None:
            norm_cfg = dict(type='GN', num_groups=8)
        if act_cfg is None:
            act_cfg = dict(type='ReLU')
        dw_channels = int(channels * dw_ratio)

        self.pw1 = _ConvModule(channels, dw_channels, 1, 1,
                                  norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.dw = LargeKernelLayer(dw_channels, large_kernel, small_kernel,
                                   padding_mode=padding_mode,
                                   norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.pw2 = _ConvModule(dw_channels, channels, 1, 1,
                                  norm_cfg=norm_cfg, act_cfg=None)
        self.norm = build_norm_layer(norm_cfg, channels)[1]

    def forward(self, x) -> Tensor:
        y = self.pw1(x)
        y = self.dw(y)
        y = self.pw2(y)
        x = self.norm(x + y)
        return x


class UnitBackbone(nn.Module):
    def __init__(self,
                 stem_channels: Tuple[int],
                 large_kernels: Tuple[int],
                 small_kernels: Tuple[int],
                 in_channels: int = 3,
                 dw_ratio: float = 1.0,
                 padding_mode: str = 'reflect',
                 norm_cfg: Optional[dict] = None,
                 act_cfg: Optional[dict] = None,
                 init_cfg: Optional[dict] = None):
        super().__init__()
        assert len(large_kernels) == len(small_kernels)
        if norm_cfg is None:
            norm_cfg = dict(type='GN', num_groups=8)
        if act_cfg is None:
            act_cfg = dict(type='ReLU')
        inc = in_channels

        stem_layers = []
        for outc in stem_channels:
            stem_layers.append(
                _ConvModule(inc, outc, 3, 2,
                               padding=1, padding_mode=padding_mode,
                               norm_cfg=norm_cfg, act_cfg=act_cfg))
            inc = outc
        self.stem = nn.Sequential(*stem_layers)

        layers = []
        for large_k, small_k in zip(large_kernels, small_kernels):
            layers.append(
                LKBlock(inc, large_k, small_k, dw_ratio,
                        padding_mode, norm_cfg, act_cfg))
        self.layers = nn.Sequential(*layers)

    def forward(self, x) -> Tensor:
        x = self.stem(x)
        x = self.layers(x)
        return x


class THead(nn.Module):
    def __init__(self,
                 in_channels: int,
                 hid_channels: int,
                 out_channels: int = 3,
                 padding_mode: str = 'reflect',
                 norm_cfg: Optional[dict] = None,
                 act_cfg: Optional[dict] = None,
                 init_cfg: Optional[dict] = None):
        super().__init__()
        if norm_cfg is None:
            norm_cfg = dict(type='GN', num_groups=8)
        if act_cfg is None:
            act_cfg = dict(type='ReLU')

        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear')
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear')
        self.conv1 = _ConvModule(in_channels, hid_channels, 3, 1,
                                    padding=1, padding_mode=padding_mode,
                                    norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.conv2 = _ConvModule(hid_channels, out_channels, 3, 1,
                                    padding=1, padding_mode=padding_mode,
                                    norm_cfg=None, act_cfg=None)

    def forward(self, x) -> Tensor:
        x = self.conv1(self.up1(x))
        x = self.conv2(self.up2(x))
        x = torch.sigmoid(x)
        return x


class AHead(nn.Module):
    def __init__(self,
                 mean_dim: Union[int, Tuple[int]] = (-2, -1),
                 init_cfg=None):
        super().__init__()
        self.mean_dim = mean_dim

    def forward(self, x) -> Tensor:
        return torch.mean(x, dim=self.mean_dim, keepdim=True)


class UnitModule(nn.Module):
    def __init__(self,
                 unit_backbone: dict,
                 t_head: dict,
                 a_head: dict,
                 loss_t: dict,
                 loss_acc: Optional[dict] = None,
                 loss_cc: Optional[dict] = None,
                 loss_sp: Optional[dict] = None,
                 loss_tv: Optional[dict] = None,
                 alpha: float = 0.9,
                 t_min: float = 0.001,
                 unit_pred_scale: float = 1.0,
                 init_cfg=None):
        super().__init__()
        assert 0 < alpha < 1
        assert 0 <= t_min < 0.1

        self.alpha = alpha
        self.t_min = t_min
        if unit_pred_scale not in (1.0, 0.25):
            raise ValueError("Supported unit_pred_scale values are 1.0 (official) and 0.25.")
        self.unit_pred_scale = unit_pred_scale

        self.unit_backbone = _build(unit_backbone)
        self.t_head = _build(t_head)
        self.a_head = _build(a_head)

        self.loss_t = _build(loss_t)
        self.loss_acc = _build(loss_acc) if loss_acc else None
        self.loss_cc = _build(loss_cc) if loss_cc else None
        self.loss_sp = _build(loss_sp) if loss_sp else None
        self.loss_tv = _build(loss_tv) if loss_tv else None

    def forward(self, x, training: bool = False) -> Union[Tensor, Tuple[Tensor, dict]]:
        if training:
            return self.loss(x)
        else:  # training == False
            return self.predict(x)

    def _prediction_input(self, x):
        # getattr preserves the full-resolution behavior of already saved checkpoints.
        scale = getattr(self, "unit_pred_scale", 1.0)
        if scale == 1.0:
            return x
        size = (int(x.shape[-2] * scale), int(x.shape[-1] * scale))
        if min(size) < 20 or any(s % 4 for s in size):
            raise ValueError("Quarter-resolution prediction requires small-image H/W >=20 and divisible by 4.")
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    @staticmethod
    def _restore_parameter(t, x):
        if t.shape[-2:] == x.shape[-2:]:
            return t
        return F.interpolate(t, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def _parameters_from_input(self, x):
        small = self._prediction_input(x)
        feature = self.unit_backbone(small)
        t = self.t_head(feature)
        a = self.a_head(small)
        return feature, t, a

    def _forward(self, x) -> Tuple[Tensor, Tensor]:
        _, t, a = self._parameters_from_input(x)
        return t, a

    def predict(self, x, show: bool = False) -> Union[Tensor, tuple]:
        t, a = self._forward(x)
        t = torch.clamp(t, min=self.t_min)
        t = self._restore_parameter(t, x)

        x = self.denoise(x, t, a)
        x = torch.clamp(x, 0, 1)
        return (x, t, a) if show else x

    def loss(self, x) -> Tuple[Tensor, dict]:
        feature, t, a = self._parameters_from_input(x)

        t = torch.clamp(t, min=self.t_min)

        # get x of denoise
        x_denoise = self.denoise(x, self._restore_parameter(t, x), a)

        # create fake x with noise and predict its t and A
        x_fake = self.noise(x, self.alpha, a)
        t_fake, a_fake = self._forward(x_fake)
        x_fake_denoise = self.denoise(x_fake, self._restore_parameter(t_fake, x_fake), a_fake)

        loss_t = self.loss_t(self.alpha * t, t_fake)
        losses = dict(loss_t=loss_t)
        if self.loss_acc:
            loss_acc = self.loss_acc(feature, a)
            losses.update(loss_acc=loss_acc)

        if self.loss_cc:
            loss_cc = self.loss_cc(x_denoise)
            losses.update(loss_cc=loss_cc)

        if self.loss_sp:
            loss_sp = self.loss_sp(x_denoise, x_fake_denoise)
            losses.update(loss_sp=loss_sp)

        if self.loss_tv:
            loss_tv = self.loss_tv(x_denoise)
            losses.update(loss_tv=loss_tv)

        x_denoise = torch.clamp(x_denoise, 0, 1)
        return x_denoise, losses

    @staticmethod
    def noise(x, t, a) -> Tensor:
        """Noise image"""
        return x * t + (1 - t) * a

    @staticmethod
    def denoise(x, t, a) -> Tensor:
        """Denoise image"""
        return (x - (1 - t) * a) / t


class UnderwaterColorRandomTransfer(object):
    """Transfer underwater image color by converting HSV color space.

    HSV is (Hue, Saturation, Value).
    The uint8 image(255)(h, w, c) convert to HSV that
    H in [0, 180),
    S in [0, 255],
    V in [0, 255].

    Required Keys:

    - img

    Modified Keys:

    - img

    Args:
        hue_prob (float): The probability for hue in range [0, 1]. Defaults to 0.5.
        saturation_prob (float): The probability for saturation in range [0, 1]. Defaults to 0.5.
        value_prob (float): The probability for value in range [0, 1]. Defaults to 0.5.
        hue_delta (int): delta of hue. Defaults to 5.
        saturation_delta (int): delta of saturation. Defaults to 30.
        value_delta (int): delta of value. Defaults to 30.

    Notes:
        The underwater_hue_interval got from the hue mean in underwater dataset,
        which get the hue mean by convert color from BGR to HSV.
        dataset     |    hue min     |     hue max
        ------------|----------------|-------------
        DUO         |    18.7551     |     95.4836
        URPC2020    |    17.9668     |     99.6359
        URPC2021    |    17.9668     |     103.2373
        UIEB        |    25.5417     |     116.3379
        ------------|----------------|-------------
        hue interval       18                116
    """
    underwater_hue_interval = (18, 116)

    def __init__(self,
                 hue_prob: float = 0.5,
                 saturation_prob: float = 0.5,
                 value_prob: float = 0.5,
                 hue_delta: int = 5,
                 saturation_delta: int = 30,
                 value_delta: int = 30) -> None:
        assert 0 <= hue_prob <= 1.0
        assert 0 <= saturation_prob <= 1.0
        assert 0 <= value_prob <= 1.0

        self.hue_prob = hue_prob
        self.saturation_prob = saturation_prob
        self.value_prob = value_prob
        self.hue_delta = hue_delta
        self.saturation_delta = saturation_delta
        self.value_delta = value_delta

        self._hue_min, self._hue_max = self.underwater_hue_interval
        self._hue_middle = (self._hue_min + self._hue_max) / 2

    def _random_hue(self):
        return np.random.rand() < self.hue_prob

    def _random_saturation(self):
        return np.random.rand() < self.saturation_prob

    def _random_value(self):
        return np.random.rand() < self.value_prob

    @staticmethod
    def _random_mult():
        return np.random.uniform(-1, 1)

    def _get_hue_gain(self, img):
        """Get hue gain value and keep it in underwater hue interval."""
        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        hue_mean = np.mean(img_hsv[..., 0])
        hue_gain = self._random_mult() * self.hue_delta

        # img_hue is in the underwater hue interval
        if self._hue_min < hue_mean < self._hue_max:
            hue = np.clip(hue_mean + hue_gain, self._hue_min, self._hue_max)
            hue_gain = hue - hue_mean

        # img_hue is out of the underwater hue interval
        else:
            hue_gain = np.abs(hue_gain)
            if hue_mean >= self._hue_max:
                hue_gain = -hue_gain

        return np.array(hue_gain, dtype=np.int16)

    def _get_saturation_gain(self):
        gain = self._random_mult() * self.saturation_delta
        return np.array(gain, dtype=np.int16)

    def _get_value_gain(self):
        gain = self._random_mult() * self.value_delta
        return np.array(gain, dtype=np.int16)

    def __call__(self, results: dict) -> dict:
        hue_able = self._random_hue()
        saturation_able = self._random_saturation()
        value_able = self._random_value()

        if not any((hue_able, saturation_able, value_able)):
            return results

        img = results['img']
        img_dtype = img.dtype

        assert img_dtype == np.uint8
        # convert color uint8 from BGR to HSV
        img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)

        if hue_able:
            hue_gain = self._get_hue_gain(img)
            img_hsv[..., 0] = (img_hsv[..., 0] + hue_gain) % 180

        if saturation_able:
            saturation_gain = self._get_saturation_gain()
            img_hsv[..., 1] = np.clip(img_hsv[..., 1] + saturation_gain, 0, 255)

        if value_able:
            value_gain = self._get_value_gain()
            img_hsv[..., 2] = np.clip(img_hsv[..., 2] + value_gain, 0, 255)

        # convert color from HSV to BGR
        img = cv2.cvtColor(img_hsv.astype(img_dtype), cv2.COLOR_HSV2BGR)

        results['img'] = img
        return results

    def __repr__(self):
        repr_str = self.__class__.__name__
        repr_str += f'(underwater_hue_interval={self.underwater_hue_interval}, '
        repr_str += f'hue_prob={self.hue_prob}, '
        repr_str += f'saturation_prob={self.saturation_prob}, '
        repr_str += f'value_prob={self.value_prob}, '
        repr_str += f'hue_delta={self.hue_delta}, '
        repr_str += f'saturation_delta={self.saturation_delta}, '
        repr_str += f'value_delta={self.value_delta})'
        return repr_str



AUX_NAMES = ("loss_t", "loss_acc", "loss_cc", "loss_sp", "loss_tv")


def build_unitmodule(unit_pred_scale=1.0):
    """Official architecture/weights, with an optional quarter-size prediction input."""
    return UnitModule(
        unit_backbone=dict(type="UnitBackbone", stem_channels=(32, 32),
                           large_kernels=(9, 9), small_kernels=(3, 3)),
        t_head=dict(type="THead", in_channels=32, hid_channels=32),
        a_head=dict(type="AHead"),
        loss_t=dict(type="TransmissionLoss", loss_weight=500),
        loss_acc=dict(type="AssistingColorCastLoss", channels=32, loss_weight=0.1),
        loss_cc=dict(type="ColorCastLoss", loss_weight=0.1),
        loss_sp=dict(type="SaturatedPixelLoss", loss_weight=0.01),
        loss_tv=dict(type="TotalVariationLoss", loss_weight=0.01),
        alpha=0.9, t_min=0.001, unit_pred_scale=unit_pred_scale)
