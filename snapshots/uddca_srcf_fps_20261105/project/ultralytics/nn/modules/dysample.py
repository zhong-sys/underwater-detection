import torch
import torch.nn as nn
import torch.nn.functional as F


class DySample(nn.Module):
    """DySample LP version with dynamic scope."""

    def __init__(
        self,
        in_channels: int,
        scale: int = 2,
        groups: int = 4,
    ):
        super().__init__()

        if in_channels % groups != 0:
            raise ValueError(
                f"in_channels must be divisible by groups, "
                f"but got in_channels={in_channels}, groups={groups}"
            )

        self.scale = scale
        self.groups = groups

        out_channels = 2 * groups * scale**2

        # Sampling offset branch
        self.offset = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=True,
        )
        nn.init.normal_(self.offset.weight, mean=0.0, std=0.001)
        nn.init.constant_(self.offset.bias, 0.0)

        # Dynamic offset-range branch
        self.scope = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False,
        )
        nn.init.constant_(self.scope.weight, 0.0)

        self.register_buffer(
            "init_pos",
            self._init_pos(),
            persistent=True,
        )

    def _init_pos(self) -> torch.Tensor:
        h = torch.arange(
            (-self.scale + 1) / 2,
            (self.scale - 1) / 2 + 1,
        ) / self.scale

        try:
            grid_y, grid_x = torch.meshgrid(
                h,
                h,
                indexing="ij",
            )
        except TypeError:
            grid_y, grid_x = torch.meshgrid(h, h)

        return (
            torch.stack((grid_x, grid_y))
            .transpose(1, 2)
            .repeat(1, self.groups, 1)
            .reshape(1, -1, 1, 1)
        )

    def sample(
        self,
        x: torch.Tensor,
        offset: torch.Tensor,
    ) -> torch.Tensor:
        batch, _, height, width = offset.shape

        offset = offset.view(
            batch,
            2,
            -1,
            height,
            width,
        )

        coords_h = (
            torch.arange(
                height,
                dtype=x.dtype,
                device=x.device,
            )
            + 0.5
        )
        coords_w = (
            torch.arange(
                width,
                dtype=x.dtype,
                device=x.device,
            )
            + 0.5
        )

        try:
            grid_y, grid_x = torch.meshgrid(
                coords_h,
                coords_w,
                indexing="ij",
            )
        except TypeError:
            grid_y, grid_x = torch.meshgrid(
                coords_h,
                coords_w,
            )

        coords = (
            torch.stack((grid_x, grid_y),dim=0)
            .unsqueeze(0)
            .unsqueeze(2)
        )

        normalizer = torch.tensor(
            [width, height],
            dtype=x.dtype,
            device=x.device,
        ).view(1, 2, 1, 1, 1)

        coords = 2.0 * (coords + offset) / normalizer - 1.0

        coords = F.pixel_shuffle(
            coords.view(batch, -1, height, width),
            self.scale,
        )

        coords = (
            coords.view(
                batch,
                2,
                -1,
                self.scale * height,
                self.scale * width,
            )
            .permute(0, 2, 3, 4, 1)
            .contiguous()
            .flatten(0, 1)
        )

        output = F.grid_sample(
            x.reshape(
                batch * self.groups,
                -1,
                height,
                width,
            ),
            coords,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )

        return output.view(
            batch,
            -1,
            self.scale * height,
            self.scale * width,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compatibility with old saved DySample checkpoints:
        # old modules may not contain a scope branch.
        if hasattr(self, "scope"):
            offset = (
                self.offset(x)
                * self.scope(x).sigmoid()
                * 0.5
                + self.init_pos
            )
        else:
            offset = self.offset(x) * 0.25 + self.init_pos

        return self.sample(x, offset)