"""CNN U-Net architecture for four-class street-scene segmentation."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, cat, nn

from .blocks import ConvBlock


class UpBlock(nn.Module):
    """Upsample decoder features, merge a skip connection, and refine them."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        if min(in_channels, skip_channels, out_channels) <= 0:
            raise ValueError("channel counts must be positive")

        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        """Upsample ``x``, concatenate ``skip``, and return refined features."""
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(cat((skip, x), dim=1))


class UNet(nn.Module):
    """U-Net with four encoder and four decoder stages.

    Args:
        in_channels: Number of channels in an input image, normally ``3``.
        num_classes: Number of output segmentation classes, normally ``4``.
        base_channels: Number of channels in the first encoder stage.

    Input shape:
        ``(batch_size, in_channels, height, width)``.

    Output shape:
        ``(batch_size, num_classes, height, width)``.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 4, base_channels: int = 64) -> None:
        super().__init__()
        if min(in_channels, num_classes, base_channels) <= 0:
            raise ValueError("in_channels, num_classes, and base_channels must be positive")

        c1, c2, c3, c4 = (base_channels * factor for factor in (1, 2, 4, 8))
        self.encoder1 = ConvBlock(in_channels, c1)
        self.encoder2 = ConvBlock(c1, c2)
        self.encoder3 = ConvBlock(c2, c3)
        self.encoder4 = ConvBlock(c3, c4)
        self.bottleneck = ConvBlock(c4, c4 * 2)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.decoder4 = UpBlock(c4 * 2, c4, c4)
        self.decoder3 = UpBlock(c4, c3, c3)
        self.decoder2 = UpBlock(c3, c2, c2)
        self.decoder1 = UpBlock(c2, c1, c1)
        self.head = nn.Conv2d(c1, num_classes, kernel_size=1)
        nn.init.kaiming_normal_(self.head.weight, mode="fan_out", nonlinearity="relu")
        if self.head.bias is not None:
            nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Return per-class logits with the input spatial resolution."""
        skip1 = self.encoder1(x)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        skip4 = self.encoder4(self.pool(skip3))

        x = self.bottleneck(self.pool(skip4))
        x = self.decoder4(x, skip4)
        x = self.decoder3(x, skip3)
        x = self.decoder2(x, skip2)
        x = self.decoder1(x, skip1)
        return self.head(x)
