"""U-Net decoder on a MobileNetV2 encoder (X06 pretrained comparison)."""

from __future__ import annotations

from torch import Tensor, nn
from torchvision.models import mobilenet_v2

from .blocks import ConvBlock
from .unet import UpBlock

# Indices of ``mobilenet_v2().features`` whose outputs feed the decoder, with
# their channels and stride: 16@2, 24@4, 32@8, 96@16, 320@32. The final 1×1
# expansion to 1280 channels (``features[18]``) is classification-specific and
# is not used.
SKIP_INDICES = (1, 3, 6, 13)
ENCODER_DEPTH = 18
SKIP_CHANNELS = (16, 24, 32, 96)
BOTTLENECK_CHANNELS = 320
DECODER_CHANNELS = (128, 64, 32, 24, 16)


class MobileNetV2UNet(nn.Module):
    """U-Net whose encoder is torchvision MobileNetV2 ``features[:18]``.

    The encoder is randomly initialised here; ImageNet weights are loaded by
    :func:`src.models.pretrained.load_imagenet_encoder` when a run requests them.

    Input shape:
        ``(batch_size, 3, height, width)``.

    Output shape:
        ``(batch_size, num_classes, height, width)``.
    """

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.encoder = mobilenet_v2(weights=None).features[:ENCODER_DEPTH]
        c4, c3, c2, c1, c0 = DECODER_CHANNELS
        self.decoder4 = UpBlock(BOTTLENECK_CHANNELS, SKIP_CHANNELS[3], c4)
        self.decoder3 = UpBlock(c4, SKIP_CHANNELS[2], c3)
        self.decoder2 = UpBlock(c3, SKIP_CHANNELS[1], c2)
        self.decoder1 = UpBlock(c2, SKIP_CHANNELS[0], c1)
        self.up0 = nn.ConvTranspose2d(c1, c0, kernel_size=2, stride=2)
        self.refine0 = ConvBlock(c0, c0)
        self.head = nn.Conv2d(c0, num_classes, kernel_size=1)
        nn.init.kaiming_normal_(self.head.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Return per-class logits with the input spatial resolution."""
        input_size = x.shape[-2:]
        skips = []
        for index, layer in enumerate(self.encoder):
            x = layer(x)
            if index in SKIP_INDICES:
                skips.append(x)
        x = self.decoder4(x, skips[3])
        x = self.decoder3(x, skips[2])
        x = self.decoder2(x, skips[1])
        x = self.decoder1(x, skips[0])
        x = self.up0(x)
        if x.shape[-2:] != input_size:
            x = nn.functional.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return self.head(self.refine0(x))
