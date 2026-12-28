"""U-Net decoder on a ResNet-18 encoder (X08 size-matched CNN for SegFormer-B1)."""

from __future__ import annotations

from torch import Tensor, nn
from torchvision.models import resnet18

from .blocks import ConvBlock
from .unet import UpBlock

DECODER_CHANNELS = (256, 128, 64, 64, 32)


class ResNet18UNet(nn.Module):
    """U-Net whose encoder is torchvision ResNet-18 without ``avgpool``/``fc``.

    Skips come from the stem (64 channels, stride 2) and ``layer1``–``layer3``
    (64/128/256 channels, strides 4/8/16); ``layer4`` (512, stride 32) is the
    bottleneck. The encoder is randomly initialised here; ImageNet weights are
    loaded by :func:`src.models.pretrained.load_imagenet_encoder` on request.
    """

    def __init__(self, num_classes: int = 4) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        self.encoder = resnet18(weights=None)
        del self.encoder.avgpool, self.encoder.fc
        c4, c3, c2, c1, c0 = DECODER_CHANNELS
        self.decoder4 = UpBlock(512, 256, c4)
        self.decoder3 = UpBlock(c4, 128, c3)
        self.decoder2 = UpBlock(c3, 64, c2)
        self.decoder1 = UpBlock(c2, 64, c1)
        self.up0 = nn.ConvTranspose2d(c1, c0, kernel_size=2, stride=2)
        self.refine0 = ConvBlock(c0, c0)
        self.head = nn.Conv2d(c0, num_classes, kernel_size=1)
        nn.init.kaiming_normal_(self.head.weight, mode="fan_out", nonlinearity="relu")
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Return per-class logits with the input spatial resolution."""
        input_size = x.shape[-2:]
        encoder = self.encoder
        stem = encoder.relu(encoder.bn1(encoder.conv1(x)))
        skip1 = encoder.layer1(encoder.maxpool(stem))
        skip2 = encoder.layer2(skip1)
        skip3 = encoder.layer3(skip2)
        x = encoder.layer4(skip3)
        x = self.decoder4(x, skip3)
        x = self.decoder3(x, skip2)
        x = self.decoder2(x, skip1)
        x = self.decoder1(x, stem)
        x = self.up0(x)
        if x.shape[-2:] != input_size:
            x = nn.functional.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
        return self.head(self.refine0(x))
