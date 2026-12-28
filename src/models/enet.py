"""Independent PyTorch ENet implementation for the four-class scratch experiment.

Architecture: Paszke et al. (2016), Table 1 and Figure 2,
https://arxiv.org/abs/1606.02147. Bottlenecks project to one quarter of their
input channels. Asymmetric 5x5 kernels are factorized into linear 5x1 and 1x5
convolutions followed by a single BatchNorm/PReLU, treating the pair as one
main convolution. There are 67 PReLU modules before the decoder, consistent
with the encoder boundary shown in the paper's Figure 3.

Both encoder and decoder use learned per-channel PReLU. Spatial dropout is
0.01 before bottleneck2.0 and 0.1 from bottleneck2.0 onward. Pooling indices
from the two downsampling bottlenecks are reused by max unpooling. The final
class projection is a bare transposed convolution, without normalization or
softmax. Projection convolutions do not use bias.

For odd input sizes, an adaptation pads only the right/bottom with zeros to
a multiple of eight and crops the final logits back, avoiding any image or
logit resizing. The 256x512 experiment requires no such padding. The repository
trains the complete model with its controlled CE + Dice recipe rather than
the paper's separate encoder training and weighted-CE training recipe.
"""

from __future__ import annotations

from torch import Tensor, cat, nn
from torch.nn import functional as F


class _ConvNormPReLU(nn.Sequential):
    """Bias-free convolution, BatchNorm, and optional per-channel PReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        activation: bool = True,
    ) -> None:
        """Initialize one projection or spatial convolution."""
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                      padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        if activation:
            layers.append(nn.PReLU(out_channels))
        super().__init__(*layers)


class _InitialBlock(nn.Module):
    """Concatenate 13 learned features with three pooled RGB channels."""

    def __init__(self) -> None:
        """Initialize the two parallel stride-two pathways."""
        super().__init__()
        self.conv = nn.Conv2d(3, 13, kernel_size=3, stride=2, padding=1, bias=False)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.norm = nn.BatchNorm2d(16)
        self.activation = nn.PReLU(16)

    def forward(self, x: Tensor) -> Tensor:
        """Return 16-channel features at half the padded image resolution."""
        return self.activation(self.norm(cat((self.conv(x), self.pool(x)), dim=1)))


class _RegularBottleneck(nn.Module):
    """Residual bottleneck with regular, dilated, or factorized 5x5 spatial filters."""

    def __init__(self, channels: int, dropout: float,
                 dilation: int = 1, asymmetric: bool = False) -> None:
        """Initialize a quarter-width convolutional extension branch."""
        super().__init__()
        internal = channels // 4
        self.project = _ConvNormPReLU(channels, internal, kernel_size=1)
        if asymmetric:
            self.spatial = nn.Sequential(
                nn.Conv2d(internal, internal, (5, 1), padding=(2, 0), bias=False),
                nn.Conv2d(internal, internal, (1, 5), padding=(0, 2), bias=False),
                nn.BatchNorm2d(internal),
                nn.PReLU(internal),
            )
        else:
            self.spatial = _ConvNormPReLU(
                internal, internal, kernel_size=3, padding=dilation, dilation=dilation
            )
        self.expand = _ConvNormPReLU(internal, channels, kernel_size=1, activation=False)
        self.dropout = nn.Dropout2d(dropout)
        self.activation = nn.PReLU(channels)

    def forward(self, x: Tensor) -> Tensor:
        """Return refined features with a learned activation after residual addition."""
        extension = self.dropout(self.expand(self.spatial(self.project(x))))
        return self.activation(x + extension)


class _DownsamplingBottleneck(nn.Module):
    """Parallel max pooling and a stride-two projected convolutional extension."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        """Initialize channel expansion and retain pooling indices for the decoder."""
        super().__init__()
        internal = in_channels // 4
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)
        self.extension = nn.Sequential(
            _ConvNormPReLU(in_channels, internal, kernel_size=2, stride=2),
            _ConvNormPReLU(internal, internal, kernel_size=3, padding=1),
            _ConvNormPReLU(internal, out_channels, kernel_size=1, activation=False),
            nn.Dropout2d(dropout),
        )
        self.out_channels = out_channels
        self.activation = nn.PReLU(out_channels)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Return downsampled features and indices for the original input channels."""
        main, indices = self.pool(x)
        main = F.pad(main, (0, 0, 0, 0, 0, self.out_channels - x.shape[1]))
        return self.activation(main + self.extension(x)), indices


class _UpsamplingBottleneck(nn.Module):
    """Fuse max-unpooled features with a learned transposed-convolution extension."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        """Initialize channel reduction before unpooling and the learned upsampler."""
        super().__init__()
        internal = in_channels // 4
        self.main_project = _ConvNormPReLU(in_channels, out_channels, kernel_size=1, activation=False)
        self.unpool = nn.MaxUnpool2d(kernel_size=2, stride=2)
        self.project = _ConvNormPReLU(in_channels, internal, kernel_size=1)
        self.transpose = nn.ConvTranspose2d(internal, internal, kernel_size=3, stride=2,
                                            padding=1, output_padding=1, bias=False)
        self.transpose_norm = nn.BatchNorm2d(internal)
        self.transpose_activation = nn.PReLU(internal)
        self.expand = _ConvNormPReLU(internal, out_channels, kernel_size=1, activation=False)
        self.dropout = nn.Dropout2d(0.1)
        self.activation = nn.PReLU(out_channels)

    def forward(self, x: Tensor, indices: Tensor, output_size: tuple[int, ...]) -> Tensor:
        """Return features at the saved encoder resolution without interpolation."""
        main = self.unpool(self.main_project(x), indices, output_size=list(output_size))
        extension = self.project(x)
        extension = self.transpose(extension, output_size=list(output_size[-2:]))
        extension = self.transpose_activation(self.transpose_norm(extension))
        extension = self.dropout(self.expand(extension))
        return self.activation(main + extension)


def _context_stage() -> nn.Sequential:
    """Build eight context blocks in the order defined by Table 1."""
    return nn.Sequential(
        _RegularBottleneck(128, 0.1),
        _RegularBottleneck(128, 0.1, dilation=2),
        _RegularBottleneck(128, 0.1, asymmetric=True),
        _RegularBottleneck(128, 0.1, dilation=4),
        _RegularBottleneck(128, 0.1),
        _RegularBottleneck(128, 0.1, dilation=8),
        _RegularBottleneck(128, 0.1, asymmetric=True),
        _RegularBottleneck(128, 0.1, dilation=16),
    )


class ENet(nn.Module):
    """ENet with the asymmetric encoder/decoder layout and scratch initialization.

    Args:
        in_channels: RGB input channel count; must be three for the initial block.
        num_classes: Positive output class count, normally four.

    Attributes:
        initial: Conv13 plus pooled RGB3 producing 16 half-resolution channels.
        down1: Downsample 16 to 64 channels and save the first pooling indices.
        stage1: Four regular quarter-resolution bottlenecks with 64 channels.
        down2: Downsample 64 to 128 channels and save the second pooling indices.
        stage2: Eight regular, dilated, and asymmetric eighth-resolution blocks.
        stage3: Repeat the eight context blocks without another downsampling.
        up4: Unpool 128 to 64 channels at quarter resolution.
        stage4: Two regular 64-channel decoder bottlenecks.
        up5: Unpool 64 to 16 channels at half resolution.
        stage5: One regular 16-channel decoder bottleneck.
        head: Bare transposed convolution returning full-resolution class logits.

    Example:
        ``ENet(num_classes=4).eval()(images)`` maps ``[1, 3, 256, 512]`` to
        unnormalized logits of shape ``[1, 4, 256, 512]``.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 4) -> None:
        """Initialize ENet without loading pretrained parameters.

        Args:
            in_channels: Must be three, matching the paper's initial block.
            num_classes: Positive number of segmentation logit channels.

        Raises:
            ValueError: If the input is not RGB or class count is invalid.
        """
        super().__init__()
        if in_channels != 3:
            raise ValueError("ENet initial block requires three RGB input channels")
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        self.initial = _InitialBlock()
        self.down1 = _DownsamplingBottleneck(16, 64, 0.01)
        self.stage1 = nn.Sequential(*(_RegularBottleneck(64, 0.01) for _ in range(4)))
        self.down2 = _DownsamplingBottleneck(64, 128, 0.1)
        self.stage2 = _context_stage()
        self.stage3 = _context_stage()
        self.up4 = _UpsamplingBottleneck(128, 64)
        self.stage4 = nn.Sequential(*(_RegularBottleneck(64, 0.1) for _ in range(2)))
        self.up5 = _UpsamplingBottleneck(64, 16)
        self.stage5 = _RegularBottleneck(16, 0.1)
        self.head = nn.ConvTranspose2d(16, num_classes, kernel_size=3, stride=2,
                                       padding=1, output_padding=1)
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        """Initialize convolution weights, BatchNorm affine terms, and PReLU slopes."""
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(module.weight, a=0.25, mode="fan_out", nonlinearity="leaky_relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.PReLU):
            nn.init.constant_(module.weight, 0.25)

    def forward(self, x: Tensor) -> Tensor:
        """Return four-class logits at input resolution, cropping optional padding.

        Args:
            x: RGB images with shape ``[batch, 3, height, width]``.

        Returns:
            Unnormalized logits with shape ``[batch, num_classes, height, width]``.
        """
        height, width = x.shape[-2:]
        padded = F.pad(x, (0, (-width) % 8, 0, (-height) % 8))
        x = self.initial(padded)
        initial_size = tuple(x.shape)
        x, indices1 = self.down1(x)
        x = self.stage1(x)
        stage1_size = tuple(x.shape)
        x, indices2 = self.down2(x)
        x = self.stage3(self.stage2(x))
        x = self.stage4(self.up4(x, indices2, stage1_size))
        x = self.stage5(self.up5(x, indices1, initial_size))
        logits = self.head(x, output_size=list(padded.shape[-2:]))
        return logits[:, :, :height, :width]
