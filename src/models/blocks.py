"""Reusable convolutional building blocks for the CNN U-Net model."""

from __future__ import annotations

from torch import Tensor, nn


class ConvBlock(nn.Module):
    """Apply two convolution, batch-normalization, and ReLU layers.

    The block preserves the input height and width by using a ``3x3`` kernel
    with one-pixel padding. It is used by both the encoder and decoder in the
    U-Net architecture.

    Args:
        in_channels: Number of channels in the input tensor.
        out_channels: Number of channels produced by the block.

    Input shape:
        ``(batch_size, in_channels, height, width)``.

    Output shape:
        ``(batch_size, out_channels, height, width)``.
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("in_channels and out_channels must be positive")

        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Initialize convolution and batch-normalization parameters."""
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Return features with unchanged spatial dimensions."""
        return self.layers(x)
