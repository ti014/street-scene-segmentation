"""Fast-SCNN architecture for the controlled four-class scratch experiment.

The layout follows Poudel et al., Fast-SCNN (2019), Tables 1--3:
https://arxiv.org/abs/1902.04502. Depthwise separable convolutions omit the
intermediate activation, and feature fusion uses depthwise dilation four.
Pyramid pooling uses PSPNet-style bins (1, 2, 3, 6), each projected to 32
channels before concatenation and a 1x1 projection back to 128 channels.

This implementation returns only the main logits for the repository's CE +
Dice comparison. It does not include the paper's auxiliary training heads or
reproduce its optimizer, augmentation, and 1,000-epoch training recipe.
"""

from __future__ import annotations

from torch import Tensor, cat, nn
from torch.nn import functional as F


class _ConvNormActivation(nn.Sequential):
    """Convolution followed by BatchNorm and, optionally, ReLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        *,
        groups: int = 1,
        dilation: int = 1,
        activation: bool = True,
    ) -> None:
        """Initialize a spatially padded, bias-free convolution."""
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=(kernel_size // 2) * dilation,
                groups=groups,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if activation:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class _DepthwiseSeparableConv(nn.Sequential):
    """Depthwise 3x3 and pointwise 1x1, with no intermediate activation."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        """Initialize the separable convolution specified in section 3.2.1."""
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            _ConvNormActivation(in_channels, out_channels, kernel_size=1),
        )


class _InvertedResidual(nn.Module):
    """Expansion, depthwise convolution, and linear projection (Table 2)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        """Initialize a bottleneck with expansion factor six."""
        super().__init__()
        expanded_channels = in_channels * 6
        self.layers = nn.Sequential(
            _ConvNormActivation(in_channels, expanded_channels, kernel_size=1),
            _ConvNormActivation(
                expanded_channels,
                expanded_channels,
                kernel_size=3,
                stride=stride,
                groups=expanded_channels,
            ),
            _ConvNormActivation(expanded_channels, out_channels, kernel_size=1, activation=False),
        )
        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, x: Tensor) -> Tensor:
        """Return bottleneck features, adding a residual where shapes match."""
        features = self.layers(x)
        return x + features if self.use_residual else features


class _PyramidPooling(nn.Module):
    """Aggregate context in four pooled grids and return 128-channel features."""

    def __init__(self) -> None:
        """Initialize PSPNet-style pooled branches and their final projection."""
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(bin_size),
                _ConvNormActivation(128, 32, kernel_size=1),
            )
            for bin_size in (1, 2, 3, 6)
        )
        self.project = _ConvNormActivation(256, 128, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        """Return context features at the input spatial resolution."""
        size = x.shape[-2:]
        features = [x]
        features.extend(
            F.interpolate(branch(x), size=size, mode="bilinear", align_corners=False)
            for branch in self.branches
        )
        return self.project(cat(features, dim=1))


class _FeatureFusion(nn.Module):
    """Add 1/8-resolution detail and upsampled 1/32-resolution context."""

    def __init__(self) -> None:
        """Initialize Table 3's dilation-four depthwise fusion pathway."""
        super().__init__()
        self.context_depthwise = _ConvNormActivation(
            128, 128, kernel_size=3, groups=128, dilation=4
        )
        self.context_project = _ConvNormActivation(128, 128, kernel_size=1, activation=False)
        self.detail_project = _ConvNormActivation(64, 128, kernel_size=1, activation=False)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, detail: Tensor, context: Tensor) -> Tensor:
        """Return fused features at the detail branch's spatial resolution."""
        context = F.interpolate(context, size=detail.shape[-2:], mode="bilinear", align_corners=False)
        context = self.context_project(self.context_depthwise(context))
        return self.activation(self.detail_project(detail) + context)


class FastSCNN(nn.Module):
    """Fast-SCNN with one main segmentation head and randomly initialized weights.

    Learning to downsample has three stages (32, 48, 64 channels). The global
    extractor has three groups of three inverted residual blocks (64, 96, 128
    channels), then pyramid pooling. Fusion retains the 1/8-resolution detail
    branch. The classifier has two 128-channel separable convolutions, dropout,
    and a linear class projection. Bilinear interpolation restores input size.

    BatchNorm in the 1x1 pooled branch requires at least two images when
    training. Batch-one inference works with ``model.eval()``. The approved
    batch-four experiment has a final batch of three for 2,975 train images.

    Args:
        in_channels: Number of image channels, normally three.
        num_classes: Number of segmentation classes, normally four.
        dropout: Classifier dropout probability, default 0.1.

    Attributes:
        learning_to_downsample: Shared 1/8-resolution feature extractor.
        global_feature_extractor: Context pathway ending at 1/32 resolution.
        feature_fusion: Merge detail and context at 1/8 resolution.
        classifier: Main segmentation head producing unnormalized logits.

    Example:
        ``FastSCNN(num_classes=4).eval()(images)`` maps images of shape
        ``[1, 3, 256, 512]`` to logits of shape ``[1, 4, 256, 512]``.
    """

    def __init__(self, in_channels: int = 3, num_classes: int = 4, dropout: float = 0.1) -> None:
        """Initialize the model without loading pretrained parameters.

        Args:
            in_channels: Positive input channel count.
            num_classes: Positive output class count.
            dropout: Probability of classifier dropout in [0, 1).

        Raises:
            ValueError: If channel counts or dropout are invalid.
        """
        super().__init__()
        if min(in_channels, num_classes) <= 0:
            raise ValueError("in_channels and num_classes must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.learning_to_downsample = nn.Sequential(
            _ConvNormActivation(in_channels, 32, kernel_size=3, stride=2),
            _DepthwiseSeparableConv(32, 48, stride=2),
            _DepthwiseSeparableConv(48, 64, stride=2),
        )
        blocks: list[nn.Module] = []
        current_channels = 64
        for out_channels, first_stride in ((64, 2), (96, 2), (128, 1)):
            for block_index in range(3):
                blocks.append(
                    _InvertedResidual(
                        current_channels, out_channels, first_stride if block_index == 0 else 1
                    )
                )
                current_channels = out_channels
        self.global_feature_extractor = nn.Sequential(*blocks, _PyramidPooling())
        self.feature_fusion = _FeatureFusion()
        self.classifier = nn.Sequential(
            _DepthwiseSeparableConv(128, 128),
            _DepthwiseSeparableConv(128, 128),
            nn.Dropout(p=dropout),
            nn.Conv2d(128, num_classes, kernel_size=1),
        )
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        """Initialize convolution weights and BatchNorm affine parameters."""
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Return main-head logits at the original image resolution.

        Args:
            x: Images with shape ``[batch, in_channels, height, width]``.

        Returns:
            Unnormalized logits with shape ``[batch, num_classes, height, width]``.
            The caller applies CE + Dice during training or argmax in inference.
        """
        size = x.shape[-2:]
        detail = self.learning_to_downsample(x)
        context = self.global_feature_extractor(detail)
        logits = self.classifier(self.feature_fusion(detail, context))
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
