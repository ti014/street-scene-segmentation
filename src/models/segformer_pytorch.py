"""SegFormer-B0/B1 (MiT encoder + all-MLP decoder) written in plain PyTorch.

The layout follows the original MiT-B0/SegFormer head so the parameter count
matches the reference model (3,715,172 parameters for four classes). Weights
are randomly initialised; no pretrained checkpoint is loaded.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

EMBED_DIMS = (32, 64, 160, 256)
PATCH_SIZES = (7, 3, 3, 3)
STRIDES = (4, 2, 2, 2)
DEPTHS = (2, 2, 2, 2)
NUM_HEADS = (1, 2, 5, 8)
SR_RATIOS = (8, 4, 2, 1)
MLP_RATIO = 4
DROP_PATH_RATE = 0.1
DECODER_DIM = 256
LAYER_NORM_EPS = 1e-6


class DropPath(nn.Module):
    """Stochastic depth: drop the whole residual branch per sample in training."""

    def __init__(self, probability: float = 0.0) -> None:
        super().__init__()
        if not 0 <= probability < 1:
            raise ValueError("drop path probability must lie in [0, 1)")
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.probability == 0:
            return x
        keep = 1 - self.probability
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class OverlapPatchEmbed(nn.Module):
    """Strided convolution with overlapping windows, then LayerNorm on tokens."""

    def __init__(self, in_channels: int, embed_dim: int, patch_size: int, stride: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, patch_size, stride, padding=patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim, eps=LAYER_NORM_EPS)

    def forward(self, x: Tensor) -> tuple[Tensor, int, int]:
        x = self.proj(x)
        height, width = x.shape[-2:]
        return self.norm(x.flatten(2).transpose(1, 2)), height, width


class EfficientSelfAttention(nn.Module):
    """Multi-head attention whose keys/values are spatially reduced by ``sr_ratio``."""

    def __init__(self, dim: int, num_heads: int, sr_ratio: int) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        batch, tokens, dim = x.shape
        head_dim = dim // self.num_heads
        q = self.q(x).reshape(batch, tokens, self.num_heads, head_dim).transpose(1, 2)
        if self.sr_ratio > 1:
            reduced = x.transpose(1, 2).reshape(batch, dim, height, width)
            reduced = self.sr(reduced).flatten(2).transpose(1, 2)
            x = self.norm(reduced)
        k, v = self.kv(x).reshape(batch, -1, 2, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        attention = (q @ k.transpose(-2, -1) * self.scale).softmax(dim=-1)
        out = (attention @ v).transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj(out)


class MixFFN(nn.Module):
    """Linear → depth-wise 3×3 conv → GELU → Linear; the conv supplies position cues."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        x = self.fc1(x)
        batch, _, channels = x.shape
        x = x.transpose(1, 2).reshape(batch, channels, height, width)
        x = self.dwconv(x).flatten(2).transpose(1, 2)
        return self.fc2(self.act(x))


class TransformerBlock(nn.Module):
    """Pre-norm block: LN → attention → residual, LN → Mix-FFN → residual."""

    def __init__(self, dim: int, num_heads: int, sr_ratio: int, drop_path: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
        self.attn = EfficientSelfAttention(dim, num_heads, sr_ratio)
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
        self.mlp = MixFFN(dim, dim * MLP_RATIO)

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), height, width))
        return x + self.drop_path(self.mlp(self.norm2(x), height, width))


class MixTransformerStage(nn.Module):
    """Patch embedding, transformer blocks, and the stage-final LayerNorm."""

    def __init__(self, in_channels: int, dim: int, patch_size: int, stride: int, depth: int,
                 num_heads: int, sr_ratio: int, drop_paths: list[float]) -> None:
        super().__init__()
        self.patch_embed = OverlapPatchEmbed(in_channels, dim, patch_size, stride)
        self.blocks = nn.ModuleList(
            TransformerBlock(dim, num_heads, sr_ratio, drop_paths[index]) for index in range(depth)
        )
        self.norm = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)

    def forward(self, x: Tensor) -> Tensor:
        x, height, width = self.patch_embed(x)
        for block in self.blocks:
            x = block(x, height, width)
        x = self.norm(x)
        return x.transpose(1, 2).reshape(x.shape[0], -1, height, width)


class SegFormerB0(nn.Module):
    """SegFormer-B0 trained from scratch for ``num_classes`` segmentation.

    Subclasses change the MiT variant through ``embed_dims``, ``depths`` and
    ``num_heads``; the patch sizes, strides, reduction ratios and decoder are
    shared by MiT-B0 and MiT-B1.

    Input shape:
        ``(batch_size, 3, height, width)``.

    Output shape:
        ``(batch_size, num_classes, height, width)``; the decoder predicts at
        stride 4 and the logits are bilinearly upsampled to the input size.
    """

    embed_dims = EMBED_DIMS
    depths = DEPTHS
    num_heads = NUM_HEADS

    def __init__(self, num_classes: int = 4, in_channels: int = 3) -> None:
        super().__init__()
        if min(num_classes, in_channels) <= 0:
            raise ValueError("num_classes and in_channels must be positive")
        drop_paths = torch.linspace(0, DROP_PATH_RATE, sum(self.depths)).tolist()
        stages = []
        previous = in_channels
        for index, dim in enumerate(self.embed_dims):
            start = sum(self.depths[:index])
            stages.append(MixTransformerStage(
                previous, dim, PATCH_SIZES[index], STRIDES[index], self.depths[index],
                self.num_heads[index], SR_RATIOS[index], drop_paths[start:start + self.depths[index]],
            ))
            previous = dim
        self.stages = nn.ModuleList(stages)

        self.linear_c = nn.ModuleList(nn.Linear(dim, DECODER_DIM) for dim in self.embed_dims)
        self.linear_fuse = nn.Sequential(
            nn.Conv2d(DECODER_DIM * len(self.embed_dims), DECODER_DIM, kernel_size=1, bias=False),
            nn.BatchNorm2d(DECODER_DIM),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(0.1)
        self.linear_pred = nn.Conv2d(DECODER_DIM, num_classes, kernel_size=1)
        self.apply(_init_weights)

    def forward(self, x: Tensor) -> Tensor:
        """Return per-class logits with the input spatial resolution."""
        logits = self.linear_pred(self.dropout(self.decode(x)))
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def decode(self, x: Tensor) -> Tensor:
        """Return the fused ``DECODER_DIM``-channel decoder features at stride 4."""
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)

        target_size = features[0].shape[-2:]
        decoded = []
        for feature, linear in zip(features, self.linear_c):
            projected = linear(feature.flatten(2).transpose(1, 2))
            projected = projected.transpose(1, 2).reshape(feature.shape[0], -1, *feature.shape[-2:])
            if projected.shape[-2:] != target_size:
                projected = F.interpolate(projected, size=target_size, mode="bilinear", align_corners=False)
            decoded.append(projected)
        # The reference head concatenates from the deepest stage to the shallowest.
        return self.linear_fuse(torch.cat(decoded[::-1], dim=1))


class SegFormerB1(SegFormerB0):
    """SegFormer-B1: MiT-B1 encoder (channels 64/128/320/512) with the same 256-d head.

    13.68M parameters for four classes, matching the reference MiT-B1 layout
    (``nvidia/mit-b1``: depths 2/2/2/2, heads 1/2/5/8, sr 8/4/2/1).
    """

    embed_dims = (64, 128, 320, 512)


HR_REDUCED_DIM = 64
HR_DETAIL_DIM = 32


def _conv_bn_relu(in_channels: int, out_channels: int, kernel_size: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=kernel_size // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SegFormerB0HR(SegFormerB0):
    """X05 variant: SegFormer-B0 plus a stride-2 detail branch from the input image.

    The MiT-B0 encoder and all-MLP decoder are unchanged. The stride-4 decoder
    output is reduced to 64 channels, upsampled to stride 2, concatenated with
    32 detail channels computed directly from the image, refined by one 3×3
    convolution, and classified at stride 2 before bilinear upsampling. This is
    not the reference SegFormer head; it targets coarse pedestrian boundaries.
    """

    def __init__(self, num_classes: int = 4, in_channels: int = 3) -> None:
        super().__init__(num_classes, in_channels)
        del self.linear_pred
        self.reduce = _conv_bn_relu(DECODER_DIM, HR_REDUCED_DIM, 1)
        self.detail = nn.Sequential(
            _conv_bn_relu(in_channels, HR_DETAIL_DIM, 3, stride=2),
            _conv_bn_relu(HR_DETAIL_DIM, HR_DETAIL_DIM, 3),
        )
        self.fuse = _conv_bn_relu(HR_REDUCED_DIM + HR_DETAIL_DIM, HR_REDUCED_DIM, 3)
        self.classifier = nn.Conv2d(HR_REDUCED_DIM, num_classes, kernel_size=1)
        for module in (self.reduce, self.detail, self.fuse, self.classifier):
            module.apply(_init_weights)

    def forward(self, x: Tensor) -> Tensor:
        """Return per-class logits with the input spatial resolution."""
        detail = self.detail(x)
        coarse = self.reduce(self.dropout(self.decode(x)))
        coarse = F.interpolate(coarse, size=detail.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.classifier(self.fuse(torch.cat((coarse, detail), dim=1)))
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


def _init_weights(module: nn.Module) -> None:
    """Reference SegFormer initialisation for a randomly initialised model."""
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv2d):
        fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels // module.groups
        nn.init.normal_(module.weight, 0, math.sqrt(2.0 / fan_out))
        if module.bias is not None:
            nn.init.zeros_(module.bias)
