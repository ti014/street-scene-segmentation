"""Loss functions for four-class semantic segmentation."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import validate_class_weights


class SegmentationCrossEntropyLoss(nn.Module):
    """Cross-Entropy loss that safely ignores invalid mask pixels.

    The loss is averaged over valid target weights (valid pixel count without
    class weights), matching PyTorch's weighted mean. If a crop contains only
    ``ignore_index`` pixels, it returns a differentiable zero instead of the
    ``NaN`` produced by PyTorch's mean reduction over an empty set.
    """

    def __init__(self, ignore_index: int = 255,
                 class_weights: tuple[float, ...] | list[float] | None = None) -> None:
        super().__init__()
        if not 0 <= ignore_index <= 255:
            raise ValueError("ignore_index must be in the uint8 range")
        self.ignore_index = ignore_index
        values = validate_class_weights(class_weights)
        weights = torch.tensor(values, dtype=torch.float32) if values is not None else None
        if weights is not None and (not torch.isfinite(weights).all() or not (weights > 0).all()):
            raise ValueError("class_weights must be finite positive float32 values")
        self.register_buffer("class_weights", weights)

    def normalization_weight(self, target: Tensor) -> float:
        """Return the denominator for combining weighted batch losses exactly."""
        valid = target != self.ignore_index
        if self.class_weights is None:
            return float(valid.sum().item())
        weights = self.class_weights.to(target.device)
        return float(weights[target[valid]].sum().item())

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        """Return mean pixel loss for ``logits [B,C,H,W]`` and ``target [B,H,W]``."""
        if logits.ndim != 4 or target.ndim != 3:
            raise ValueError("logits must be [B,C,H,W] and target must be [B,H,W]")
        if logits.shape[0] != target.shape[0] or logits.shape[-2:] != target.shape[-2:]:
            raise ValueError("logits and target must have matching batch and spatial dimensions")
        if target.dtype != torch.long:
            raise TypeError("target must have dtype torch.long")
        if self.class_weights is not None and len(self.class_weights) != logits.shape[1]:
            raise ValueError("class_weights must contain one weight per logit class")

        valid = target != self.ignore_index
        if not torch.any(valid):
            return logits.sum() * 0.0

        per_pixel = F.cross_entropy(
            logits,
            target,
            weight=(self.class_weights.to(device=logits.device, dtype=logits.dtype)
                    if self.class_weights is not None else None),
            ignore_index=self.ignore_index,
            reduction="none",
        )
        if self.class_weights is None:
            return per_pixel[valid].mean()
        return per_pixel[valid].sum() / self.normalization_weight(target)


class SegmentationCrossEntropyDiceLoss(SegmentationCrossEntropyLoss):
    """Unweighted CE plus batch soft Dice, each with coefficient one.

    Dice pools valid pixels across batch/spatial dimensions, then averages all
    classes (including absent classes and background). For each class it uses
    ``1 - (2 * intersection + 1e-5) / (prediction_sum + target_sum + 1e-5)``.
    Epoch logging weights each batch objective by valid pixel count; this is
    not a Dice ratio computed over the full epoch. Batch partition matters.
    """

    smooth = 1e-5

    def __init__(self, ignore_index: int = 255) -> None:
        super().__init__(ignore_index=ignore_index)

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        """Exclude ignore pixels from both terms, including Dice denominators."""
        ce = super().forward(logits, target)
        valid = target != self.ignore_index
        if not torch.any(valid):
            return ce
        probabilities = F.softmax(logits, dim=1)
        safe_target = target.masked_fill(~valid, 0)
        one_hot = F.one_hot(safe_target, num_classes=logits.shape[1]).permute(0, 3, 1, 2)
        mask = valid.unsqueeze(1)
        probabilities = probabilities * mask
        one_hot = one_hot.to(logits.dtype) * mask
        dimensions = (0, 2, 3)
        intersection = (probabilities * one_hot).sum(dim=dimensions)
        denominator = probabilities.sum(dim=dimensions) + one_hot.sum(dim=dimensions)
        dice = 1 - ((2 * intersection + self.smooth) / (denominator + self.smooth)).mean()
        return ce + dice


def build_loss(ignore_index: int = 255,
               class_weights: tuple[float, ...] | list[float] | None = None,
               loss: str = "cross_entropy") -> SegmentationCrossEntropyLoss:
    """Create the accepted CE or unweighted CE + Dice training objective."""
    if loss == "ce_dice":
        if class_weights is not None:
            raise ValueError("ce_dice uses unweighted CE; remove class_weights")
        return SegmentationCrossEntropyDiceLoss(ignore_index=ignore_index)
    if loss != "cross_entropy":
        raise ValueError("loss must be cross_entropy or ce_dice")
    return SegmentationCrossEntropyLoss(ignore_index=ignore_index, class_weights=class_weights)
