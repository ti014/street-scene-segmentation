"""Dataset-level semantic segmentation metrics, excluding ignored targets."""

from __future__ import annotations

import torch
from torch import Tensor


class SegmentationMetrics:
    """Accumulate counts with target classes in rows and predictions in columns.

    A class absent from both targets and predictions has undefined IoU (None)
    and is excluded from mIoU. A predicted-only class has IoU zero. No valid
    pixels yields None for all scores, never an artificial perfect score.
    """

    def __init__(self, num_classes: int, ignore_index: int = 255,
                 device: str | torch.device = "cpu") -> None:
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
            raise ValueError("num_classes must be a positive integer")
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    @torch.no_grad()
    def update(self, prediction: Tensor, target: Tensor) -> None:
        """Accumulate integer label maps with equal shapes; ignore target 255."""
        if prediction.shape != target.shape:
            raise ValueError("prediction and target must have matching shapes")
        if prediction.dtype != torch.long or target.dtype != torch.long:
            raise TypeError("prediction and target must have dtype torch.long")
        valid = target != self.ignore_index
        actual = target[valid].to(self.confusion.device)
        predicted = prediction[valid].to(self.confusion.device)
        if actual.numel() == 0:
            return
        if bool(((actual < 0) | (actual >= self.num_classes) |
                 (predicted < 0) | (predicted >= self.num_classes)).any()):
            raise ValueError("labels must lie in [0, num_classes) except ignored targets")
        counts = torch.bincount(actual * self.num_classes + predicted,
                                minlength=self.num_classes ** 2)
        self.confusion += counts.reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict[str, object]:
        """Return IoU per class, mIoU, pixel accuracy and the confusion counts."""
        counts = self.confusion.cpu().double()
        true_positive = counts.diag()
        union = counts.sum(0) + counts.sum(1) - true_positive
        iou = [float(tp / size) if size > 0 else None
               for tp, size in zip(true_positive, union)]
        present_iou = [value for value in iou if value is not None]
        total = counts.sum().item()
        return {
            "iou": iou,
            "miou": sum(present_iou) / len(present_iou) if present_iou else None,
            "pixel_accuracy": float(true_positive.sum().item() / total) if total else None,
            "confusion_matrix": self.confusion.cpu().tolist(),
        }
