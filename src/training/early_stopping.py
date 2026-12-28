"""Optional mIoU early stopping with replayable patience for resumed training.

The stopping anchor advances only when the validation mIoU exceeds its previous
anchor by more than min_delta. Checkpoint selection remains independently based
on the largest actual mIoU, including improvements smaller than min_delta.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EarlyStoppingConfig:
    """Configure optional validation-mIoU stopping without changing updates.

    Args:
        patience: Number of consecutive eligible epochs without significant gain.
        min_delta: Required absolute mIoU gain; 0.001 means 0.1 percentage points.
        start_epoch: First eligible epoch, one-based and inclusive.

    Example:
        ``EarlyStoppingConfig(patience=10, min_delta=0.001, start_epoch=30)``
        starts the patience counter after its anchor is set at epoch 30.
    """

    patience: int = 10
    min_delta: float = 0.001
    start_epoch: int = 30

    def __post_init__(self) -> None:
        """Reject malformed stopping rules before training starts."""
        if isinstance(self.patience, bool) or not isinstance(self.patience, int) or self.patience < 1:
            raise ValueError("early_stopping.patience must be a positive integer")
        if (isinstance(self.min_delta, bool) or not isinstance(self.min_delta, (int, float))
                or not math.isfinite(float(self.min_delta)) or self.min_delta < 0):
            raise ValueError("early_stopping.min_delta must be finite and non-negative")
        if (isinstance(self.start_epoch, bool) or not isinstance(self.start_epoch, int)
                or self.start_epoch < 1):
            raise ValueError("early_stopping.start_epoch must be a positive one-based epoch")

    @classmethod
    def from_mapping(cls, raw: object) -> "EarlyStoppingConfig":
        """Parse the optional nested YAML policy with strict field validation.

        Args:
            raw: Mapping containing patience, min_delta, and start_epoch.

        Returns:
            A validated early stopping policy.

        Raises:
            ValueError: If raw is not a mapping or contains unknown policy keys.
        """
        if not isinstance(raw, Mapping):
            raise ValueError("early_stopping must be a mapping or null")
        unknown = set(raw).difference({"patience", "min_delta", "start_epoch"})
        if unknown:
            raise ValueError("unknown early_stopping keys: " + ", ".join(sorted(map(str, unknown))))
        return cls(**raw)


class EarlyStoppingTracker:
    """Track significant gains and reconstruct patience from saved mIoU history.

    The first eligible metric establishes an anchor with wait zero. A score must
    be strictly greater than anchor + min_delta to reset patience. Ten failed
    eligible epochs after an epoch-30 anchor therefore stop at epoch 40 when
    patience is ten. This tracker does not choose or restore checkpoint weights.

    Attributes:
        config: Validated stopping policy.
        wait: Consecutive eligible epochs without a significant improvement.
        best_anchor: Last metric which reset patience, or None before eligibility.
        best_anchor_epoch: Epoch of the current anchor, or None.
        stopped_epoch: Epoch that exhausted patience, or None.
        last_observed_epoch: Last epoch consumed, including warmup epochs.
    """

    def __init__(self, config: EarlyStoppingConfig) -> None:
        """Initialize an empty tracker.

        Args:
            config: Validated early stopping policy.
        """
        self.config = config
        self.wait = 0
        self.best_anchor: float | None = None
        self.best_anchor_epoch: int | None = None
        self.stopped_epoch: int | None = None
        self.last_observed_epoch = 0

    def observe(self, epoch: int, score: float | None) -> bool:
        """Consume one epoch and indicate whether patience has been exhausted.

        Args:
            epoch: Next consecutive one-based epoch.
            score: Finite validation mIoU for eligible epochs; warmup may be None.

        Returns:
            True if the stopping condition was reached at this epoch.

        Raises:
            ValueError: If epochs are not consecutive or an eligible score is invalid.
        """
        if self.stopped_epoch is not None:
            raise ValueError("early stopping has already been reached")
        if isinstance(epoch, bool) or epoch != self.last_observed_epoch + 1:
            raise ValueError("early stopping epochs must be consecutive and one-based")
        self.last_observed_epoch = epoch
        if epoch < self.config.start_epoch:
            return False
        if (isinstance(score, bool) or not isinstance(score, (int, float))
                or not math.isfinite(float(score))):
            raise ValueError(f"early stopping requires finite val_miou at epoch {epoch}")
        score = float(score)
        if self.best_anchor is None or score > self.best_anchor + self.config.min_delta:
            self.best_anchor = score
            self.best_anchor_epoch = epoch
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.config.patience:
                self.stopped_epoch = epoch
        return self.stopped_epoch is not None

    def replay(self, scores: Sequence[float | None]) -> None:
        """Replay a complete history from epoch one without resetting patience.

        Args:
            scores: Saved val_miou values ordered from epoch one.

        Raises:
            ValueError: If called on a used tracker or eligible history is invalid.
        """
        if self.last_observed_epoch:
            raise ValueError("replay requires a new early stopping tracker")
        for epoch, score in enumerate(scores, 1):
            if self.observe(epoch, score):
                break

    @classmethod
    def from_history(cls, config: EarlyStoppingConfig,
                     scores: Sequence[float | None]) -> "EarlyStoppingTracker":
        """Build a tracker with its patience recovered from saved history.

        Args:
            config: Validated stopping policy.
            scores: Complete val_miou history ordered from epoch one.

        Returns:
            A tracker containing the recovered anchor, wait, and stopping epoch.
        """
        tracker = cls(config)
        tracker.replay(scores)
        return tracker

    def summary(self) -> dict[str, Any]:
        """Return serializable stopping state for CLI summaries.

        Returns:
            Policy, anchor, patience count, and stopping epoch. None stopping
            epoch means the configured condition has not been reached.
        """
        return {
            "metric": "val_miou", "mode": "max",
            "patience": self.config.patience, "min_delta": self.config.min_delta,
            "start_epoch": self.config.start_epoch, "wait": self.wait,
            "best_anchor": self.best_anchor, "best_anchor_epoch": self.best_anchor_epoch,
            "stopped_epoch": self.stopped_epoch, "last_observed_epoch": self.last_observed_epoch,
        }
