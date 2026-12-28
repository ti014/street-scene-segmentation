"""Quality checks and colour rendering for Cityscapes image-mask pairs.

``inspect_pair`` reads one pair without the training transforms and reports
hard errors (unreadable file, wrong channels, size mismatch, label ids outside
the Cityscapes range) plus per-class pixel counts on the mapped mask so label
problems can be summarised across a split.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .label_mapping import BACKGROUND, IGNORE_INDEX, PEDESTRIAN, ROAD, VEHICLE, map_label_ids

CLASS_NAMES = {
    ROAD: "road",
    VEHICLE: "vehicle",
    PEDESTRIAN: "pedestrian",
    BACKGROUND: "background",
    IGNORE_INDEX: "ignore",
}

# Road, vehicle and pedestrian reuse the official Cityscapes colours for the
# dominant source label (road, car, person) so figures read like Cityscapes.
CLASS_COLORS = {
    ROAD: (128, 64, 128),
    VEHICLE: (0, 0, 142),
    PEDESTRIAN: (220, 20, 60),
    BACKGROUND: (107, 142, 35),
    IGNORE_INDEX: (0, 0, 0),
}


@dataclass
class PairReport:
    """Result of checking one image-mask pair."""

    image_path: Path
    mask_path: Path
    errors: list[str] = field(default_factory=list)
    image_size: tuple[int, int] | None = None
    class_pixels: dict[int, int] = field(default_factory=dict)

    @property
    def total_pixels(self) -> int:
        return sum(self.class_pixels.values())

    @property
    def ignore_ratio(self) -> float:
        total = self.total_pixels
        return self.class_pixels.get(IGNORE_INDEX, 0) / total if total else 0.0


def inspect_pair(image_path: Path, mask_path: Path) -> PairReport:
    """Check one raw Cityscapes pair and count mapped class pixels."""

    report = PairReport(image_path=image_path, mask_path=mask_path)
    try:
        with Image.open(image_path) as image_file:
            image_file.load()
            image_mode, image_size = image_file.mode, image_file.size
        with Image.open(mask_path) as mask_file:
            label_ids = np.array(mask_file, dtype=np.int16)
    except (OSError, ValueError) as exc:
        report.errors.append(f"unreadable file: {exc}")
        return report

    height, width = image_size[1], image_size[0]
    report.image_size = (height, width)
    if image_mode != "RGB":
        report.errors.append(f"image mode is {image_mode}, expected RGB")
    if label_ids.ndim != 2:
        report.errors.append(f"mask has shape {label_ids.shape}, expected a single channel")
        return report
    if label_ids.shape != (height, width):
        report.errors.append(f"image size {(height, width)} differs from mask size {label_ids.shape}")

    try:
        mask = map_label_ids(label_ids)
    except ValueError:
        invalid = sorted(set(np.unique(label_ids).tolist()) - set(range(-1, 34)))
        report.errors.append(f"mask contains label ids outside -1..33: {invalid}")
        return report

    values, counts = np.unique(mask, return_counts=True)
    report.class_pixels = {int(v): int(c) for v, c in zip(values, counts)}
    return report


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Render a mapped ``[H, W]`` mask as an ``uint8 [H, W, 3]`` colour image."""

    mask = np.asarray(mask)
    unknown = set(np.unique(mask).tolist()) - set(CLASS_COLORS)
    if unknown:
        raise ValueError(f"mask contains values without a colour: {sorted(unknown)}")
    lookup = np.zeros((256, 3), dtype=np.uint8)
    for value, color in CLASS_COLORS.items():
        lookup[value] = color
    return lookup[mask.astype(np.uint8)]


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Blend the colourised mask over an ``uint8 [H, W, 3]`` image; ignore stays unblended."""

    colors = colorize_mask(mask).astype(np.float32)
    blended = (1 - alpha) * image.astype(np.float32) + alpha * colors
    keep = (np.asarray(mask) == IGNORE_INDEX)[..., None]
    return np.where(keep, image, blended.round()).astype(np.uint8)
