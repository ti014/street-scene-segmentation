"""Paired image-mask resize and augmentation for ``CityscapesDataset``.

Every transform receives the RGB image as ``uint8 [H, W, 3]`` and the mapped
mask as ``uint8 [H, W]`` and returns both with the same spatial size. Images
are resized with bilinear interpolation; masks always use nearest-neighbor so
no new label values (for example between ``3`` and ``255``) are created.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image

from .dataset import PairTransform

DEFAULT_IMAGE_SIZE = (256, 512)


class Compose:
    """Apply paired transforms in order."""

    def __init__(self, transforms: Sequence[PairTransform]) -> None:
        self.transforms = list(transforms)

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        for transform in self.transforms:
            image, mask = transform(image, mask)
        return image, mask


class Resize:
    """Resize to ``(height, width)``: bilinear for the image, nearest for the mask."""

    def __init__(self, size: Sequence[int] = DEFAULT_IMAGE_SIZE) -> None:
        height, width = size
        self.size = (int(height), int(width))

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height, width = self.size
        resized_image = Image.fromarray(image).resize((width, height), Image.Resampling.BILINEAR)
        resized_mask = Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST)
        return np.array(resized_image), np.array(resized_mask)


class RandomHorizontalFlip:
    """Flip image and mask left-right together with probability ``p``.

    Randomness comes from ``torch`` so each ``DataLoader`` worker draws an
    independent, seedable stream; pass ``generator`` for deterministic tests.
    """

    def __init__(self, p: float = 0.5, generator: torch.Generator | None = None) -> None:
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be between 0 and 1, got {p}")
        self.p = p
        self.generator = generator

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if torch.rand(1, generator=self.generator).item() < self.p:
            return image[:, ::-1], mask[:, ::-1]
        return image, mask


class RandomZoomCrop:
    """Zoom in by a random factor in ``[min_scale, max_scale]`` and crop back.

    The image is enlarged with bilinear interpolation and the mask with
    nearest-neighbor, then a random window of the original size is cut out, so
    small objects appear larger while labels (including 255) stay unchanged.
    Only zooming in (``min_scale >= 1``) is supported; no padding is invented.
    """

    def __init__(self, min_scale: float = 1.0, max_scale: float = 2.0,
                 generator: torch.Generator | None = None) -> None:
        if not 1.0 <= min_scale <= max_scale:
            raise ValueError(f"scales must satisfy 1 <= min_scale <= max_scale, got {min_scale}, {max_scale}")
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.generator = generator

    def __call__(self, image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        height, width = mask.shape
        scale = self.min_scale + (self.max_scale - self.min_scale) * torch.rand(1, generator=self.generator).item()
        zoomed_height, zoomed_width = max(height, round(height * scale)), max(width, round(width * scale))
        top = int(torch.randint(0, zoomed_height - height + 1, (1,), generator=self.generator))
        left = int(torch.randint(0, zoomed_width - width + 1, (1,), generator=self.generator))
        if (zoomed_height, zoomed_width) == (height, width):
            return image, mask
        zoomed_image = Image.fromarray(image).resize((zoomed_width, zoomed_height), Image.Resampling.BILINEAR)
        zoomed_mask = Image.fromarray(mask).resize((zoomed_width, zoomed_height), Image.Resampling.NEAREST)
        window = (slice(top, top + height), slice(left, left + width))
        return np.array(zoomed_image)[window], np.array(zoomed_mask)[window]


def build_train_transform(image_size: Sequence[int] = DEFAULT_IMAGE_SIZE,
                          random_scale: Sequence[float] | None = None) -> Compose:
    """Resize to ``image_size``, optionally zoom-crop, then random horizontal flip."""

    zoom = [RandomZoomCrop(*random_scale)] if random_scale is not None else []
    return Compose([Resize(image_size), *zoom, RandomHorizontalFlip()])


def build_eval_transform(image_size: Sequence[int] = DEFAULT_IMAGE_SIZE) -> Compose:
    """Resize to ``image_size`` without random augmentation."""

    return Compose([Resize(image_size)])
