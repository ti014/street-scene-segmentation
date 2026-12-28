"""PyTorch Dataset that reads Cityscapes image-mask pairs.

Paths follow the source tree created by ``scripts/prepare_cityscapes.py``::

    <root>/leftImg8bit/<split>/<city>/<name>_leftImg8bit.png
    <root>/gtFine/<split>/<city>/<name>_gtFine_labelIds.png

Raw ``labelIds`` masks are converted with :func:`map_label_ids`, so every
returned mask only contains ``0``-``3`` and ``255`` (``ignore_index``).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .label_mapping import map_label_ids

IMAGE_SUFFIX = "_leftImg8bit.png"
MASK_SUFFIX = "_gtFine_labelIds.png"

# Receives the RGB image as ``uint8 [H, W, 3]`` and the mapped mask as
# ``uint8 [H, W]``; must return both arrays with matching spatial size.
PairTransform = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


class CityscapesDataset(Dataset):
    """Cityscapes split yielding ``(image, mask)`` tensors.

    ``image`` is ``float32 [3, H, W]`` scaled to ``[0, 1]`` and ``mask`` is
    ``int64 [H, W]`` with values in ``{0, 1, 2, 3, 255}``. Without a
    ``transform`` the native Cityscapes resolution is kept; resizing and
    augmentation are supplied by the caller through ``transform``.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        transform: PairTransform | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.pairs = self._find_pairs()

    def _find_pairs(self) -> list[tuple[Path, Path]]:
        image_dir = self.root / "leftImg8bit" / self.split
        mask_dir = self.root / "gtFine" / self.split
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing image directory: {image_dir}")
        if not mask_dir.is_dir():
            raise FileNotFoundError(f"Missing mask directory: {mask_dir}")

        pairs = []
        for image_path in sorted(image_dir.glob(f"*/*{IMAGE_SUFFIX}")):
            name = image_path.name[: -len(IMAGE_SUFFIX)]
            mask_path = mask_dir / image_path.parent.name / f"{name}{MASK_SUFFIX}"
            if not mask_path.is_file():
                raise FileNotFoundError(f"Missing mask for {image_path}: {mask_path}")
            pairs.append((image_path, mask_path))

        if not pairs:
            raise FileNotFoundError(f"No *{IMAGE_SUFFIX} images found under {image_dir}")
        return pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as image_file:
            image = np.array(image_file.convert("RGB"), dtype=np.uint8)
        with Image.open(mask_path) as mask_file:
            label_ids = np.array(mask_file, dtype=np.int16)
        mask = map_label_ids(label_ids)

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Image {image_path} has size {image.shape[:2]} but mask has size {mask.shape}"
            )

        if self.transform is not None:
            image, mask = self.transform(image, mask)
            if image.shape[:2] != mask.shape:
                raise ValueError(
                    f"transform returned image size {image.shape[:2]} and mask size {mask.shape}"
                )

        image_tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask)).long()
        return image_tensor, mask_tensor
