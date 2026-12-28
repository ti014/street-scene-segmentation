"""Read pre-resized PNG pairs without remapping their training class IDs."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .dataset import CityscapesDataset, PairTransform
from .label_mapping import map_label_ids
from .transforms import Compose, RandomHorizontalFlip, RandomZoomCrop, build_eval_transform, build_train_transform


def processing_contract(image_size: tuple[int, int]) -> dict:
    """Describe the deterministic preprocessing and complete raw-ID mapping."""
    if len(image_size) != 2 or any(type(value) is not int or value <= 0 for value in image_size):
        raise ValueError("image_size must contain two positive integers (height, width)")
    return {
        "schema_version": 1,
        "image_size": list(image_size),
        "image_interpolation": "Pillow.BILINEAR",
        "mask_interpolation": "Pillow.NEAREST",
        "mask_encoding": "four_class_train_ids",
        "raw_ids": list(range(-1, 34)),
        "mapped_ids": map_label_ids(np.arange(-1, 34)).tolist(),
        "classes": ["road", "vehicle", "pedestrian", "background"],
        "ignore_index": 255,
    }


class ProcessedCityscapesDataset(Dataset):
    """Load one verified RGB/mapped-mask pair at a time from a completed cache.

    Images return float32 [3,H,W] in [0,1]; masks return int64 [H,W]. PNG
    checksums are checked when read. Only paths/metadata are held in memory.
    """

    def __init__(self, root: str | Path, split: str = "train",
                 image_size: tuple[int, int] = (256, 512),
                 transform: PairTransform | None = None) -> None:
        self.root = Path(root)
        self.split = split
        self.image_size = tuple(image_size)
        self.transform = transform
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing completed cache manifest: {manifest_path}; run preprocess_cityscapes.py")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("contract") != processing_contract(self.image_size):
            raise ValueError("Processed data contract differs from size/mapping; rebuild into a new output directory")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unsupported split: {split}")
        self.entries = self.manifest.get("splits", {}).get(split, [])
        if not self.entries:
            raise ValueError(f"Processed manifest has no pairs for split {split}")
        self.pairs = []
        for entry in self.entries:
            pair = []
            for kind, folder in (("image", "images"), ("mask", "masks")):
                relative = PurePosixPath(entry[kind])
                if (relative.is_absolute() or len(relative.parts) != 4
                        or relative.parts[:2] != (folder, split)
                        or ".." in relative.parts or "\\" in entry[kind]
                        or relative.suffix != ".png"):
                    raise ValueError(f"Invalid processed {kind} path: {relative}")
                path = self.root / Path(*relative.parts)
                if not path.is_file():
                    raise FileNotFoundError(f"Missing processed {kind}: {path}; rebuild the cache")
                pair.append(path)
            if pair[0].parts[-2:] != pair[1].parts[-2:]:
                raise ValueError("Processed image/mask identities differ")
            self.pairs.append(tuple(pair))
        for index, folder in enumerate(("images", "masks")):
            expected = {pair[index] for pair in self.pairs}
            actual = set((self.root / folder / split).glob("*/*.png"))
            if len(expected) != len(self.pairs) or expected != actual:
                raise ValueError(f"Processed {folder}/{split} files differ from manifest")

    def __len__(self) -> int:
        return len(self.pairs)

    def read_pair(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode and validate stored pixels before any random augmentation."""
        arrays = []
        for kind, path, mode in zip(("image", "mask"), self.pairs[index], ("RGB", "L")):
            payload = path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != self.entries[index][f"{kind}_sha256"]:
                raise ValueError(f"Checksum mismatch for {path}; rebuild the processed cache")
            with Image.open(io.BytesIO(payload)) as source:
                if source.mode != mode or source.size != self.image_size[::-1]:
                    raise ValueError(f"Wrong mode or size for processed {kind}: {path}")
                arrays.append(np.array(source, dtype=np.uint8))
        image, mask = arrays
        if not np.isin(mask, [0, 1, 2, 3, 255]).all():
            raise ValueError(f"Invalid mapped labels in {self.pairs[index][1]}")
        return image, mask

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.read_pair(index)
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        if image.shape[:2] != self.image_size or mask.shape != self.image_size:
            raise ValueError("Processed transform must preserve the configured image and mask size")
        return (torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0,
                torch.from_numpy(np.ascontiguousarray(mask)).long())


def build_cityscapes_dataset(root: str | Path, split: str, image_size: tuple[int, int],
                            data_format: str = "processed",
                            random_scale: tuple[float, float] | None = None) -> Dataset:
    """Choose an explicit input format; apply fresh paired augmentation only to train.

    ``random_scale`` adds a zoom-in crop before the flip; ``None`` keeps the
    baseline flip-only transform unchanged.
    """
    if data_format == "processed":
        if split != "train":
            transform = None
        elif random_scale is None:
            transform = RandomHorizontalFlip()
        else:
            transform = Compose([RandomZoomCrop(*random_scale), RandomHorizontalFlip()])
        return ProcessedCityscapesDataset(root, split, image_size, transform)
    if data_format == "raw":
        transform = (build_train_transform(image_size, random_scale) if split == "train"
                     else build_eval_transform(image_size))
        return CityscapesDataset(root, split, transform)
    raise ValueError("data_format must be 'processed' or 'raw'")
