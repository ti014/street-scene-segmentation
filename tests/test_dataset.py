"""Tests for the Cityscapes image-mask Dataset using a synthetic source tree."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data import BACKGROUND, IGNORE_INDEX, PEDESTRIAN, ROAD, VEHICLE, CityscapesDataset


def _write_pair(root: Path, split: str, city: str, name: str, label_ids: np.ndarray) -> None:
    height, width = label_ids.shape
    image_dir = root / "leftImg8bit" / split / city
    mask_dir = root / "gtFine" / split / city
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    image = np.full((height, width, 3), 255, dtype=np.uint8)
    Image.fromarray(image).save(image_dir / f"{name}_leftImg8bit.png")
    Image.fromarray(label_ids.astype(np.uint8)).save(mask_dir / f"{name}_gtFine_labelIds.png")


class CityscapesDatasetTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.label_ids = np.array(
            [
                [7, 7, 26, 26, 24],
                [8, 11, 0, 3, 25],
                [33, 21, 23, 17, 7],
                [1, 2, 7, 26, 24],
            ]
        )
        _write_pair(self.root, "train", "aachen", "aachen_000000_000019", self.label_ids)
        _write_pair(self.root, "train", "bremen", "bremen_000001_000019", self.label_ids)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_len_counts_image_mask_pairs_across_cities(self) -> None:
        dataset = CityscapesDataset(self.root, split="train")

        self.assertEqual(len(dataset), 2)

    def test_getitem_returns_image_and_mask_with_matching_shape(self) -> None:
        dataset = CityscapesDataset(self.root, split="train")

        image, mask = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 4, 5))
        self.assertEqual(tuple(mask.shape), (4, 5))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(mask.dtype, torch.int64)

    def test_image_is_scaled_to_unit_range(self) -> None:
        dataset = CityscapesDataset(self.root, split="train")

        image, _ = dataset[0]

        self.assertTrue(torch.allclose(image, torch.ones_like(image)))

    def test_mask_is_mapped_to_four_classes_and_ignore_index(self) -> None:
        dataset = CityscapesDataset(self.root, split="train")

        _, mask = dataset[0]

        R, V, P, B, I = ROAD, VEHICLE, PEDESTRIAN, BACKGROUND, IGNORE_INDEX
        expected = torch.tensor(
            [
                [R, R, V, V, P],
                [B, B, I, I, P],
                [V, B, B, B, R],
                [I, I, R, V, P],
            ]
        )
        self.assertTrue(torch.equal(mask, expected))

    def test_transform_is_applied_to_image_and_mask(self) -> None:
        def crop(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return image[:2, :3], mask[:2, :3]

        dataset = CityscapesDataset(self.root, split="train", transform=crop)

        image, mask = dataset[0]

        self.assertEqual(tuple(image.shape), (3, 2, 3))
        self.assertEqual(tuple(mask.shape), (2, 3))

    def test_rejects_transform_that_breaks_pair_alignment(self) -> None:
        def crop_image_only(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return image[:2], mask

        dataset = CityscapesDataset(self.root, split="train", transform=crop_image_only)

        with self.assertRaisesRegex(ValueError, "transform returned"):
            dataset[0]

    def test_rejects_image_without_mask(self) -> None:
        (self.root / "gtFine" / "train" / "bremen" / "bremen_000001_000019_gtFine_labelIds.png").unlink()

        with self.assertRaisesRegex(FileNotFoundError, "Missing mask"):
            CityscapesDataset(self.root, split="train")

    def test_rejects_missing_split(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Missing image directory"):
            CityscapesDataset(self.root, split="val")


if __name__ == "__main__":
    unittest.main()
