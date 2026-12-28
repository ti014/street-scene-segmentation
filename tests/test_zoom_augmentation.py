"""X04 zoom-in crop: exact geometry, label safety, config and dataset wiring."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.data import Compose, RandomHorizontalFlip, RandomZoomCrop, build_cityscapes_dataset
from src.training import TrainingConfig


class RandomZoomCropTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.image = rng.integers(0, 256, (8, 16, 3), dtype=np.uint8)
        self.mask = rng.choice(np.array([0, 1, 2, 3, 255], dtype=np.uint8), (8, 16))

    def test_scale_two_matches_nearest_upsample_window(self) -> None:
        image, mask = RandomZoomCrop(2.0, 2.0, torch.Generator().manual_seed(5))(self.image, self.mask)
        replay = torch.Generator().manual_seed(5)
        torch.rand(1, generator=replay)
        top = int(torch.randint(0, 9, (1,), generator=replay))
        left = int(torch.randint(0, 17, (1,), generator=replay))
        expected = np.repeat(np.repeat(self.mask, 2, axis=0), 2, axis=1)[top:top + 8, left:left + 16]
        np.testing.assert_array_equal(mask, expected)
        self.assertEqual((image.shape, image.dtype, mask.dtype), ((8, 16, 3), np.uint8, np.uint8))

    def test_random_scales_keep_size_and_never_invent_labels(self) -> None:
        transform = RandomZoomCrop(1.0, 2.0, torch.Generator().manual_seed(1))
        for _ in range(20):
            image, mask = transform(self.image, self.mask)
            self.assertEqual((image.shape, mask.shape), ((8, 16, 3), (8, 16)))
            self.assertTrue(set(np.unique(mask)).issubset(set(np.unique(self.mask))))

    def test_unit_scale_is_identity_and_bad_scales_are_rejected(self) -> None:
        image, mask = RandomZoomCrop(1.0, 1.0)(self.image, self.mask)
        np.testing.assert_array_equal(image, self.image)
        np.testing.assert_array_equal(mask, self.mask)
        for scales in ((0.5, 2.0), (2.0, 1.5)):
            with self.assertRaisesRegex(ValueError, "1 <= min_scale <= max_scale"):
                RandomZoomCrop(*scales)


class ZoomConfigTest(unittest.TestCase):
    def test_default_is_off_and_values_are_validated(self) -> None:
        self.assertIsNone(TrainingConfig.from_yaml("configs/unet-ce-dice.yaml").random_scale)
        self.assertEqual(TrainingConfig(random_scale=[1, 2]).random_scale, (1.0, 2.0))
        for value in ([0.5, 2.0], [2.0, 1.0], [1.0], [1.0, float("inf")], [True, 2.0]):
            with self.assertRaisesRegex(ValueError, "random_scale"):
                TrainingConfig(random_scale=value)

    def test_zoom_configs_add_only_random_scale_to_recipe_c(self) -> None:
        for model in ("unet-ce-dice", "segformer-b0-ce-dice"):
            recipe_c = TrainingConfig.from_yaml(f"configs/{model}-adamw-lr1e-4.yaml")
            zoom = TrainingConfig.from_yaml(f"configs/{model}-adamw-lr1e-4-zoom.yaml")
            self.assertEqual(zoom.random_scale, (1.0, 2.0))
            self.assertEqual({**vars(recipe_c), "random_scale": None}, {**vars(zoom), "random_scale": None})
        unet = TrainingConfig.from_yaml("configs/unet-ce-dice-adamw-lr1e-4-zoom.yaml")
        segformer = TrainingConfig.from_yaml("configs/segformer-b0-ce-dice-adamw-lr1e-4-zoom.yaml")
        self.assertEqual({**vars(unet), "arch": None, "backend": None},
                         {**vars(segformer), "arch": None, "backend": None})


class ZoomDatasetTest(unittest.TestCase):
    def test_zoom_applies_to_processed_train_only(self) -> None:
        from scripts.preprocess_cityscapes import preprocess
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(3)
            for split in ("train", "val", "test"):
                image_dir = root / "raw/leftImg8bit" / split / "city"
                mask_dir = root / "raw/gtFine" / split / "city"
                image_dir.mkdir(parents=True)
                mask_dir.mkdir(parents=True)
                Image.fromarray(rng.integers(0, 256, (32, 64, 3), dtype=np.uint8)).save(
                    image_dir / "city_0_leftImg8bit.png")
                Image.fromarray(rng.choice(np.array([7, 26, 24, 11, 0], dtype=np.uint8), (32, 64))).save(
                    mask_dir / "city_0_gtFine_labelIds.png")
            preprocess(root / "raw", root / "processed", (32, 64), workers=1)
            baseline = build_cityscapes_dataset(root / "processed", "train", (32, 64))
            zoomed = build_cityscapes_dataset(root / "processed", "train", (32, 64), random_scale=(1.0, 2.0))
            validation = build_cityscapes_dataset(root / "processed", "val", (32, 64), random_scale=(1.0, 2.0))
            self.assertIs(type(baseline.transform), RandomHorizontalFlip)
            self.assertIsInstance(zoomed.transform, Compose)
            self.assertEqual([type(step) for step in zoomed.transform.transforms],
                             [RandomZoomCrop, RandomHorizontalFlip])
            self.assertIsNone(validation.transform)
            image, mask = zoomed[0]
            self.assertEqual((tuple(image.shape), tuple(mask.shape)), ((3, 32, 64), (32, 64)))


if __name__ == "__main__":
    unittest.main()
