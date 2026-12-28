"""Tests for paired image-mask resize and augmentation."""

import unittest

import numpy as np
import torch

from src.data import (
    BACKGROUND,
    IGNORE_INDEX,
    PEDESTRIAN,
    ROAD,
    VEHICLE,
    RandomHorizontalFlip,
    Resize,
    build_eval_transform,
    build_train_transform,
)

ALLOWED_LABELS = {ROAD, VEHICLE, PEDESTRIAN, BACKGROUND, IGNORE_INDEX}


def _random_pair(height: int, width: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    labels = np.array(sorted(ALLOWED_LABELS), dtype=np.uint8)
    mask = rng.choice(labels, size=(height, width))
    return image, mask


class ResizeTest(unittest.TestCase):
    def test_resizes_image_and_mask_to_target_size(self) -> None:
        image, mask = _random_pair(64, 128)

        resized_image, resized_mask = Resize((16, 32))(image, mask)

        self.assertEqual(resized_image.shape, (16, 32, 3))
        self.assertEqual(resized_mask.shape, (16, 32))
        self.assertEqual(resized_image.dtype, np.uint8)
        self.assertEqual(resized_mask.dtype, np.uint8)

    def test_mask_uses_nearest_neighbor_and_keeps_only_allowed_labels(self) -> None:
        image, mask = _random_pair(97, 211)

        _, resized_mask = Resize((40, 90))(image, mask)

        self.assertTrue(set(np.unique(resized_mask)).issubset(ALLOWED_LABELS))

    def test_mask_boundary_between_background_and_ignore_is_not_blended(self) -> None:
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[:, :2] = BACKGROUND
        mask[:, 2:] = IGNORE_INDEX
        image = np.zeros((4, 4, 3), dtype=np.uint8)

        _, resized_mask = Resize((4, 7))(image, mask)

        self.assertEqual(set(np.unique(resized_mask)), {BACKGROUND, IGNORE_INDEX})

    def test_image_uses_continuous_interpolation(self) -> None:
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        image[:, 2:] = 200
        mask = np.zeros((4, 4), dtype=np.uint8)

        resized_image, _ = Resize((4, 7))(image, mask)

        intermediate = (resized_image > 0) & (resized_image < 200)
        self.assertTrue(intermediate.any())

    def test_default_size_matches_model_input(self) -> None:
        image, mask = _random_pair(1024, 2048)

        resized_image, resized_mask = Resize()(image, mask)

        self.assertEqual(resized_image.shape, (256, 512, 3))
        self.assertEqual(resized_mask.shape, (256, 512))


class RandomHorizontalFlipTest(unittest.TestCase):
    def test_always_flip_mirrors_image_and_mask_together(self) -> None:
        image, mask = _random_pair(3, 5)

        flipped_image, flipped_mask = RandomHorizontalFlip(p=1.0)(image, mask)

        self.assertTrue(np.array_equal(flipped_image, image[:, ::-1]))
        self.assertTrue(np.array_equal(flipped_mask, mask[:, ::-1]))

    def test_never_flip_returns_inputs_unchanged(self) -> None:
        image, mask = _random_pair(3, 5)

        same_image, same_mask = RandomHorizontalFlip(p=0.0)(image, mask)

        self.assertTrue(np.array_equal(same_image, image))
        self.assertTrue(np.array_equal(same_mask, mask))

    def test_flip_decision_is_reproducible_with_generator(self) -> None:
        image, mask = _random_pair(3, 5)

        def decisions(seed: int) -> list[bool]:
            flip = RandomHorizontalFlip(p=0.5, generator=torch.Generator().manual_seed(seed))
            return [not np.array_equal(flip(image, mask)[1], mask) for _ in range(20)]

        first = decisions(42)
        self.assertEqual(first, decisions(42))
        self.assertIn(True, first)
        self.assertIn(False, first)

    def test_rejects_invalid_probability(self) -> None:
        for invalid in (-0.1, 1.5):
            with self.subTest(p=invalid):
                with self.assertRaisesRegex(ValueError, "between 0 and 1"):
                    RandomHorizontalFlip(p=invalid)


class BuildTransformTest(unittest.TestCase):
    def test_train_and_eval_transforms_output_model_input_size(self) -> None:
        image, mask = _random_pair(64, 128)

        for transform in (build_train_transform((32, 64)), build_eval_transform((32, 64))):
            with self.subTest(transform=transform):
                out_image, out_mask = transform(image, mask)
                self.assertEqual(out_image.shape, (32, 64, 3))
                self.assertEqual(out_mask.shape, (32, 64))
                self.assertTrue(set(np.unique(out_mask)).issubset(ALLOWED_LABELS))

    def test_eval_transform_is_deterministic(self) -> None:
        image, mask = _random_pair(64, 128)
        transform = build_eval_transform((32, 64))

        first_image, first_mask = transform(image, mask)
        second_image, second_mask = transform(image, mask)

        self.assertTrue(np.array_equal(first_image, second_image))
        self.assertTrue(np.array_equal(first_mask, second_mask))


if __name__ == "__main__":
    unittest.main()
