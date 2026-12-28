"""Tests for validating extracted Cityscapes image-mask pairs."""

import tempfile
import unittest
from pathlib import Path

from scripts.prepare_cityscapes import SPLITS, validate_tree


class ValidateTreeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_dir.name)
        for split in SPLITS:
            image_dir = self.root / "leftImg8bit" / split / "city"
            mask_dir = self.root / "gtFine" / split / "city"
            image_dir.mkdir(parents=True)
            mask_dir.mkdir(parents=True)
            (image_dir / "city_000001_leftImg8bit.png").touch()
            (mask_dir / "city_000001_gtFine_labelIds.png").touch()

    def tearDown(self) -> None:
        self.temporary_dir.cleanup()

    def test_matching_image_and_mask_names_pass(self) -> None:
        validate_tree(self.root)

    def test_equal_counts_with_mismatched_names_fail(self) -> None:
        mask_dir = self.root / "gtFine" / "val" / "city"
        (mask_dir / "city_000001_gtFine_labelIds.png").rename(
            mask_dir / "city_000002_gtFine_labelIds.png"
        )

        with self.assertRaisesRegex(ValueError, "Unpaired split val: image/mask filenames differ"):
            validate_tree(self.root)


if __name__ == "__main__":
    unittest.main()
