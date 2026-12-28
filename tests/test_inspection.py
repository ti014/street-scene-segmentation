"""Tests for image-mask quality checks and mask colouring."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import BACKGROUND, IGNORE_INDEX, PEDESTRIAN, ROAD, VEHICLE
from src.data.inspection import CLASS_COLORS, colorize_mask, inspect_pair, overlay_mask


class InspectPairTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, image: np.ndarray, label_ids: np.ndarray) -> tuple[Path, Path]:
        image_path = self.dir / "x_leftImg8bit.png"
        mask_path = self.dir / "x_gtFine_labelIds.png"
        Image.fromarray(image).save(image_path)
        Image.fromarray(label_ids.astype(np.uint8)).save(mask_path)
        return image_path, mask_path

    def test_valid_pair_has_no_errors_and_counts_mapped_classes(self) -> None:
        label_ids = np.array([[7, 7, 26], [24, 0, 11]])
        paths = self._write(np.zeros((2, 3, 3), dtype=np.uint8), label_ids)

        report = inspect_pair(*paths)

        self.assertEqual(report.errors, [])
        self.assertEqual(report.image_size, (2, 3))
        self.assertEqual(
            report.class_pixels,
            {ROAD: 2, VEHICLE: 1, PEDESTRIAN: 1, IGNORE_INDEX: 1, BACKGROUND: 1},
        )
        self.assertAlmostEqual(report.ignore_ratio, 1 / 6)

    def test_reports_size_mismatch(self) -> None:
        paths = self._write(np.zeros((2, 4, 3), dtype=np.uint8), np.full((2, 3), 7))

        report = inspect_pair(*paths)

        self.assertTrue(any("differs from mask size" in e for e in report.errors))

    def test_reports_label_ids_outside_cityscapes_range(self) -> None:
        paths = self._write(np.zeros((1, 3, 3), dtype=np.uint8), np.array([[7, 34, 200]]))

        report = inspect_pair(*paths)

        self.assertEqual(report.errors, ["mask contains label ids outside -1..33: [34, 200]"])
        self.assertEqual(report.class_pixels, {})

    def test_reports_non_rgb_image(self) -> None:
        paths = self._write(np.zeros((2, 2), dtype=np.uint8), np.full((2, 2), 7))

        report = inspect_pair(*paths)

        self.assertTrue(any("expected RGB" in e for e in report.errors))

    def test_reports_unreadable_file(self) -> None:
        image_path = self.dir / "broken_leftImg8bit.png"
        image_path.write_bytes(b"not a png")

        report = inspect_pair(image_path, self.dir / "missing.png")

        self.assertTrue(report.errors[0].startswith("unreadable file"))

    def test_reports_truncated_pixels_with_readable_png_header(self) -> None:
        image = np.random.default_rng(42).integers(0, 256, (16, 24, 3), dtype=np.uint8)
        image_path, mask_path = self._write(image, np.full((16, 24), 7))
        image_path.write_bytes(image_path.read_bytes()[:60])
        with Image.open(image_path) as source:
            self.assertEqual(source.size, (24, 16))
            with self.assertRaises(OSError):
                source.load()

        report = inspect_pair(image_path, mask_path)

        self.assertTrue(report.errors, "truncated image pixels must be reported")
        self.assertTrue(report.errors[0].startswith("unreadable file"))
        self.assertEqual(report.class_pixels, {})


class ColorizeTest(unittest.TestCase):
    def test_colorize_maps_each_class_to_its_colour(self) -> None:
        mask = np.array([[ROAD, VEHICLE, PEDESTRIAN, BACKGROUND, IGNORE_INDEX]], dtype=np.uint8)

        colored = colorize_mask(mask)

        self.assertEqual(colored.shape, (1, 5, 3))
        for column, value in enumerate(mask[0]):
            self.assertEqual(tuple(colored[0, column]), CLASS_COLORS[int(value)])

    def test_colorize_rejects_unknown_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "without a colour"):
            colorize_mask(np.array([[4]]))

    def test_overlay_keeps_image_under_ignore_and_blends_elsewhere(self) -> None:
        image = np.full((1, 2, 3), 100, dtype=np.uint8)
        mask = np.array([[IGNORE_INDEX, ROAD]], dtype=np.uint8)

        blended = overlay_mask(image, mask, alpha=0.5)

        self.assertEqual(tuple(blended[0, 0]), (100, 100, 100))
        self.assertEqual(tuple(blended[0, 1]), (114, 82, 114))


if __name__ == "__main__":
    unittest.main()
