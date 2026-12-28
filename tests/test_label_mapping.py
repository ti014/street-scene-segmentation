"""Tests for the Cityscapes labelIds to four-class label mapping."""

import unittest

import numpy as np

from src.data import BACKGROUND, IGNORE_INDEX, PEDESTRIAN, ROAD, VEHICLE, map_label_ids


class MapLabelIdsTest(unittest.TestCase):
    def test_maps_road_to_road_class(self) -> None:
        label_ids = np.array([[7, 7], [7, 7]])

        mapped = map_label_ids(label_ids)

        self.assertTrue(np.array_equal(mapped, np.full((2, 2), ROAD)))

    def test_maps_person_and_rider_to_pedestrian_class(self) -> None:
        label_ids = np.array([24, 25])

        mapped = map_label_ids(label_ids)

        self.assertTrue(np.array_equal(mapped, np.full(2, PEDESTRIAN)))

    def test_maps_vehicle_ids_to_vehicle_class(self) -> None:
        label_ids = np.array([26, 27, 28, 29, 30, 31, 32, 33])

        mapped = map_label_ids(label_ids)

        self.assertTrue(np.array_equal(mapped, np.full(8, VEHICLE)))

    def test_maps_scenery_ids_to_background_class(self) -> None:
        label_ids = np.array([8, 11, 17, 21, 23])

        mapped = map_label_ids(label_ids)

        self.assertTrue(np.array_equal(mapped, np.full(5, BACKGROUND)))

    def test_maps_unreliable_ids_to_ignore_index(self) -> None:
        label_ids = np.array([0, 1, 2, 3, -1])

        mapped = map_label_ids(label_ids)

        self.assertTrue(np.array_equal(mapped, np.full(5, IGNORE_INDEX)))

    def test_output_contains_only_allowed_values(self) -> None:
        label_ids = np.arange(-1, 34)

        mapped = map_label_ids(label_ids)

        self.assertTrue(set(np.unique(mapped)).issubset({ROAD, VEHICLE, PEDESTRIAN, BACKGROUND, IGNORE_INDEX}))

    def test_preserves_input_shape(self) -> None:
        label_ids = np.zeros((256, 512), dtype=np.uint8)

        mapped = map_label_ids(label_ids)

        self.assertEqual(mapped.shape, (256, 512))

    def test_rejects_ids_outside_cityscapes_range(self) -> None:
        for invalid in (-2, 34, 255):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "outside the Cityscapes"):
                    map_label_ids(np.array([invalid]))


if __name__ == "__main__":
    unittest.main()
