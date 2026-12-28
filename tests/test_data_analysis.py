"""Known-answer tests for data quality calculations, independent of training."""

import unittest

import numpy as np

from scripts.analyze_cityscapes import duplicate_groups, pedestrian_instances


class DataAnalysisTest(unittest.TestCase):
    def test_instance_survival_excludes_groups_and_preserves_instance_ids(self):
        mask = np.zeros((1024, 2048), dtype=np.int32)
        mask[0, 0] = 24000  # Missed by sampling at 4x and 2x downscales.
        mask[8:12, 8:12] = 25003  # Exactly one pixel at 256, four at 512.
        mask[20:24, 20:24] = 24  # Group: pixels still count elsewhere, no instance count.
        mask[30:38, 30:38] = 26000  # Vehicle is not a pedestrian instance.
        self.assertEqual(pedestrian_instances(mask), [[24000, 1, 0, 0], [25003, 16, 1, 4]])

    def test_cross_split_duplicates_are_distinguished_from_same_split(self):
        rows = [dict(split='train', name='a', sha='same'),
                dict(split='val', name='b', sha='same'),
                dict(split='train', name='c', sha='train_only'),
                dict(split='train', name='d', sha='train_only')]
        result = duplicate_groups(rows, 'sha')
        self.assertEqual(len(result['duplicate_groups']), 2)
        self.assertEqual(result['cross_split_groups'], [['train/a', 'val/b']])


if __name__ == '__main__':
    unittest.main()
