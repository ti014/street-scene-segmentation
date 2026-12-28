"""Forward-pass tests for the CNN U-Net architecture."""

import unittest

import torch

from src.models import UNet


class UNetTest(unittest.TestCase):
    def test_forward_preserves_target_resolution_and_outputs_classes(self) -> None:
        model = UNet(in_channels=3, num_classes=4, base_channels=8)
        inputs = torch.randn(1, 3, 256, 512)

        with torch.no_grad():
            outputs = model(inputs)

        self.assertEqual(tuple(outputs.shape), (1, 4, 256, 512))

    def test_forward_supports_odd_spatial_dimensions(self) -> None:
        model = UNet(in_channels=3, num_classes=4, base_channels=4)
        inputs = torch.randn(1, 3, 65, 97)

        with torch.no_grad():
            outputs = model(inputs)

        self.assertEqual(tuple(outputs.shape), (1, 4, 65, 97))
