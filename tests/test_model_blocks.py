"""Tests for the reusable CNN U-Net building blocks."""

import unittest

import torch
from torch import nn

from src.models import ConvBlock


class ConvBlockTest(unittest.TestCase):
    def test_preserves_spatial_shape_and_sets_output_channels(self) -> None:
        block = ConvBlock(in_channels=3, out_channels=16)
        inputs = torch.randn(2, 3, 32, 64)

        outputs = block(inputs)

        self.assertEqual(tuple(outputs.shape), (2, 16, 32, 64))


    def test_contains_two_conv_batchnorm_relu_stages(self) -> None:
        block = ConvBlock(in_channels=3, out_channels=16)

        self.assertEqual(sum(isinstance(layer, nn.Conv2d) for layer in block.modules()), 2)
        self.assertEqual(sum(isinstance(layer, nn.BatchNorm2d) for layer in block.modules()), 2)
        self.assertEqual(sum(isinstance(layer, nn.ReLU) for layer in block.modules()), 2)


    def test_rejects_non_positive_channels(self) -> None:
        for in_channels, out_channels in ((0, 16), (3, 0), (-1, 16)):
            with self.subTest(in_channels=in_channels, out_channels=out_channels):
                with self.assertRaisesRegex(ValueError, "must be positive"):
                    ConvBlock(in_channels=in_channels, out_channels=out_channels)
