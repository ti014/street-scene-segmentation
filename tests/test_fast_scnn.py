"""Behavioral checks for scratch Fast-SCNN training and checkpoint portability."""

import tempfile
import unittest
from pathlib import Path

import torch

from src.models.fast_scnn import FastSCNN
from src.training.losses import SegmentationCrossEntropyDiceLoss


class FastSCNNTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_training_batch_four_has_finite_loss_gradients_and_updates(self) -> None:
        torch.manual_seed(42)
        model = FastSCNN(num_classes=4).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        inputs = torch.rand(4, 3, 256, 512)
        targets = torch.randint(0, 4, (4, 256, 512))
        targets[:, :8, :] = 255

        outputs = model(inputs)
        self.assertEqual(tuple(outputs.shape), (4, 4, 256, 512))
        self.assertTrue(torch.isfinite(outputs).all())
        loss = SegmentationCrossEntropyDiceLoss(ignore_index=255)(outputs, targets)
        self.assertTrue(torch.isfinite(loss))
        before = model.classifier[-1].weight.detach().clone()
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters()]
        self.assertTrue(all(gradient is not None for gradient in gradients))
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        optimizer.step()
        self.assertFalse(torch.equal(before, model.classifier[-1].weight))

    def test_batch_one_eval_preserves_resolution_and_state_dict_round_trip(self) -> None:
        torch.manual_seed(42)
        model = FastSCNN(num_classes=4).eval()
        inputs = torch.rand(1, 3, 256, 512)
        with torch.inference_mode():
            expected = model(inputs)
        self.assertEqual(tuple(expected.shape), (1, 4, 256, 512))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(model.state_dict(), path)
            restored = FastSCNN(num_classes=4).eval()
            restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            with torch.inference_mode():
                actual = restored(inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_eval_supports_odd_spatial_dimensions(self) -> None:
        model = FastSCNN(num_classes=4).eval()
        with torch.inference_mode():
            outputs = model(torch.rand(1, 3, 65, 97))
        self.assertEqual(tuple(outputs.shape), (1, 4, 65, 97))

    def test_training_batch_one_reports_pooled_batchnorm_limitation(self) -> None:
        model = FastSCNN(num_classes=4).train()
        with self.assertRaisesRegex(ValueError, "Expected more than 1 value per channel"):
            model(torch.rand(1, 3, 256, 512))
