"""Exercise ENet training, full-resolution inference, and state portability."""

import tempfile
import unittest
from pathlib import Path

import torch

from src.models.enet import ENet
from src.training.losses import SegmentationCrossEntropyDiceLoss


class ENetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_training_batch_four_has_finite_gradients_weights_and_update(self) -> None:
        torch.manual_seed(42)
        model = ENet(num_classes=4).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        inputs = torch.rand(4, 3, 256, 512)
        targets = torch.randint(0, 4, (4, 256, 512))
        targets[:, :8, :] = 255
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (4, 4, 256, 512))
        self.assertTrue(torch.isfinite(logits).all())
        logits.retain_grad()
        loss = SegmentationCrossEntropyDiceLoss(ignore_index=255)(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        before = model.head.weight.detach().clone()
        loss.backward()
        self.assertTrue(torch.equal(logits.grad[:, :, :8, :], torch.zeros_like(logits.grad[:, :, :8, :])))
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before, model.head.weight))
        self.assertTrue(all(torch.isfinite(value).all() for value in model.state_dict().values()))

    def test_batch_one_eval_and_exact_state_dict_round_trip(self) -> None:
        torch.manual_seed(42)
        model = ENet(num_classes=4).eval()
        inputs = torch.rand(1, 3, 256, 512)
        with torch.inference_mode():
            expected = model(inputs)
        self.assertEqual(tuple(expected.shape), (1, 4, 256, 512))
        self.assertTrue(torch.isfinite(expected).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "enet.pt"
            torch.save(model.state_dict(), path)
            restored = ENet(num_classes=4).eval()
            restored.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            with torch.inference_mode():
                actual = restored(inputs)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_odd_shape_crops_padded_logits_without_resizing(self) -> None:
        model = ENet(num_classes=4).eval()
        inputs = torch.rand(1, 3, 65, 97)
        padded = torch.nn.functional.pad(inputs, (0, 7, 0, 7))
        with torch.inference_mode():
            odd_logits = model(inputs)
            padded_logits = model(padded)
        self.assertEqual(tuple(odd_logits.shape), (1, 4, 65, 97))
        torch.testing.assert_close(odd_logits, padded_logits[:, :, :65, :97], rtol=0, atol=0)
