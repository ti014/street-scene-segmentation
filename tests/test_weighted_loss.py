"""Known-answer proofs for the pedestrian-weighted training experiment."""

import math
from pathlib import Path
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training import TrainingConfig, SegmentationCrossEntropyLoss, fit, train_one_epoch, validate_one_epoch


class WeightedLossTest(unittest.TestCase):
    def test_known_answer_and_ignored_gradient_on_cpu_and_cuda(self) -> None:
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device):
                probabilities = torch.tensor([[[[.25, .3, .01]], [[.25, .3, .01]],
                                               [[.25, .1, .97]], [[.25, .3, .01]]]], device=device)
                logits = probabilities.log().detach().requires_grad_()
                target = torch.tensor([[[0, 2, 255]]], device=device)
                criterion = SegmentationCrossEntropyLoss(class_weights=[1, 1, 2, 1]).to(device)
                loss = criterion(logits, target)
                self.assertAlmostEqual(loss.item(), (math.log(4) + 2 * math.log(10)) / 3, places=6)
                loss.backward()
                self.assertTrue(torch.isfinite(logits.grad).all())
                self.assertTrue(torch.equal(logits.grad[:, :, :, 2], torch.zeros_like(logits.grad[:, :, :, 2])))
                self.assertAlmostEqual(logits.grad[0, 2, 0, 1].item(), 2 * (.1 - 1) / 3, places=6)

    def test_uniform_weights_preserve_loss_and_gradient(self) -> None:
        target = torch.tensor([[[0, 2, 255], [1, 3, 2]]])
        plain = torch.randn(1, 4, 2, 3, requires_grad=True)
        weighted = plain.detach().clone().requires_grad_()
        expected = SegmentationCrossEntropyLoss()(plain, target)
        actual = SegmentationCrossEntropyLoss(class_weights=[1, 1, 1, 1])(weighted, target)
        expected.backward()
        actual.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(weighted.grad, plain.grad)

    def test_weighted_all_ignore_remains_differentiable_zero(self) -> None:
        logits = torch.randn(1, 4, 2, 3, requires_grad=True)
        loss = SegmentationCrossEntropyLoss(class_weights=[1, 1, 2, 1])(
            logits, torch.full((1, 2, 3), 255, dtype=torch.long))
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))

    def test_config_and_loss_reject_invalid_weights(self) -> None:
        for values in ([], "1,1,2,1", [1, 0, 2, 1], [1, -1, 2, 1],
                       [1, True, 2, 1], [1, float("nan"), 2, 1], [1, float("inf"), 2, 1]):
            with self.subTest(weights=values):
                with self.assertRaisesRegex(ValueError, "class_weights"):
                    TrainingConfig(class_weights=values)
                with self.assertRaisesRegex(ValueError, "class_weights"):
                    SegmentationCrossEntropyLoss(class_weights=values)
        with self.assertRaisesRegex(ValueError, "one weight per class"):
            TrainingConfig(class_weights=[1, 2])
        with self.assertRaisesRegex(ValueError, "one weight per logit class"):
            SegmentationCrossEntropyLoss(class_weights=[1, 2])(
                torch.randn(1, 4, 2, 2), torch.zeros(1, 2, 2, dtype=torch.long))
        for values in ([1, 1e100, 2, 1], [1, 1e-100, 2, 1]):
            with self.assertRaisesRegex(ValueError, "float32"):
                SegmentationCrossEntropyLoss(class_weights=values)

    def test_yaml_changes_only_training_class_weights(self) -> None:
        baseline = TrainingConfig.from_yaml(Path("configs/unet.yaml"))
        weighted = TrainingConfig.from_yaml(Path("configs/unet-weighted-ce.yaml"))
        self.assertIsNone(baseline.class_weights)
        self.assertEqual(weighted.class_weights, (1, 1, 2, 1))
        self.assertEqual({k: v for k, v in vars(baseline).items() if k != "class_weights"},
                         {k: v for k, v in vars(weighted).items() if k != "class_weights"})

    def test_epoch_aggregation_uses_weight_sum_and_is_batch_partition_invariant(self) -> None:
        logits = torch.tensor([[[[2., 1.]], [[0., 0.]], [[-1., 0.]], [[0., 1.]]],
                               [[[0., 0.]], [[1., 1.]], [[2., 2.]], [[0., 0.]]],
                               [[[2., 0.]], [[0., 0.]], [[0., 0.]], [[0., 2.]]]])
        target = torch.tensor([[[0, 255]], [[2, 2]], [[0, 3]]])
        criterion = SegmentationCrossEntropyLoss(class_weights=[1, 1, 2, 1])
        expected = criterion(logits, target).item()
        for batch_size in (1, 2, 3):
            with self.subTest(batch_size=batch_size):
                loader = DataLoader(TensorDataset(logits, target), batch_size=batch_size)
                model = nn.Conv2d(4, 4, 1, bias=False)
                with torch.no_grad():
                    model.weight.copy_(torch.eye(4).reshape(4, 4, 1, 1))
                optimizer = torch.optim.SGD(model.parameters(), lr=0)
                self.assertAlmostEqual(train_one_epoch(model, loader, optimizer, criterion, torch.device("cpu")),
                                       expected, places=6)
                self.assertAlmostEqual(validate_one_epoch(model, loader, criterion, torch.device("cpu")),
                                       expected, places=6)

    def test_fit_uses_unweighted_validation_when_training_is_weighted(self) -> None:
        images = torch.randn(2, 3, 2, 3)
        target = torch.tensor([[[0, 0, 0], [2, 255, 0]], [[0, 2, 0], [0, 0, 0]]])
        model = nn.Conv2d(3, 4, 1)
        loader = DataLoader(TensorDataset(images, target), batch_size=1)
        weighted = SegmentationCrossEntropyLoss(class_weights=[1, 1, 2, 1])
        plain = SegmentationCrossEntropyLoss()
        history = fit(model, loader, loader, torch.optim.SGD(model.parameters(), lr=0), weighted,
                      epochs=1, device=torch.device("cpu"), validation_criterion=plain)
        with torch.no_grad():
            expected = plain(model(images), target).item()
            expected_train = weighted(model(images), target).item()
        self.assertAlmostEqual(history["val_loss"][0], expected, places=6)
        self.assertAlmostEqual(history["train_loss"][0], expected_train, places=6)


if __name__ == "__main__":
    unittest.main()
