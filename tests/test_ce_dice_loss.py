"""Independent numerical and integration proofs for masked CE + soft Dice."""

import math
from pathlib import Path
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.training import TrainingConfig, build_loss, fit


class CEDiceLossTest(unittest.TestCase):
    def test_known_answer_all_classes_and_ignored_gradient_cpu_cuda(self) -> None:
        epsilon = 1e-5
        expected_ce = -(math.log(.7) + math.log(.6)) / 2
        expected_dice = 1 - ((1.4 + epsilon) / (1.8 + epsilon)
                             + epsilon / (.3 + epsilon)
                             + (1.2 + epsilon) / (1.7 + epsilon)
                             + epsilon / (.2 + epsilon)) / 4
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device):
                p = torch.tensor([[[[.7, .1, .01]], [[.1, .2, .01]],
                                   [[.1, .6, .97]], [[.1, .1, .01]]]], device=device)
                x = p.log().detach().requires_grad_()
                y = torch.tensor([[[0, 2, 255]]], device=device)
                criterion = build_loss(loss="ce_dice").to(device)
                actual = criterion(x, y)
                self.assertAlmostEqual(actual.item(), expected_ce + expected_dice, places=6)
                actual.backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertGreater(x.grad[:, :, :, :2].abs().sum().item(), 0)
                self.assertTrue(torch.equal(x.grad[:, :, :, 2], torch.zeros_like(x.grad[:, :, :, 2])))
                changed = x.detach().clone()
                changed[:, :, :, 2] = torch.tensor([90., -90., 20., 70.], device=device).reshape(1, 4, 1)
                torch.testing.assert_close(criterion(changed, y), actual.detach(), rtol=0, atol=0)

    def test_all_ignore_is_zero_and_adding_an_ignored_image_changes_nothing(self) -> None:
        loss = build_loss(loss="ce_dice")
        x = torch.randn(1, 4, 2, 3, requires_grad=True)
        ignored = torch.full((1, 2, 3), 255, dtype=torch.long)
        value = loss(x, ignored)
        value.backward()
        self.assertEqual(value.item(), 0)
        self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))
        y = torch.tensor([[[0, 1, 2], [3, 255, 0]]])
        expected = loss(x, y)
        actual = loss(torch.cat((x, torch.randn_like(x))), torch.cat((y, ignored)))
        torch.testing.assert_close(actual, expected)

    def test_gradient_matches_finite_difference(self) -> None:
        x = torch.randn(1, 4, 1, 3, dtype=torch.double, requires_grad=True)
        y = torch.tensor([[[0, 2, 255]]])
        self.assertTrue(torch.autograd.gradcheck(build_loss(loss="ce_dice"), (x, y)))

    def test_class_permutation_preserves_loss_including_road_and_background(self) -> None:
        x = torch.randn(2, 4, 2, 2)
        y = torch.tensor([[[0, 0], [3, 255]], [[2, 0], [3, 2]]])
        permutation = torch.tensor([3, 2, 1, 0])
        changed_y = y.clone()
        changed_y[y != 255] = permutation[y[y != 255]]
        criterion = build_loss(loss="ce_dice")
        torch.testing.assert_close(criterion(x[:, permutation], changed_y), criterion(x, y))

    def test_false_positives_and_false_negatives_increase_dice_term(self) -> None:
        criterion, ce = build_loss(loss="ce_dice"), build_loss()
        y = torch.tensor([[[0, 1, 2, 3]]])
        correct = torch.eye(4).reshape(1, 4, 1, 4) * 8
        false_positive = correct.clone()
        false_positive[0, 0, 0, 0] = 0
        false_positive[0, 2, 0, 0] = 8
        false_negative = correct.clone()
        false_negative[0, 2, 0, 2] = 0
        false_negative[0, 3, 0, 2] = 8
        good_dice = criterion(correct, y) - ce(correct, y)
        for bad in (false_positive, false_negative):
            self.assertGreater((criterion(bad, y) - ce(bad, y)).item(), good_dice.item())

    def test_yaml_only_changes_loss_and_rejects_unsupported_combinations(self) -> None:
        baseline = TrainingConfig.from_yaml(Path("configs/unet.yaml"))
        dice = TrainingConfig.from_yaml(Path("configs/unet-ce-dice.yaml"))
        self.assertEqual(dice.loss, "ce_dice")
        self.assertIsNone(dice.class_weights)
        self.assertEqual({k: v for k, v in vars(baseline).items() if k != "loss"},
                         {k: v for k, v in vars(dice).items() if k != "loss"})
        for loss in ("dice", "", None, True):
            with self.subTest(loss=loss):
                with self.assertRaisesRegex(ValueError, "loss must"):
                    TrainingConfig(loss=loss)
                with self.assertRaisesRegex(ValueError, "loss must"):
                    build_loss(loss=loss)
        for constructor in (TrainingConfig, build_loss):
            with self.assertRaisesRegex(ValueError, "ce_dice uses unweighted CE"):
                constructor(loss="ce_dice", class_weights=[1, 1, 2, 1])

    def test_fit_keeps_validation_unweighted_and_logs_batch_objective(self) -> None:
        x = torch.randn(3, 4, 2, 2)
        y = torch.tensor([[[0, 0], [0, 255]], [[2, 2], [1, 3]], [[3, 255], [255, 255]]])
        loader = DataLoader(TensorDataset(x, y), batch_size=2)
        model = nn.Conv2d(4, 4, 1, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.eye(4).reshape(4, 4, 1, 1))
        criterion, validation = build_loss(loss="ce_dice"), build_loss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        expected_train = (7 * criterion(x[:2], y[:2]) + criterion(x[2:], y[2:])) / 8
        history = fit(model, loader, loader, optimizer, criterion, epochs=1,
                      device=torch.device("cpu"), validation_criterion=validation)
        self.assertAlmostEqual(history["train_loss"][0], expected_train.item(), places=6)
        self.assertAlmostEqual(history["val_loss"][0], validation(x, y).item(), places=6)

    def test_invalid_shapes_labels_and_dtype_are_rejected(self) -> None:
        criterion = build_loss(loss="ce_dice")
        x = torch.randn(1, 4, 2, 2)
        with self.assertRaisesRegex(TypeError, "torch.long"):
            criterion(x, torch.zeros(1, 2, 2))
        with self.assertRaisesRegex(ValueError, "matching"):
            criterion(x, torch.zeros(1, 3, 2, dtype=torch.long))
        with self.assertRaises((IndexError, RuntimeError)):
            criterion(x, torch.full((1, 2, 2), 4, dtype=torch.long))


if __name__ == "__main__":
    unittest.main()
