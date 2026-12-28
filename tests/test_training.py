"""Behavior tests for the loss and training engine."""

import tempfile
import unittest
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models import UNet
from src.training import (
    SegmentationCrossEntropyLoss,
    TrainingConfig,
    build_optimizer,
    fit,
    load_checkpoint,
    save_checkpoint,
    set_seed,
    train_one_epoch,
    validate_one_epoch,
)


class TrainingConfigTest(unittest.TestCase):
    def test_loads_repository_yaml(self) -> None:
        config = TrainingConfig.from_yaml(Path("configs/unet.yaml"))

        self.assertEqual(config.image_size, (256, 512))
        self.assertEqual(config.num_classes, 4)
        self.assertEqual(config.ignore_index, 255)
        self.assertEqual(config.classes[2], "pedestrian")

    def test_rejects_ignore_index_that_overlaps_a_class(self) -> None:
        with self.assertRaisesRegex(ValueError, "ignore_index"):
            TrainingConfig(ignore_index=0)

    def test_rejects_non_canonical_class_mapping(self) -> None:
        with self.assertRaisesRegex(ValueError, "canonical"):
            TrainingConfig(classes={0: "vehicle", 1: "road", 2: "pedestrian", 3: "background"})

    def test_rejects_invalid_seed_type_and_range(self) -> None:
        for invalid in (True, -1, 1.5):
            with self.subTest(seed=invalid):
                with self.assertRaisesRegex(ValueError, "seed"):
                    TrainingConfig(seed=invalid)

    def test_rejects_non_mapping_yaml_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.yaml"
            path.write_text("null\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "root must be a YAML mapping"):
                TrainingConfig.from_yaml(path)

    def test_rejects_yaml_sequence_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.yaml"
            path.write_text("- not-a-mapping\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "root must be a YAML mapping"):
                TrainingConfig.from_yaml(path)

    def test_rejects_non_mapping_classes_value(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.yaml"
            path.write_text("classes: [road, vehicle]\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "classes must be a YAML mapping"):
                TrainingConfig.from_yaml(path)

    def test_rejects_null_classes_value(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.yaml"
            path.write_text("classes: null\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "classes must be a YAML mapping"):
                TrainingConfig.from_yaml(path)

    def test_rejects_unknown_yaml_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.yaml"
            path.write_text("learningrate: 0.001\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "unknown configuration keys"):
                TrainingConfig.from_yaml(path)


class SegmentationLossTest(unittest.TestCase):
    def test_ignores_invalid_pixels_and_backpropagates(self) -> None:
        criterion = SegmentationCrossEntropyLoss(ignore_index=255)
        logits = torch.randn(2, 4, 3, 4, requires_grad=True)
        target = torch.randint(0, 4, (2, 3, 4))
        target[:, 0, 0] = 255

        loss = criterion(logits, target)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_all_invalid_pixels_return_differentiable_zero(self) -> None:
        criterion = SegmentationCrossEntropyLoss(ignore_index=255)
        logits = torch.randn(1, 4, 2, 2, requires_grad=True)
        target = torch.full((1, 2, 2), 255, dtype=torch.long)

        loss = criterion(logits, target)
        loss.backward()

        self.assertEqual(loss.item(), 0.0)
        self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))


class TrainingEngineTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        images = torch.randn(4, 3, 8, 8)
        masks = torch.randint(0, 4, (4, 8, 8))
        masks[0, 0, 0] = 255
        self.loader = DataLoader(TensorDataset(images, masks), batch_size=2)
        self.device = torch.device("cpu")

    def test_train_and_validation_return_finite_losses(self) -> None:
        model = nn.Conv2d(3, 4, kernel_size=1)
        criterion = SegmentationCrossEntropyLoss()
        optimizer = build_optimizer(model, learning_rate=1e-2)

        before = model.weight.detach().clone()
        train_loss = train_one_epoch(model, self.loader, optimizer, criterion, self.device)
        val_loss = validate_one_epoch(model, self.loader, criterion, self.device)

        self.assertTrue(torch.isfinite(torch.tensor(train_loss)))
        self.assertTrue(torch.isfinite(torch.tensor(val_loss)))
        self.assertFalse(torch.equal(before, model.weight.detach()))

    def test_rejects_non_finite_optimizer_and_clip_values(self) -> None:
        model = nn.Conv2d(3, 4, kernel_size=1)
        for invalid in (True, float("nan"), float("inf"), 0.0):
            with self.subTest(learning_rate=invalid):
                with self.assertRaisesRegex(ValueError, "learning_rate"):
                    build_optimizer(model, learning_rate=invalid)

        criterion = SegmentationCrossEntropyLoss()
        optimizer = build_optimizer(model)
        for invalid in (True, float("nan"), float("inf"), 0.0):
            with self.subTest(grad_clip_norm=invalid):
                with self.assertRaisesRegex(ValueError, "grad_clip_norm"):
                    train_one_epoch(model, self.loader, optimizer, criterion, self.device, invalid)

    def test_fit_writes_recoverable_checkpoints(self) -> None:
        model = nn.Conv2d(3, 4, kernel_size=1)
        criterion = SegmentationCrossEntropyLoss()
        optimizer = build_optimizer(model, learning_rate=1e-2)

        with tempfile.TemporaryDirectory() as directory:
            history = fit(
                model,
                self.loader,
                self.loader,
                optimizer,
                criterion,
                epochs=2,
                device=self.device,
                checkpoint_dir=directory,
                config={"seed": 7},
            )
            restored = nn.Conv2d(3, 4, kernel_size=1)
            last_checkpoint = load_checkpoint(Path(directory) / "last.pt", restored, device="cpu")
            best_checkpoint = load_checkpoint(Path(directory) / "best.pt", restored, device="cpu")

            self.assertEqual(len(history["train_loss"]), 2)
            self.assertEqual(last_checkpoint["epoch"], 2)
            self.assertIn(best_checkpoint["epoch"], (1, 2))
            self.assertAlmostEqual(best_checkpoint["val_loss"], min(history["val_loss"]))
            self.assertTrue((Path(directory) / "last.pt").is_file())
            self.assertTrue((Path(directory) / "best.pt").is_file())

    def test_checkpoint_restores_rng_state(self) -> None:
        model = nn.Conv2d(3, 4, kernel_size=1)
        optimizer = build_optimizer(model)
        set_seed(123)

        with tempfile.TemporaryDirectory() as directory:
            save_checkpoint(
                Path(directory) / "state.pt",
                model,
                optimizer,
                epoch=0,
                train_loss=1.0,
                val_loss=1.0,
                history={"train_loss": [], "val_loss": []},
            )
            expected = (random.random(), float(np.random.rand()), float(torch.rand(1)))
            load_checkpoint(
                Path(directory) / "state.pt",
                nn.Conv2d(3, 4, kernel_size=1),
                device="cpu",
                restore_rng=True,
            )
            actual = (random.random(), float(np.random.rand()), float(torch.rand(1)))

            self.assertEqual(expected, actual)

    def test_failed_checkpoint_write_preserves_previous_checkpoint(self) -> None:
        model = nn.Conv2d(3, 4, kernel_size=1)
        optimizer = build_optimizer(model)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"
            save_checkpoint(path, model, optimizer, 1, 1.0, 1.0, {"train_loss": [], "val_loss": []})

            with patch("src.training.engine.torch.save", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    save_checkpoint(path, model, optimizer, 2, 2.0, 2.0, {"train_loss": [], "val_loss": []})

            checkpoint = load_checkpoint(path, nn.Conv2d(3, 4, kernel_size=1))
            self.assertEqual(checkpoint["epoch"], 1)

    def test_fit_resumes_epoch_history_and_best_loss(self) -> None:
        model = nn.Conv2d(3, 4, kernel_size=1)
        criterion = SegmentationCrossEntropyLoss()
        optimizer = build_optimizer(model, learning_rate=1e-2)

        with tempfile.TemporaryDirectory() as directory:
            fit(
                model,
                self.loader,
                self.loader,
                optimizer,
                criterion,
                epochs=1,
                device=self.device,
                checkpoint_dir=directory,
            )
            first_checkpoint = load_checkpoint(Path(directory) / "last.pt", model)
            resumed_model = nn.Conv2d(3, 4, kernel_size=1)
            resumed_optimizer = build_optimizer(resumed_model, learning_rate=1e-2)
            history = fit(
                resumed_model,
                self.loader,
                self.loader,
                resumed_optimizer,
                criterion,
                epochs=1,
                device=self.device,
                checkpoint_dir=directory,
                resume_from=Path(directory) / "last.pt",
            )
            checkpoint = load_checkpoint(Path(directory) / "last.pt", resumed_model)

            self.assertEqual(checkpoint["epoch"], 2)
            self.assertEqual(len(history["train_loss"]), 2)
            self.assertIn("best_val_loss", checkpoint)
            self.assertLessEqual(checkpoint["best_val_loss"], first_checkpoint["best_val_loss"])

    def test_unet_runs_two_synthetic_epochs(self) -> None:
        images = torch.randn(2, 3, 32, 32)
        masks = torch.randint(0, 4, (2, 32, 32))
        masks[0, 0, 0] = 255
        loader = DataLoader(TensorDataset(images, masks), batch_size=2)
        model = UNet(base_channels=4)
        criterion = SegmentationCrossEntropyLoss()
        optimizer = build_optimizer(model, learning_rate=1e-3)

        with tempfile.TemporaryDirectory() as directory:
            history = fit(
                model,
                loader,
                loader,
                optimizer,
                criterion,
                epochs=2,
                device=self.device,
                checkpoint_dir=directory,
                config={"seed": 7, "num_classes": 4},
            )
            checkpoint = load_checkpoint(Path(directory) / "last.pt", model)

            self.assertEqual(checkpoint["epoch"], 2)
            self.assertEqual(len(history["val_loss"]), 2)
            self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in history["val_loss"]))

    def test_seeded_loaders_resume_like_continuous_training_on_cpu_and_cuda(self) -> None:
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            with self.subTest(device=str(device)), tempfile.TemporaryDirectory() as directory:
                set_seed(23)
                initial = nn.Conv2d(3, 4, kernel_size=1).state_dict()

                def new_run() -> tuple[nn.Module, torch.optim.Optimizer, DataLoader, DataLoader]:
                    model = nn.Conv2d(3, 4, kernel_size=1).to(device)
                    model.load_state_dict(initial)
                    data = self.loader.dataset
                    train = DataLoader(data, batch_size=2, shuffle=True,
                                       generator=torch.Generator().manual_seed(23))
                    val = DataLoader(data, batch_size=2,
                                     generator=torch.Generator().manual_seed(24))
                    return model, build_optimizer(model, learning_rate=1e-2), train, val

                criterion = SegmentationCrossEntropyLoss()
                continuous, optimizer, train, val = new_run()
                expected = fit(continuous, train, val, optimizer, criterion, epochs=2, device=device)
                interrupted, optimizer, train, val = new_run()
                fit(interrupted, train, val, optimizer, criterion, epochs=1, device=device,
                    checkpoint_dir=directory)
                resumed, optimizer, train, val = new_run()
                actual = fit(resumed, train, val, optimizer, criterion, epochs=1, device=device,
                             checkpoint_dir=directory, resume_from=Path(directory) / "last.pt")

                self.assertEqual(actual, expected)
                for name, tensor in continuous.state_dict().items():
                    torch.testing.assert_close(resumed.state_dict()[name], tensor, rtol=0, atol=0)

    def test_unet_training_step_supports_project_resolution(self) -> None:
        images = torch.randn(1, 3, 256, 512)
        masks = torch.randint(0, 4, (1, 256, 512))
        loader = DataLoader(TensorDataset(images, masks), batch_size=1)
        model = UNet(base_channels=4)
        criterion = SegmentationCrossEntropyLoss()
        optimizer = build_optimizer(model, learning_rate=1e-3)

        loss = train_one_epoch(model, loader, optimizer, criterion, self.device)

        self.assertTrue(torch.isfinite(torch.tensor(loss)))

    def test_rejects_epoch_without_valid_labels(self) -> None:
        images = torch.randn(2, 3, 8, 8)
        masks = torch.full((2, 8, 8), 255, dtype=torch.long)
        loader = DataLoader(TensorDataset(images, masks), batch_size=2)
        model = nn.Conv2d(3, 4, kernel_size=1)
        criterion = SegmentationCrossEntropyLoss()
        optimizer = build_optimizer(model)

        with self.assertRaisesRegex(ValueError, "no valid mask pixels"):
            train_one_epoch(model, loader, optimizer, criterion, self.device)

    def test_all_ignore_batch_does_not_update_batchnorm(self) -> None:
        images = torch.randn(2, 3, 8, 8)
        masks = torch.full((2, 8, 8), 255, dtype=torch.long)
        loader = DataLoader(TensorDataset(images, masks), batch_size=2)
        model = nn.Sequential(nn.BatchNorm2d(3), nn.Conv2d(3, 4, kernel_size=1))
        optimizer = build_optimizer(model)
        criterion = SegmentationCrossEntropyLoss()
        before = model[0].running_mean.detach().clone()

        with self.assertRaisesRegex(ValueError, "no valid mask pixels"):
            train_one_epoch(model, loader, optimizer, criterion, self.device)

        self.assertTrue(torch.equal(before, model[0].running_mean.detach()))

    def test_validation_skips_all_ignore_batch_before_forward(self) -> None:
        class FailingModel(nn.Module):
            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                raise AssertionError("model must not run for an all-ignore batch")

        images = torch.randn(2, 3, 8, 8)
        masks = torch.full((2, 8, 8), 255, dtype=torch.long)
        loader = DataLoader(TensorDataset(images, masks), batch_size=2)

        with self.assertRaisesRegex(ValueError, "no valid mask pixels"):
            validate_one_epoch(
                FailingModel(), loader, SegmentationCrossEntropyLoss(), self.device
            )


if __name__ == "__main__":
    unittest.main()
