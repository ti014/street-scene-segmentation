"""Verify optional early stopping, checkpoint selection, and resumed updates."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.train_baseline import MiouCheckpointTracker
from src.training import SegmentationCrossEntropyLoss, build_optimizer, fit, set_seed
from src.training.config import TrainingConfig
from src.training.early_stopping import EarlyStoppingConfig, EarlyStoppingTracker


class EarlyStoppingPolicyTest(unittest.TestCase):
    def test_optional_nested_config_and_strict_validation(self) -> None:
        self.assertIsNone(TrainingConfig().early_stopping)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("early_stopping: {patience: 10, min_delta: 0.001, start_epoch: 30}\n", encoding="utf-8")
            config = TrainingConfig.from_yaml(path)
            self.assertEqual(config.early_stopping, EarlyStoppingConfig())
            self.assertEqual(asdict(config)["early_stopping"],
                             {"patience": 10, "min_delta": 0.001, "start_epoch": 30})
            path.write_text("early_stopping: null\n", encoding="utf-8")
            self.assertIsNone(TrainingConfig.from_yaml(path).early_stopping)
            for value in ("false", "[]", "{patience_typo: 10}"):
                path.write_text("early_stopping: " + value + "\n", encoding="utf-8")
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "early_stopping"):
                    TrainingConfig.from_yaml(path)
        for key, invalids in {
            "patience": (0, -1, True, 1.5),
            "min_delta": (-0.1, float("nan"), float("inf"), True),
            "start_epoch": (0, -1, True, 1.5),
        }.items():
            for invalid in invalids:
                with self.subTest(key=key, value=invalid), self.assertRaisesRegex(ValueError, key):
                    EarlyStoppingConfig(**{key: invalid})

    def test_warmup_anchor_and_ten_epoch_plateau_stop_at_40(self) -> None:
        tracker = EarlyStoppingTracker(EarlyStoppingConfig())
        tracker.replay([None] * 29 + [0.5] * 10)
        self.assertEqual(tracker.best_anchor_epoch, 30)
        self.assertEqual(tracker.wait, 9)
        self.assertIsNone(tracker.stopped_epoch)
        self.assertTrue(tracker.observe(40, 0.5))
        self.assertEqual(tracker.stopped_epoch, 40)

    def test_strict_delta_boundary_and_accumulated_tiny_changes(self) -> None:
        tracker = EarlyStoppingTracker(EarlyStoppingConfig(patience=4, min_delta=0.001, start_epoch=1))
        tracker.replay([0.5, 0.5004, 0.5008, 0.501])
        self.assertEqual(tracker.best_anchor, 0.5)
        self.assertEqual(tracker.wait, 3)
        self.assertFalse(tracker.observe(5, 0.5012))
        self.assertEqual(tracker.best_anchor_epoch, 5)
        self.assertEqual(tracker.wait, 0)
        zero_delta = EarlyStoppingTracker.from_history(
            EarlyStoppingConfig(patience=1, min_delta=0, start_epoch=1), [0.5, 0.5001])
        self.assertEqual(zero_delta.best_anchor_epoch, 2)

    def test_replay_matches_continuous_counter_and_rejects_invalid_eligible_history(self) -> None:
        policy = EarlyStoppingConfig(patience=3, min_delta=0.001, start_epoch=2)
        history = [0.99, 0.5, 0.5004, 0.5008]
        continuous = EarlyStoppingTracker(policy)
        for epoch, score in enumerate(history, 1):
            continuous.observe(epoch, score)
        resumed = EarlyStoppingTracker.from_history(policy, history)
        self.assertEqual(continuous.summary(), resumed.summary())
        self.assertTrue(resumed.observe(5, 0.5009))
        self.assertEqual(resumed.stopped_epoch, 5)
        for score in (None, float("nan"), float("inf")):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, "finite val_miou"):
                EarlyStoppingTracker.from_history(policy, [None, score])


class EarlyStoppingFitTest(unittest.TestCase):
    def setUp(self) -> None:
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(71)
        self.images = torch.rand(6, 3, 5, 7, generator=generator)
        self.targets = torch.randint(0, 4, (6, 5, 7), generator=generator)
        self.policy = EarlyStoppingConfig(patience=3, min_delta=0.001, start_epoch=1)

    def _components(self):
        set_seed(42)
        model = nn.Sequential(nn.Conv2d(3, 4, 1), nn.Dropout2d(0.2))
        optimizer = build_optimizer(model)
        loader = DataLoader(TensorDataset(self.images, self.targets), batch_size=2, shuffle=True,
                            generator=torch.Generator().manual_seed(19))
        return model, optimizer, loader

    @staticmethod
    def _scores(values):
        return [{"miou": value, "pixel_accuracy": value, "iou": [value] * 4,
                 "confusion_matrix": [[1 if i == j else 0 for j in range(4)] for i in range(4)]}
                for value in values]

    def _fit(self, directory, values, epochs, resume=None, policy=None, callback=None):
        model, optimizer, loader = self._components()
        with patch("src.training.engine.SegmentationMetrics.compute", side_effect=self._scores(values)):
            history = fit(model, loader, loader, optimizer, SegmentationCrossEntropyLoss(),
                          epochs, torch.device("cpu"), checkpoint_dir=directory,
                          resume_from=resume, num_classes=4, on_epoch_end=callback,
                          early_stopping=policy,
                          config={"early_stopping": asdict(policy) if policy is not None else None})
        return model, optimizer, history

    def test_stopped_epoch_is_saved_callback_runs_and_small_gains_still_select_best_miou(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tracker = MiouCheckpointTracker(root, root, 0, True, 1)
            callback_epochs = []

            def callback(epoch, history):
                checkpoint = torch.load(root / "last.pt", weights_only=True)
                self.assertEqual(checkpoint["epoch"], epoch)
                self.assertEqual(checkpoint["history"], history)
                callback_epochs.append(epoch)
                tracker.record_epoch(epoch, history)

            with self.assertLogs("src.training.engine", level="INFO") as logs:
                model, _, history = self._fit(root, [0.5, 0.5004, 0.5008, 0.5009],
                                              epochs=20, policy=self.policy, callback=callback)
            self.assertEqual(callback_epochs, [1, 2, 3, 4])
            self.assertEqual(len(history["val_miou"]), 4)
            self.assertIn("early stopping at epoch 4", "\n".join(logs.output))
            selected = torch.load(root / "best_miou.pt", weights_only=True)
            self.assertEqual(selected["epoch"], 4)
            self.assertEqual(EarlyStoppingTracker.from_history(self.policy, history["val_miou"]).best_anchor_epoch, 1)
            last = torch.load(root / "last.pt", weights_only=True)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, last["model_state_dict"][key], rtol=0, atol=0)

    def test_resume_preserves_patience_rng_optimizer_and_actual_updates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            whole_dir, resumed_dir = root / "whole", root / "resumed"
            whole_model, _, whole_history = self._fit(
                whole_dir, [0.5, 0.5004, 0.5008, 0.5009], 20, policy=self.policy)
            self._fit(resumed_dir, [0.5, 0.5004], 2, policy=self.policy)
            resumed_model, _, resumed_history = self._fit(
                resumed_dir, [0.5008, 0.5009], 20, resume=resumed_dir / "last.pt", policy=self.policy)
            self.assertEqual(len(resumed_history["val_miou"]), 4)
            for key in ("train_loss", "val_loss", "val_miou", "val_iou", "val_confusion_matrix"):
                self.assertEqual(whole_history[key], resumed_history[key], key)
            for key, value in whole_model.state_dict().items():
                torch.testing.assert_close(value, resumed_model.state_dict()[key], rtol=0, atol=0)
            whole = torch.load(whole_dir / "last.pt", weights_only=True)
            resumed = torch.load(resumed_dir / "last.pt", weights_only=True)
            self.assertEqual(whole["optimizer_state_dict"]["param_groups"], resumed["optimizer_state_dict"]["param_groups"])
            for parameter, state in whole["optimizer_state_dict"]["state"].items():
                for key, value in state.items():
                    torch.testing.assert_close(value, resumed["optimizer_state_dict"]["state"][parameter][key], rtol=0, atol=0)
            checkpoint_before = (resumed_dir / "last.pt").read_bytes()
            with patch("src.training.engine.train_one_epoch") as train:
                with self.assertRaisesRegex(ValueError, "early stopping already reached at epoch 4"):
                    self._fit(resumed_dir, [], 1, resume=resumed_dir / "last.pt", policy=self.policy)
                train.assert_not_called()
            self.assertEqual((resumed_dir / "last.pt").read_bytes(), checkpoint_before)

    def test_disabled_stopping_keeps_fixed_epoch_budget(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            _, _, history = self._fit(directory, [0.5] * 6, 6)
        self.assertEqual(len(history["val_miou"]), 6)
